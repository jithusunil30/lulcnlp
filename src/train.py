"""Shared training loop with LR scheduling, early stopping, AMP, and checkpointing."""

from __future__ import annotations

import gc
import json
import os
import time
from pathlib import Path
from typing import Any, Dict, List, Optional

import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from tqdm import tqdm

from src.resnet50_baseline import get_parameter_breakdown


def build_optimizer(
    model: nn.Module,
    optimizer_name: str = "adamw",
    learning_rate: float = 1e-4,
    weight_decay: float = 1e-4,
) -> torch.optim.Optimizer:
    """Create optimizer over trainable parameters only."""
    trainable_params = [p for p in model.parameters() if p.requires_grad]
    if not trainable_params:
        raise ValueError("Model has no trainable parameters!")

    opt = optimizer_name.lower()
    if opt == "adamw":
        return torch.optim.AdamW(trainable_params, lr=learning_rate, weight_decay=weight_decay)
    if opt == "adam":
        return torch.optim.Adam(trainable_params, lr=learning_rate, weight_decay=weight_decay)
    raise ValueError(f"Unsupported optimizer: {optimizer_name}")


def _run_epoch(
    model: nn.Module,
    loader: DataLoader,
    criterion: nn.Module,
    device: torch.device,
    optimizer: Optional[torch.optim.Optimizer] = None,
    scaler: Optional[torch.amp.GradScaler] = None,
    use_amp: bool = False,
    desc: str = "Train",
    grad_accum_steps: int = 1,
) -> Dict[str, float]:
    """Run one training or validation epoch and return average loss and accuracy."""
    is_train = optimizer is not None
    model.train(is_train)

    total_loss = 0.0
    correct = 0
    total_samples = 0
    accum_steps = max(1, int(grad_accum_steps)) if is_train else 1
    num_batches = len(loader)

    if is_train:
        optimizer.zero_grad(set_to_none=True)

    context = torch.enable_grad() if is_train else torch.no_grad()
    with context:
        for step_idx, (images, labels) in enumerate(tqdm(loader, desc=desc, leave=False), start=1):
            images = images.to(device, non_blocking=True)
            labels = labels.to(device, non_blocking=True)

            if use_amp and device.type == "cuda":
                with torch.amp.autocast("cuda"):
                    logits = model(images)
                    loss = criterion(logits, labels)
                if is_train:
                    assert scaler is not None
                    scaler.scale(loss / accum_steps).backward()
                    if step_idx % accum_steps == 0 or step_idx == num_batches:
                        scaler.step(optimizer)
                        scaler.update()
                        optimizer.zero_grad(set_to_none=True)
            else:
                logits = model(images)
                loss = criterion(logits, labels)
                if is_train:
                    (loss / accum_steps).backward()
                    if step_idx % accum_steps == 0 or step_idx == num_batches:
                        optimizer.step()
                        optimizer.zero_grad(set_to_none=True)

            batch_size = labels.size(0)
            total_loss += float(loss.item()) * batch_size
            preds = logits.argmax(dim=1)
            correct += int((preds == labels).sum().item())
            total_samples += batch_size

    return {
        "loss": total_loss / max(1, total_samples),
        "acc": correct / max(1, total_samples),
    }


def train_model(
    model: nn.Module,
    model_name: str,
    loaders: Dict[str, DataLoader],
    checkpoint_dir: Path,
    device: torch.device,
    training_cfg: Dict[str, Any],
    resume: bool = False,
) -> Dict[str, Any]:
    """Train a model with ReduceLROnPlateau, early stopping, and best checkpoint saving."""
    checkpoint_dir = Path(checkpoint_dir)
    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    best_ckpt_path = checkpoint_dir / "best_model.pt"
    last_ckpt_path = checkpoint_dir / "last_checkpoint.pt"

    model = model.to(device)
    param_info = get_parameter_breakdown(model)
    print(f"\n=== Training {model_name} on {device} ===")
    print(
        f"Total params: {param_info['total_parameters']:,} | "
        f"Trainable params: {param_info['trainable_parameters']:,} | "
        f"Frozen params: {param_info['frozen_parameters']:,}"
    )

    criterion = nn.CrossEntropyLoss()
    optimizer = build_optimizer(
        model=model,
        optimizer_name=training_cfg.get("optimizer", "adamw"),
        learning_rate=float(training_cfg.get("learning_rate", 1e-4)),
        weight_decay=float(training_cfg.get("weight_decay", 1e-4)),
    )
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer,
        mode="min",
        factor=float(training_cfg.get("scheduler_factor", 0.5)),
        patience=int(training_cfg.get("scheduler_patience", 3)),
        min_lr=float(training_cfg.get("scheduler_min_lr", 1e-6)),
    )

    max_epochs = int(training_cfg.get("max_epochs", 50))
    es_patience = int(training_cfg.get("early_stopping_patience", 7))
    es_min_delta = float(training_cfg.get("early_stopping_min_delta", 0.001))
    use_amp = bool(training_cfg.get("use_amp", True)) and device.type == "cuda"
    grad_accum_steps = int(training_cfg.get("grad_accum_steps", 1))
    scaler = torch.amp.GradScaler("cuda") if use_amp else None

    start_epoch = 1
    best_val_loss = float("inf")
    best_val_acc = 0.0
    best_train_acc = 0.0
    best_epoch = 0
    epochs_no_improve = 0
    history: List[Dict[str, Any]] = []
    prior_elapsed_sec = 0.0

    if resume and last_ckpt_path.exists():
        try:
            state = torch.load(last_ckpt_path, map_location="cpu", weights_only=False)
            model.load_state_dict(state["model_state_dict"])
            optimizer.load_state_dict(state["optimizer_state_dict"])
            scheduler.load_state_dict(state["scheduler_state_dict"])
            if scaler is not None and state.get("scaler_state_dict") is not None:
                scaler.load_state_dict(state["scaler_state_dict"])
            start_epoch = int(state["epoch"]) + 1
            best_val_loss = float(state["best_val_loss"])
            best_val_acc = float(state["best_val_acc"])
            best_train_acc = float(state["best_train_acc"])
            best_epoch = int(state["best_epoch"])
            epochs_no_improve = int(state["epochs_no_improve"])
            history = list(state["history"])
            prior_elapsed_sec = float(state.get("elapsed_training_time", 0.0))
            del state
            gc.collect()
            print(
                f"Resumed {model_name} from epoch {start_epoch - 1} "
                f"(best_val_loss={best_val_loss:.4f} at epoch {best_epoch})."
            )
        except Exception as exc:  # noqa: BLE001
            print(f"[Warning] Could not resume from {last_ckpt_path} ({exc}); starting fresh.")

    train_start = time.perf_counter()

    for epoch in range(start_epoch, max_epochs + 1):
        epoch_start = time.perf_counter()
        train_metrics = _run_epoch(
            model=model,
            loader=loaders["train"],
            criterion=criterion,
            device=device,
            optimizer=optimizer,
            scaler=scaler,
            use_amp=use_amp,
            desc=f"{model_name} [E{epoch}/{max_epochs}] Train",
            grad_accum_steps=grad_accum_steps,
        )
        val_metrics = _run_epoch(
            model=model,
            loader=loaders["val"],
            criterion=criterion,
            device=device,
            optimizer=None,
            scaler=None,
            use_amp=use_amp,
            desc=f"{model_name} [E{epoch}/{max_epochs}] Val",
        )
        epoch_time = time.perf_counter() - epoch_start
        current_lr = optimizer.param_groups[0]["lr"]

        scheduler.step(val_metrics["loss"])

        row = {
            "epoch": epoch,
            "train_loss": train_metrics["loss"],
            "train_acc": train_metrics["acc"],
            "val_loss": val_metrics["loss"],
            "val_acc": val_metrics["acc"],
            "lr": current_lr,
            "epoch_time_sec": epoch_time,
        }
        history.append(row)

        improved = val_metrics["loss"] < (best_val_loss - es_min_delta)
        is_best_val = val_metrics["loss"] < best_val_loss
        if is_best_val:
            best_val_loss = val_metrics["loss"]
            best_val_acc = val_metrics["acc"]
            best_train_acc = train_metrics["acc"]
            best_epoch = epoch
            best_tmp = checkpoint_dir / "best_model.pt.tmp"
            torch.save(
                {
                    "model_name": model_name,
                    "epoch": epoch,
                    "model_state_dict": model.state_dict(),
                    "best_val_loss": best_val_loss,
                    "best_val_acc": best_val_acc,
                    "best_train_acc": best_train_acc,
                    "parameters": param_info,
                },
                best_tmp,
            )
            os.replace(best_tmp, best_ckpt_path)

        if improved:
            epochs_no_improve = 0
        else:
            epochs_no_improve += 1

        elapsed_total = prior_elapsed_sec + (time.perf_counter() - train_start)
        pd.DataFrame(history).to_csv(checkpoint_dir / "history.csv", index=False)
        last_tmp = checkpoint_dir / "last_checkpoint.pt.tmp"
        torch.save(
            {
                "model_name": model_name,
                "epoch": epoch,
                "model_state_dict": model.state_dict(),
                "optimizer_state_dict": optimizer.state_dict(),
                "scheduler_state_dict": scheduler.state_dict(),
                "scaler_state_dict": scaler.state_dict() if scaler is not None else None,
                "best_val_loss": best_val_loss,
                "best_val_acc": best_val_acc,
                "best_train_acc": best_train_acc,
                "best_epoch": best_epoch,
                "epochs_no_improve": epochs_no_improve,
                "history": history,
                "elapsed_training_time": elapsed_total,
            },
            last_tmp,
        )
        os.replace(last_tmp, last_ckpt_path)

        print(
            f"Epoch {epoch:02d}/{max_epochs:02d} | "
            f"Train Loss: {train_metrics['loss']:.4f} Acc: {train_metrics['acc']*100:.2f}% | "
            f"Val Loss: {val_metrics['loss']:.4f} Acc: {val_metrics['acc']*100:.2f}% | "
            f"LR: {current_lr:.2e} | Time: {epoch_time:.1f}s"
            + (" [*]" if is_best_val else "")
        )

        if epochs_no_improve >= es_patience:
            print(
                f"Early stopping triggered at epoch {epoch} "
                f"(no val_loss improvement > {es_min_delta} for {es_patience} epochs)."
            )
            break
        gc.collect()

    total_training_time = prior_elapsed_sec + (time.perf_counter() - train_start)
    del optimizer, scheduler, scaler
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()
    if best_ckpt_path.exists() and last_ckpt_path.exists():
        last_ckpt_path.unlink(missing_ok=True)

    history_df = pd.DataFrame(history)
    history_df.to_csv(checkpoint_dir / "history.csv", index=False)

    summary = {
        "model_name": model_name,
        "best_epoch": best_epoch,
        "epochs_ran": len(history),
        "best_train_acc": best_train_acc,
        "best_val_acc": best_val_acc,
        "best_val_loss": best_val_loss,
        "training_time_sec": total_training_time,
        "checkpoint_path": str(best_ckpt_path),
        **param_info,
    }
    with open(checkpoint_dir / "train_summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    return summary
