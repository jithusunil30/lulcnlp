"""Model evaluation on test split: metrics, confusion matrices, and confusing class pairs."""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any, Dict, List, Sequence, Tuple

import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    cohen_kappa_score,
    confusion_matrix,
    precision_recall_fscore_support,
)
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from tqdm import tqdm


CONFUSING_PAIRS: List[Tuple[str, str]] = [
    ("AnnualCrop", "PermanentCrop"),
    ("Highway", "River"),
    ("PermanentCrop", "Pasture"),
]


@torch.no_grad()
def predict_dataset(
    model: nn.Module,
    loader: DataLoader,
    device: torch.device,
    use_amp: bool = True,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, float]:
    """Run inference over a DataLoader and return (y_true, y_pred, probs, elapsed_sec)."""
    model.eval()
    all_targets: List[np.ndarray] = []
    all_preds: List[np.ndarray] = []
    all_probs: List[np.ndarray] = []

    if device.type == "cuda":
        torch.cuda.synchronize()
    start_time = time.perf_counter()

    for images, labels in tqdm(loader, desc="Evaluating", leave=False):
        images = images.to(device, non_blocking=True)
        if use_amp and device.type == "cuda":
            with torch.amp.autocast("cuda"):
                logits = model(images)
        else:
            logits = model(images)
        probs = torch.softmax(logits.float(), dim=1)
        preds = probs.argmax(dim=1)

        all_targets.append(labels.numpy())
        all_preds.append(preds.cpu().numpy())
        all_probs.append(probs.cpu().numpy())

    if device.type == "cuda":
        torch.cuda.synchronize()
    elapsed_sec = time.perf_counter() - start_time

    y_true = np.concatenate(all_targets)
    y_pred = np.concatenate(all_preds)
    probs_arr = np.concatenate(all_probs)
    return y_true, y_pred, probs_arr, elapsed_sec


def compute_confusing_pair_errors(
    cm: np.ndarray,
    classes: Sequence[str],
    pairs: Sequence[Tuple[str, str]] = CONFUSING_PAIRS,
) -> Dict[str, Dict[str, int]]:
    """Extract bidirectional misclassification counts for key confusing class pairs."""
    idx_map = {name: i for i, name in enumerate(classes)}
    pair_stats: Dict[str, Dict[str, int]] = {}
    for cls_a, cls_b in pairs:
        i, j = idx_map[cls_a], idx_map[cls_b]
        a_as_b = int(cm[i, j])
        b_as_a = int(cm[j, i])
        pair_stats[f"{cls_a}_vs_{cls_b}"] = {
            f"{cls_a}_as_{cls_b}": a_as_b,
            f"{cls_b}_as_{cls_a}": b_as_a,
            "total_pair_errors": a_as_b + b_as_a,
        }
    return pair_stats


def evaluate_model(
    model: nn.Module,
    model_key: str,
    display_name: str,
    checkpoint_path: Path,
    test_loader: DataLoader,
    test_df: pd.DataFrame,
    classes: Sequence[str],
    outputs_dir: Path,
    device: torch.device,
    train_summary: Dict[str, Any],
    use_amp: bool = True,
) -> Dict[str, Any]:
    """Load best checkpoint, evaluate on test split, and persist all reports and metrics."""
    ckpt = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    model.load_state_dict(ckpt["model_state_dict"])
    del ckpt
    model = model.to(device)

    y_true, y_pred, probs, inference_time_sec = predict_dataset(
        model=model,
        loader=test_loader,
        device=device,
        use_amp=use_amp,
    )

    test_acc = float(accuracy_score(y_true, y_pred))
    precision_macro, recall_macro, f1_macro, _ = precision_recall_fscore_support(
        y_true, y_pred, average="macro", zero_division=0
    )
    precision_weighted, recall_weighted, f1_weighted, _ = precision_recall_fscore_support(
        y_true, y_pred, average="weighted", zero_division=0
    )
    kappa = float(cohen_kappa_score(y_true, y_pred))
    cm = confusion_matrix(y_true, y_pred, labels=list(range(len(classes))))
    misclassified_count = int((y_true != y_pred).sum())

    # Per-class metrics
    per_class_prec, per_class_rec, per_class_f1, per_class_support = precision_recall_fscore_support(
        y_true, y_pred, labels=list(range(len(classes))), average=None, zero_division=0
    )
    per_class_rows: List[Dict[str, Any]] = []
    for idx, cls_name in enumerate(classes):
        row_sum = int(cm[idx].sum())
        correct_cls = int(cm[idx, idx])
        cls_acc = correct_cls / row_sum if row_sum > 0 else 0.0
        per_class_rows.append(
            {
                "class": cls_name,
                "support": int(per_class_support[idx]),
                "correct": correct_cls,
                "misclassified": row_sum - correct_cls,
                "accuracy": float(cls_acc),
                "precision": float(per_class_prec[idx]),
                "recall": float(per_class_rec[idx]),
                "f1_score": float(per_class_f1[idx]),
            }
        )

    outputs_dir = Path(outputs_dir)
    cm_dir = outputs_dir / "confusion_matrices"
    cr_dir = outputs_dir / "classification_reports"
    res_dir = outputs_dir / "results"
    for d in (cm_dir, cr_dir, res_dir):
        d.mkdir(parents=True, exist_ok=True)

    # Save confusion matrix CSV
    cm_df = pd.DataFrame(cm, index=list(classes), columns=list(classes))
    cm_df.to_csv(cm_dir / f"{model_key}_confusion_matrix.csv")

    # Save classification report text and CSV
    report_txt = classification_report(
        y_true, y_pred, target_names=list(classes), digits=4, zero_division=0
    )
    with open(cr_dir / f"{model_key}_classification_report.txt", "w", encoding="utf-8") as f:
        f.write(report_txt)
    pd.DataFrame(per_class_rows).to_csv(
        cr_dir / f"{model_key}_per_class_metrics.csv", index=False
    )

    # Save test predictions CSV
    pred_df = test_df.reset_index(drop=True).copy()
    pred_df["true_class"] = [classes[i] for i in y_true]
    pred_df["pred_label"] = y_pred
    pred_df["pred_class"] = [classes[i] for i in y_pred]
    pred_df["correct"] = y_true == y_pred
    pred_df["confidence"] = probs.max(axis=1)
    pred_df.to_csv(res_dir / f"{model_key}_test_predictions.csv", index=False)

    confusing_pair_errors = compute_confusing_pair_errors(cm, classes)
    metrics_summary = {
        "model_key": model_key,
        "display_name": display_name,
        "best_epoch": int(train_summary["best_epoch"]),
        "training_accuracy": float(train_summary["best_train_acc"]),
        "validation_accuracy": float(train_summary["best_val_acc"]),
        "test_accuracy": test_acc,
        "precision_macro": float(precision_macro),
        "recall_macro": float(recall_macro),
        "macro_f1": float(f1_macro),
        "precision_weighted": float(precision_weighted),
        "recall_weighted": float(recall_weighted),
        "weighted_f1": float(f1_weighted),
        "cohens_kappa": kappa,
        "misclassified_images": misclassified_count,
        "test_set_size": int(len(y_true)),
        "total_parameters": int(train_summary["total_parameters"]),
        "trainable_parameters": int(train_summary["trainable_parameters"]),
        "training_time_sec": float(train_summary["training_time_sec"]),
        "inference_time_sec": float(inference_time_sec),
        "inference_ms_per_image": float(inference_time_sec * 1000.0 / max(1, len(y_true))),
        "confusing_pair_errors": confusing_pair_errors,
        "per_class_metrics": per_class_rows,
    }
    with open(res_dir / f"{model_key}_metrics.json", "w", encoding="utf-8") as f:
        json.dump(metrics_summary, f, indent=2)

    print(
        f"\n[{display_name}] Test Acc: {test_acc*100:.2f}% | "
        f"Macro F1: {f1_macro*100:.2f}% | Kappa: {kappa:.4f} | "
        f"Misclassified: {misclassified_count}/{len(y_true)} | "
        f"Inference: {inference_time_sec:.2f}s"
    )
    return metrics_summary
