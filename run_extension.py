"""Extension runner for 70/20/10 EuroSAT benchmark: ResNet50-M3 vs ConvNeXt, ViT, Swin, DOFA (RGB & All-13)."""

from __future__ import annotations

import os
os.environ.setdefault("TORCH_HOME", "A:/model_cache/torch")
os.environ.setdefault("HF_HOME", "A:/model_cache/hf")
os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")

import argparse
import gc
import json
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import torch
import yaml

from src.dataset import EUROSAT_CLASSES, download_eurosat_rgb, seed_everything
from src.evaluate import evaluate_model
from src.ext_analysis import run_extension_analysis
from src.ext_dataset import (
    compute_or_load_ms_train_stats,
    create_ext_dataloaders,
    create_or_load_70_20_10_splits,
    find_ms_image_root,
    verify_ms_alignment,
)
from src.ext_xai import generate_xai_comparison_figure
from src.models import configure_cache_env, verify_registered_models, build_model_for_experiment
from src.preprocessing import get_eval_transforms, get_train_transforms
from src.train import train_model


PROJECT_ROOT = Path(__file__).resolve().parent


def load_cfg(path: Path) -> Dict[str, Any]:
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def resolve(p_str: str) -> Path:
    p = Path(p_str)
    return p if p.is_absolute() else (PROJECT_ROOT / p)


def main() -> None:
    parser = argparse.ArgumentParser(description="EuroSAT 70/20/10 Multi-Architecture Extension")
    parser.add_argument("--config", type=str, default="configs/config_ext.yaml")
    parser.add_argument(
        "--stage",
        type=str,
        default="pilot",
        choices=["verify", "pilot", "all5", "analyze", "xai"],
        help="verify=check weights & data; pilot=1 seed; all5=5 seeds; analyze=stats/tables; xai=XAI figure",
    )
    parser.add_argument("--models", nargs="*", default=None, help="Optional subset of model keys.")
    parser.add_argument("--modes", nargs="*", default=["linear_probe", "fine_tune"])
    parser.add_argument("--seeds", nargs="*", type=int, default=None)
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()

    cfg = load_cfg(resolve(args.config))
    configure_cache_env(cfg["paths"].get("model_cache_dir"))

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")
    if device.type == "cuda":
        print(f"GPU: {torch.cuda.get_device_name(0)}")

    classes = cfg["dataset"].get("classes", EUROSAT_CLASSES)
    rgb_root = download_eurosat_rgb(
        dataset_dir=resolve(cfg["paths"]["rgb_dataset_dir"]),
        urls=["https://zenodo.org/records/7711810/files/EuroSAT_RGB.zip"],
        expected_classes=classes,
    )
    splits_df = create_or_load_70_20_10_splits(
        rgb_image_root=rgb_root,
        split_csv_path=resolve(cfg["paths"]["split_file_70_20_10"]),
        classes=classes,
        seed=int(cfg["seed"]),
    )
    print("70/20/10 split sizes:", splits_df["split"].value_counts().to_dict())

    ms_dir = resolve(cfg["paths"]["ms_dataset_dir"])
    ms_root: Optional[Path] = None
    ms_stats: Optional[Tuple[Any, Any]] = None
    try:
        ms_root = find_ms_image_root(ms_dir, classes=classes)
        verify_ms_alignment(splits_df, ms_root)
        ms_stats = compute_or_load_ms_train_stats(
            ms_root=ms_root,
            splits_df=splits_df,
            stats_path=resolve(cfg["paths"]["outputs_dir"]) / "ms_train_stats.json",
        )
        print(f"13-band EuroSAT_MS verified at: {ms_root}")
    except FileNotFoundError as exc:
        print(f"[Warning] 13-band dataset not ready yet: {exc}")

    verified = verify_registered_models()
    print("Verified models:", list(verified.keys()))
    if args.stage == "verify":
        return

    ckpt_root = resolve(cfg["paths"]["checkpoints_dir"])
    out_root = resolve(cfg["paths"]["outputs_dir"])
    runs_dir = out_root / "runs"
    results_dir = PROJECT_ROOT / "results"
    results_dir.mkdir(parents=True, exist_ok=True)
    weights_log = results_dir / "loaded_weights.json"

    if args.stage in ("pilot", "all5"):
        seeds: List[int] = (
            args.seeds
            if args.seeds
            else (cfg["pilot_seeds"] if args.stage == "pilot" else cfg["all_seeds"])
        )
        selected_specs = [
            m for m in cfg["models"] if args.models is None or m["key"] in args.models
        ]
        prep = cfg["preprocessing"]
        cj = prep["color_jitter"]
        img_size = int(cfg["dataset"]["image_size"])
        train_tf = get_train_transforms(
            image_size=img_size,
            mean=prep["imagenet_mean"],
            std=prep["imagenet_std"],
            rotation_degrees=float(prep["rotation_degrees"]),
            brightness=float(cj["brightness"]),
            contrast=float(cj["contrast"]),
            saturation=float(cj["saturation"]),
            hue=float(cj["hue"]),
        )
        eval_tf = get_eval_transforms(
            image_size=img_size,
            mean=prep["imagenet_mean"],
            std=prep["imagenet_std"],
        )
        test_df = splits_df[splits_df["split"] == "test"].reset_index(drop=True)
        failed_runs: List[Dict[str, str]] = []

        for seed in seeds:
            for spec in selected_specs:
                mk = spec["key"]
                modality = spec["modality"]
                if modality == "all13" and ms_root is None:
                    print(f"[Skip] {mk} requires 13-band EuroSAT_MS which was not found.")
                    continue

                for mode in args.modes:
                    run_tag = f"{mk}__{mode}__seed{seed}"
                    run_out_dir = runs_dir / run_tag
                    metrics_path = run_out_dir / "metrics.json"
                    if metrics_path.exists() and (run_out_dir / "test_predictions.csv").exists():
                        print(f"[Skip completed] {run_tag}")
                        continue

                    try:
                        seed_everything(seed)
                        base_bs = int(cfg["training"]["batch_size"])
                        # Use micro-batch 16 + grad_accum=2 for heavy DOFA fine-tuning on 6GB VRAM
                        if mk.startswith("dofa_") and mode == "fine_tune" and base_bs > 16:
                            run_bs = 16
                            run_train_cfg = {**cfg["training"], "batch_size": 16, "grad_accum_steps": 2}
                        else:
                            run_bs = base_bs
                            run_train_cfg = cfg["training"]

                        loaders = create_ext_dataloaders(
                            modality=modality,
                            splits_df=splits_df,
                            rgb_root=rgb_root,
                            ms_root=ms_root,
                            ms_stats=ms_stats,
                            train_tf=train_tf,
                            eval_tf=eval_tf,
                            image_size=img_size,
                            batch_size=run_bs,
                            num_workers=int(cfg["training"]["num_workers"]),
                            seed=seed,
                            rotation_degrees=float(prep["rotation_degrees"]),
                        )

                        model, weight_info = build_model_for_experiment(
                            model_key=mk,
                            train_mode=mode,
                            num_classes=len(classes),
                            cache_dir=cfg["paths"].get("model_cache_dir"),
                            log_path=weights_log,
                        )

                        run_ckpt_dir = ckpt_root / run_tag
                        train_summary = train_model(
                            model=model,
                            model_name=f"{spec['display_name']} ({mode}, s{seed})",
                            loaders=loaders,
                            checkpoint_dir=run_ckpt_dir,
                            device=device,
                            training_cfg=run_train_cfg,
                            resume=args.resume,
                        )

                        # evaluate_model writes under outputs_dir/{confusion_matrices,classification_reports,results}/
                        eval_out_tmp = run_out_dir / "_eval_artifacts"
                        metrics = evaluate_model(
                            model=model,
                            model_key=run_tag,
                            display_name=spec["display_name"],
                            checkpoint_path=run_ckpt_dir / "best_model.pt",
                            test_loader=loaders["test"],
                            test_df=test_df,
                            classes=classes,
                            outputs_dir=eval_out_tmp,
                            device=device,
                            train_summary=train_summary,
                            use_amp=bool(cfg["training"].get("use_amp", True)),
                        )
                        metrics["model_key"] = mk
                        metrics["train_mode"] = mode
                        metrics["modality"] = modality
                        metrics["seed"] = seed
                        metrics["loaded_weights"] = weight_info["loaded_weights"]

                        run_out_dir.mkdir(parents=True, exist_ok=True)
                        with open(metrics_path, "w", encoding="utf-8") as f:
                            json.dump(metrics, f, indent=2)
                        pred_src = eval_out_tmp / "results" / f"{run_tag}_test_predictions.csv"
                        pred_dst = run_out_dir / "test_predictions.csv"
                        pred_dst.write_text(pred_src.read_text(encoding="utf-8"), encoding="utf-8")

                        del model, loaders
                        gc.collect()
                        if device.type == "cuda":
                            torch.cuda.empty_cache()

                    except Exception as exc:  # noqa: BLE001
                        print(f"[FAILED RUN] {run_tag}: {exc}")
                        failed_runs.append({"run_tag": run_tag, "error": str(exc)})
                        gc.collect()
                        if device.type == "cuda":
                            torch.cuda.empty_cache()

        with open(results_dir / "failed_runs.json", "w", encoding="utf-8") as f:
            json.dump(failed_runs, f, indent=2)
        if failed_runs:
            raise RuntimeError(f"One or more runs failed: {failed_runs}")

    if args.stage in ("pilot", "all5", "analyze"):
        analysis = run_extension_analysis(
            runs_dir=runs_dir,
            results_dir=results_dir,
            classes=classes,
            baseline_key="resnet50_m3__fine_tune",
        )
        print("\n=== Extension Summary ===")
        print(analysis["summary_df"][["model", "train_mode", "modality", "n_seeds", "Accuracy (%)", "Macro F1 (%)", "Errors (/2700)"]].to_string(index=False))
        print("\nUniversal Top-10 confusion pairs across fine-tuned models:", analysis["universal_top10_pairs"])

    if args.stage in ("pilot", "all5", "xai"):
        xai_fig = generate_xai_comparison_figure(
            cfg=cfg,
            rgb_root=rgb_root,
            ms_root=ms_root,
            ms_stats=ms_stats,
            splits_df=splits_df,
            runs_dir=runs_dir,
            checkpoints_dir=ckpt_root,
            results_dir=results_dir,
            device=device,
            seed=int(cfg["seed"]),
        )
        print(f"Saved XAI comparison figure: {xai_fig}")


if __name__ == "__main__":
    main()
