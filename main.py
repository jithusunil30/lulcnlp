"""Main entry point for LULC classification experiments (ResNet50, ResNet50-GCN, ResNet50-GAT)."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
from typing import Any, Dict, List, Tuple

import pandas as pd
import torch
import yaml

from src.dataset import (
    EUROSAT_CLASSES,
    create_dataloaders,
    create_or_load_stratified_splits,
    download_eurosat_rgb,
    seed_everything,
)
from src.evaluate import evaluate_model
from src.preprocessing import get_eval_transforms, get_train_transforms
from src.resnet50_baseline import ResNet50Baseline
from src.train import train_model
from src.visualization import (
    plot_class_distribution,
    plot_confusion_matrix,
    plot_model_comparisons,
    plot_sample_images,
    plot_training_curves,
)


PROJECT_ROOT = Path(__file__).resolve().parent


def load_config(config_path: Path) -> Dict[str, Any]:
    with open(config_path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def resolve_path(rel_or_abs: str) -> Path:
    p = Path(rel_or_abs)
    return p if p.is_absolute() else (PROJECT_ROOT / p)


def get_device() -> torch.device:
    if torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


def prepare_dataset_phase(cfg: Dict[str, Any]) -> Tuple[Path, pd.DataFrame]:
    """Download, inspect, create fixed 70/15/15 splits, and generate dataset plots."""
    ds_cfg = cfg["dataset"]
    paths_cfg = cfg["paths"]
    seed = int(cfg["seed"])

    dataset_dir = resolve_path(paths_cfg["dataset_dir"])
    outputs_dir = resolve_path(paths_cfg["outputs_dir"])
    split_csv = resolve_path(ds_cfg["split_file"])
    classes = ds_cfg.get("classes", EUROSAT_CLASSES)

    image_root = download_eurosat_rgb(
        dataset_dir=dataset_dir,
        urls=ds_cfg["urls"],
        expected_classes=classes,
    )
    print(f"EuroSAT RGB image root: {image_root}")

    inspection_path = outputs_dir / "results" / "dataset_inspection.json"
    splits_df, inspection = create_or_load_stratified_splits(
        image_root=image_root,
        split_csv_path=split_csv,
        classes=classes,
        train_ratio=float(ds_cfg["train_ratio"]),
        val_ratio=float(ds_cfg["val_ratio"]),
        test_ratio=float(ds_cfg["test_ratio"]),
        seed=seed,
        inspection_report_path=inspection_path,
    )

    print("\n=== Dataset Split Summary (70/15/15 Stratified, Seed=42) ===")
    split_counts = splits_df.groupby(["split", "class_name"]).size().unstack(fill_value=0)
    print(split_counts)
    print("Totals by split:", splits_df["split"].value_counts().to_dict())
    if inspection is not None:
        print(
            f"Valid images: {inspection['total_valid_images']} | "
            f"Corrupted images: {inspection['total_corrupted_images']} | "
            f"Dimensions: {inspection['dimension_counts']} | "
            f"Modes: {inspection['mode_counts']}"
        )

    plots_dir = outputs_dir / "plots"
    plot_class_distribution(splits_df, classes, plots_dir / "dataset_class_distribution.png")
    plot_sample_images(image_root, splits_df, classes, plots_dir / "sample_images_10_classes.png", seed=seed)
    print(f"Saved dataset plots to {plots_dir}")
    return image_root, splits_df


def build_loaders_from_cfg(cfg: Dict[str, Any], image_root: Path, splits_df: pd.DataFrame):
    ds_cfg = cfg["dataset"]
    prep_cfg = cfg["preprocessing"]
    train_cfg = cfg["training"]
    img_size = int(ds_cfg["image_size"])
    cj = prep_cfg["color_jitter"]

    train_tf = get_train_transforms(
        image_size=img_size,
        mean=prep_cfg["imagenet_mean"],
        std=prep_cfg["imagenet_std"],
        rotation_degrees=float(prep_cfg["rotation_degrees"]),
        brightness=float(cj["brightness"]),
        contrast=float(cj["contrast"]),
        saturation=float(cj["saturation"]),
        hue=float(cj["hue"]),
    )
    eval_tf = get_eval_transforms(
        image_size=img_size,
        mean=prep_cfg["imagenet_mean"],
        std=prep_cfg["imagenet_std"],
    )

    num_workers = int(train_cfg.get("num_workers", 2))
    if os.name == "nt" and num_workers > 2:
        num_workers = 2

    return create_dataloaders(
        image_root=image_root,
        splits_df=splits_df,
        train_transform=train_tf,
        eval_transform=eval_tf,
        batch_size=int(train_cfg["batch_size"]),
        num_workers=num_workers,
        seed=int(cfg["seed"]),
        cache_in_memory=bool(train_cfg.get("cache_in_memory", False)),
    )


def run_single_experiment(
    model_key: str,
    display_name: str,
    model: torch.nn.Module,
    cfg: Dict[str, Any],
    image_root: Path,
    splits_df: pd.DataFrame,
    device: torch.device,
    resume: bool = False,
) -> Dict[str, Any]:
    """Train and evaluate one model architecture on identical splits."""
    seed_everything(int(cfg["seed"]))
    loaders = build_loaders_from_cfg(cfg, image_root, splits_df)

    ckpt_dir = resolve_path(cfg["paths"]["checkpoints_dir"]) / model_key
    outputs_dir = resolve_path(cfg["paths"]["outputs_dir"])
    classes = cfg["dataset"].get("classes", EUROSAT_CLASSES)

    train_summary = train_model(
        model=model,
        model_name=display_name,
        loaders=loaders,
        checkpoint_dir=ckpt_dir,
        device=device,
        training_cfg=cfg["training"],
        resume=resume,
    )

    test_df = splits_df[splits_df["split"] == "test"].reset_index(drop=True)
    metrics = evaluate_model(
        model=model,
        model_key=model_key,
        display_name=display_name,
        checkpoint_path=ckpt_dir / "best_model.pt",
        test_loader=loaders["test"],
        test_df=test_df,
        classes=classes,
        outputs_dir=outputs_dir,
        device=device,
        train_summary=train_summary,
        use_amp=bool(cfg["training"].get("use_amp", True)),
    )

    plot_confusion_matrix(
        cm_csv_path=outputs_dir / "confusion_matrices" / f"{model_key}_confusion_matrix.csv",
        model_title=display_name,
        output_path=outputs_dir / "plots" / f"{model_key}_confusion_matrix.png",
    )
    return metrics


def generate_comparison_outputs(cfg: Dict[str, Any]) -> None:
    """Aggregate available model results into comparison table and comparative plots."""
    outputs_dir = resolve_path(cfg["paths"]["outputs_dir"])
    ckpt_root = resolve_path(cfg["paths"]["checkpoints_dir"])
    classes = cfg["dataset"].get("classes", EUROSAT_CLASSES)

    model_specs = [
        ("resnet50_baseline", "ResNet50"),
        ("resnet50_gcn", "ResNet50-GCN"),
        ("resnet50_gat", "ResNet50-GAT"),
    ]

    histories: Dict[str, pd.DataFrame] = {}
    summaries: List[Dict[str, Any]] = []

    for model_key, display_name in model_specs:
        hist_path = ckpt_root / model_key / "history.csv"
        metrics_path = outputs_dir / "results" / f"{model_key}_metrics.json"
        if hist_path.exists():
            histories[display_name] = pd.read_csv(hist_path)
        if metrics_path.exists():
            with open(metrics_path, "r", encoding="utf-8") as f:
                summaries.append(json.load(f))

    if histories:
        plot_training_curves(histories, outputs_dir / "plots")

    if summaries:
        plot_model_comparisons(summaries, classes, outputs_dir / "plots")
        rows = []
        metric_map = [
            ("Training Accuracy", lambda s: f"{s['training_accuracy']*100:.2f}%"),
            ("Validation Accuracy", lambda s: f"{s['validation_accuracy']*100:.2f}%"),
            ("Test Accuracy", lambda s: f"{s['test_accuracy']*100:.2f}%"),
            ("Precision", lambda s: f"{s['precision_macro']*100:.2f}%"),
            ("Recall", lambda s: f"{s['recall_macro']*100:.2f}%"),
            ("Macro F1-score", lambda s: f"{s['macro_f1']*100:.2f}%"),
            ("Weighted F1-score", lambda s: f"{s['weighted_f1']*100:.2f}%"),
            ("Cohen's Kappa", lambda s: f"{s['cohens_kappa']:.4f}"),
            ("Misclassified Images", lambda s: f"{s['misclassified_images']} / {s['test_set_size']}"),
            ("Total Parameters", lambda s: f"{s['total_parameters']:,}"),
            ("Trainable Parameters", lambda s: f"{s['trainable_parameters']:,}"),
            ("Training Time", lambda s: f"{s['training_time_sec']:.1f}s"),
            ("Inference Time", lambda s: f"{s['inference_time_sec']:.2f}s ({s['inference_ms_per_image']:.2f} ms/img)"),
        ]
        for label, fn in metric_map:
            row = {"Metric": label}
            for s in summaries:
                row[s["display_name"]] = fn(s)
            rows.append(row)

        comp_df = pd.DataFrame(rows)
        comp_csv = outputs_dir / "results" / "final_comparison_table.csv"
        comp_md = outputs_dir / "results" / "final_comparison_table.md"
        comp_df.to_csv(comp_csv, index=False)

        headers = list(comp_df.columns)
        md_lines = [
            "| " + " | ".join(headers) + " |",
            "| " + " | ".join(["---"] * len(headers)) + " |",
        ]
        for _, r in comp_df.iterrows():
            md_lines.append("| " + " | ".join(str(r[h]) for h in headers) + " |")
        comp_md.write_text("\n".join(md_lines) + "\n", encoding="utf-8")
        print("\n=== Final Model Comparison ===")
        print(comp_df.to_string(index=False))


def main() -> None:
    parser = argparse.ArgumentParser(description="LULC Classification: ResNet50 vs ResNet50-GNN")
    parser.add_argument(
        "--config",
        type=str,
        default="configs/config.yaml",
        help="Path to YAML configuration file.",
    )
    parser.add_argument(
        "--phase",
        type=str,
        default="all",
        choices=["prepare", "baseline", "gcn", "gat", "compare", "all"],
        help="Which experimental phase to execute.",
    )
    parser.add_argument(
        "--resume",
        action="store_true",
        help="Resume training from last_checkpoint.pt if available.",
    )
    args = parser.parse_args()

    cfg = load_config(resolve_path(args.config))
    seed_everything(int(cfg["seed"]))
    device = get_device()
    print(f"Using device: {device}")
    if device.type == "cuda":
        print(f"GPU: {torch.cuda.get_device_name(0)}")

    image_root, splits_df = prepare_dataset_phase(cfg)
    if args.phase == "prepare":
        return

    num_classes = len(cfg["dataset"].get("classes", EUROSAT_CLASSES))

    if args.phase in ("baseline", "all"):
        b_cfg = cfg["models"]["resnet50_baseline"]
        baseline_model = ResNet50Baseline(
            num_classes=num_classes,
            hidden_dims=b_cfg["hidden_dims"],
            dropout=float(b_cfg["dropout"]),
            pretrained=True,
            freeze_bn=bool(b_cfg["freeze_bn"]),
        )
        run_single_experiment(
            model_key="resnet50_baseline",
            display_name="ResNet50",
            model=baseline_model,
            cfg=cfg,
            image_root=image_root,
            splits_df=splits_df,
            device=device,
            resume=args.resume,
        )

    if args.phase in ("gcn", "all"):
        from src.gcn_model import ResNet50GCN

        g_cfg = cfg["models"]["resnet50_gcn"]
        gcn_model = ResNet50GCN(
            num_classes=num_classes,
            in_channels=int(g_cfg.get("in_channels", 1024)),
            hidden_dim=int(g_cfg["hidden_dim"]),
            num_gnn_layers=int(g_cfg["num_gnn_layers"]),
            dropout=float(g_cfg["dropout"]),
            pooling=str(g_cfg["pooling"]),
            pretrained=True,
            freeze_bn=bool(g_cfg["freeze_bn"]),
            eight_neighborhood=int(g_cfg.get("neighborhood", 8)) == 8,
            self_loops=bool(g_cfg.get("self_loops", True)),
        )
        run_single_experiment(
            model_key="resnet50_gcn",
            display_name="ResNet50-GCN",
            model=gcn_model,
            cfg=cfg,
            image_root=image_root,
            splits_df=splits_df,
            device=device,
            resume=args.resume,
        )

    if args.phase in ("gat", "all"):
        from src.gat_model import ResNet50GAT

        a_cfg = cfg["models"]["resnet50_gat"]
        gat_model = ResNet50GAT(
            num_classes=num_classes,
            in_channels=int(a_cfg.get("in_channels", 1024)),
            hidden_dim=int(a_cfg["hidden_dim"]),
            heads=int(a_cfg["heads"]),
            num_gnn_layers=int(a_cfg["num_gnn_layers"]),
            dropout=float(a_cfg["dropout"]),
            pooling=str(a_cfg["pooling"]),
            pretrained=True,
            freeze_bn=bool(a_cfg["freeze_bn"]),
            eight_neighborhood=int(a_cfg.get("neighborhood", 8)) == 8,
            self_loops=bool(a_cfg.get("self_loops", True)),
        )
        run_single_experiment(
            model_key="resnet50_gat",
            display_name="ResNet50-GAT",
            model=gat_model,
            cfg=cfg,
            image_root=image_root,
            splits_df=splits_df,
            device=device,
            resume=args.resume,
        )

    generate_comparison_outputs(cfg)


if __name__ == "__main__":
    main()
