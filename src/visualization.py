"""Visualization utilities for EuroSAT dataset, training curves, confusion matrices, and comparisons."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List, Sequence

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from PIL import Image
import seaborn as sns


plt.rcParams.update(
    {
        "figure.dpi": 150,
        "savefig.dpi": 300,
        "axes.grid": True,
        "grid.alpha": 0.3,
        "font.size": 10,
    }
)


def plot_class_distribution(
    splits_df: pd.DataFrame,
    classes: Sequence[str],
    output_path: Path,
) -> None:
    """Plot stacked train/val/test class counts across all 10 EuroSAT classes."""
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    counts = (
        splits_df.groupby(["class_name", "split"])
        .size()
        .unstack(fill_value=0)
        .reindex(index=list(classes))
    )
    for col in ("train", "val", "test"):
        if col not in counts.columns:
            counts[col] = 0
    counts = counts[["train", "val", "test"]]

    fig, ax = plt.subplots(figsize=(12, 6))
    x = np.arange(len(classes))
    width = 0.65

    ax.bar(x, counts["train"], width, label="Train (70%)", color="#2b6cb0")
    ax.bar(x, counts["val"], width, bottom=counts["train"], label="Validation (15%)", color="#ed8936")
    ax.bar(
        x,
        counts["test"],
        width,
        bottom=counts["train"] + counts["val"],
        label="Test (15%)",
        color="#38a169",
    )

    totals = counts.sum(axis=1)
    for i, total in enumerate(totals):
        ax.text(i, total + 35, f"{int(total)}", ha="center", va="bottom", fontsize=9, fontweight="bold")

    ax.set_title("EuroSAT RGB Dataset Class Distribution Across Stratified Splits", fontsize=13, fontweight="bold")
    ax.set_xlabel("Land Use / Land Cover Class")
    ax.set_ylabel("Number of Images")
    ax.set_xticks(x)
    ax.set_xticklabels(classes, rotation=30, ha="right")
    ax.set_ylim(0, totals.max() * 1.12)
    ax.legend(loc="upper right")
    plt.tight_layout()
    fig.savefig(output_path, bbox_inches="tight")
    plt.close(fig)


def plot_sample_images(
    image_root: Path,
    splits_df: pd.DataFrame,
    classes: Sequence[str],
    output_path: Path,
    seed: int = 42,
) -> None:
    """Plot representative RGB sample images from all 10 EuroSAT classes."""
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    rng = np.random.default_rng(seed)
    fig, axes = plt.subplots(2, 5, figsize=(14, 6))
    axes_flat = axes.ravel()

    for idx, cls_name in enumerate(classes):
        cls_rows = splits_df[splits_df["class_name"] == cls_name]
        chosen_idx = rng.integers(0, len(cls_rows))
        rel_path = cls_rows.iloc[chosen_idx]["rel_path"]
        with Image.open(Path(image_root) / rel_path) as img:
            img_rgb = img.convert("RGB")
            axes_flat[idx].imshow(img_rgb)
        axes_flat[idx].set_title(cls_name, fontsize=11, fontweight="bold")
        axes_flat[idx].axis("off")

    fig.suptitle("Sample RGB Images from All 10 EuroSAT LULC Classes (64x64)", fontsize=14, fontweight="bold")
    plt.tight_layout()
    fig.savefig(output_path, bbox_inches="tight")
    plt.close(fig)


def plot_training_curves(
    histories: Dict[str, pd.DataFrame],
    plots_dir: Path,
) -> None:
    """Generate the 4 required training/validation accuracy and loss curve plots."""
    plots_dir = Path(plots_dir)
    plots_dir.mkdir(parents=True, exist_ok=True)

    palette = {
        "ResNet50": "#1f77b4",
        "ResNet50-GCN": "#2ca02c",
        "ResNet50-GAT": "#d62728",
    }

    specs = [
        ("train_acc", "Training Accuracy Curves", "Accuracy (%)", 100.0, "training_accuracy_curves.png"),
        ("val_acc", "Validation Accuracy Curves", "Accuracy (%)", 100.0, "validation_accuracy_curves.png"),
        ("train_loss", "Training Loss Curves", "Cross-Entropy Loss", 1.0, "training_loss_curves.png"),
        ("val_loss", "Validation Loss Curves", "Cross-Entropy Loss", 1.0, "validation_loss_curves.png"),
    ]

    for col, title, ylabel, scale, filename in specs:
        fig, ax = plt.subplots(figsize=(9, 5.5))
        for model_label, df in histories.items():
            color = palette.get(model_label, None)
            ax.plot(
                df["epoch"],
                df[col] * scale,
                marker="o",
                markersize=3.5,
                linewidth=2.0,
                label=model_label,
                color=color,
            )
        ax.set_title(title, fontsize=13, fontweight="bold")
        ax.set_xlabel("Epoch")
        ax.set_ylabel(ylabel)
        ax.legend()
        plt.tight_layout()
        fig.savefig(plots_dir / filename, bbox_inches="tight")
        plt.close(fig)


def plot_confusion_matrix(
    cm_csv_path: Path,
    model_title: str,
    output_path: Path,
) -> None:
    """Render and save a clean heatmap confusion matrix from a saved CSV."""
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    cm_df = pd.read_csv(cm_csv_path, index_col=0)
    fig, ax = plt.subplots(figsize=(10.5, 8.5))
    sns.heatmap(
        cm_df,
        annot=True,
        fmt="d",
        cmap="Blues",
        cbar=True,
        linewidths=0.4,
        ax=ax,
    )
    ax.set_title(f"{model_title} Confusion Matrix (Test Set)", fontsize=13, fontweight="bold")
    ax.set_xlabel("Predicted Class", fontsize=11)
    ax.set_ylabel("True Class", fontsize=11)
    plt.xticks(rotation=35, ha="right")
    plt.yticks(rotation=0)
    plt.tight_layout()
    fig.savefig(output_path, bbox_inches="tight")
    plt.close(fig)


def plot_model_comparisons(
    summaries: List[Dict[str, Any]],
    classes: Sequence[str],
    plots_dir: Path,
) -> None:
    """Generate test accuracy comparison, macro F1 comparison, and per-class comparison plots."""
    plots_dir = Path(plots_dir)
    plots_dir.mkdir(parents=True, exist_ok=True)

    names = [s["display_name"] for s in summaries]
    colors = ["#1f77b4", "#2ca02c", "#d62728"][: len(names)]

    # 1. Test Accuracy comparison
    test_accs = [s["test_accuracy"] * 100.0 for s in summaries]
    fig, ax = plt.subplots(figsize=(8, 5))
    bars = ax.bar(names, test_accs, color=colors, width=0.5)
    for bar, val in zip(bars, test_accs):
        ax.text(bar.get_x() + bar.get_width() / 2, val + 0.3, f"{val:.2f}%", ha="center", fontweight="bold")
    ax.set_title("Model Comparison: Test Accuracy (%)", fontsize=13, fontweight="bold")
    ax.set_ylabel("Test Accuracy (%)")
    ax.set_ylim(max(0.0, min(test_accs) - 5.0), min(100.0, max(test_accs) + 2.5))
    plt.tight_layout()
    fig.savefig(plots_dir / "test_accuracy_comparison.png", bbox_inches="tight")
    plt.close(fig)

    # 2. Macro F1 comparison
    macro_f1s = [s["macro_f1"] * 100.0 for s in summaries]
    fig, ax = plt.subplots(figsize=(8, 5))
    bars = ax.bar(names, macro_f1s, color=colors, width=0.5)
    for bar, val in zip(bars, macro_f1s):
        ax.text(bar.get_x() + bar.get_width() / 2, val + 0.3, f"{val:.2f}%", ha="center", fontweight="bold")
    ax.set_title("Model Comparison: Macro F1-Score (%)", fontsize=13, fontweight="bold")
    ax.set_ylabel("Macro F1-Score (%)")
    ax.set_ylim(max(0.0, min(macro_f1s) - 5.0), min(100.0, max(macro_f1s) + 2.5))
    plt.tight_layout()
    fig.savefig(plots_dir / "macro_f1_comparison.png", bbox_inches="tight")
    plt.close(fig)

    # 3. Per-class accuracy comparison
    x = np.arange(len(classes))
    n_models = len(summaries)
    bar_width = 0.8 / max(1, n_models)

    fig, ax = plt.subplots(figsize=(14, 6))
    for i, summary in enumerate(summaries):
        cls_map = {row["class"]: row["accuracy"] * 100.0 for row in summary["per_class_metrics"]}
        vals = [cls_map[c] for c in classes]
        offset = (i - (n_models - 1) / 2.0) * bar_width
        ax.bar(x + offset, vals, width=bar_width, label=summary["display_name"], color=colors[i])

    ax.set_title("Per-Class Test Accuracy Comparison Across Models", fontsize=13, fontweight="bold", pad=28)
    ax.set_xlabel("LULC Class")
    ax.set_ylabel("Per-Class Accuracy (%)")
    ax.set_xticks(x)
    ax.set_xticklabels(classes, rotation=30, ha="right")
    ax.set_ylim(75.0, 102.0)
    ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1.01), ncol=3, frameon=True)
    plt.tight_layout()
    fig.savefig(plots_dir / "per_class_performance_comparison.png", bbox_inches="tight")
    plt.close(fig)
