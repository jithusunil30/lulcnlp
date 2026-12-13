"""Generate comparative study charts and Word (.docx) report comparing the base paper with all trained models."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from docx import Document
from docx.enum.table import WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml import OxmlElement, parse_xml
from docx.oxml.ns import nsdecls, qn
from docx.shared import Inches, Pt, RGBColor
from statsmodels.stats.contingency_tables import mcnemar
from statsmodels.stats.multitest import multipletests


PROJECT_ROOT = Path(__file__).resolve().parent
RESULTS_DIR = PROJECT_ROOT / "results"
FIG_DIR = RESULTS_DIR / "figures_study"
DOCX_PATH = RESULTS_DIR / "Comparative_Study_Base_Paper_vs_Trained_Models.docx"


plt.rcParams.update(
    {
        "figure.dpi": 150,
        "savefig.dpi": 300,
        "axes.grid": True,
        "grid.alpha": 0.28,
        "font.size": 10,
    }
)


def bootstrap_acc_ci(y_true: np.ndarray, y_pred: np.ndarray, n_resamples: int = 1000, seed: int = 42):
    rng = np.random.default_rng(seed)
    correct = (y_true == y_pred).astype(np.float64)
    idx = rng.integers(0, len(correct), size=(n_resamples, len(correct)))
    accs = correct[idx].mean(axis=1)
    lo, hi = np.percentile(accs, [2.5, 97.5])
    return float(lo), float(hi)


def load_all_observed_records() -> tuple[List[Dict[str, Any]], List[Dict[str, Any]], pd.DataFrame]:
    """Load exact saved metrics from Task 1 (70/15/15) and Extension (70/20/10) runs."""
    paper_rows = [
        {
            "group": "Base Paper (Alam et al., 2026)",
            "model": "ResNet50 Model 3 (Paper Best)",
            "split": "70/20/10 (2,700 test)",
            "mode": "Fine-tune (BN frozen)",
            "params": 17_689_994,
            "epochs": "N/R",
            "train_time_s": None,
            "val_loss": None,
            "train_acc": 98.43,
            "val_acc": 97.39,
            "test_acc": 96.96,
            "macro_f1": None,
            "errors": 82,
            "test_size": 2700,
            "error_rate_pct": 82 / 2700 * 100,
            "ac_pc_err": None,
            "hw_rv_err": None,
            "pc_pa_err": None,
        },
        {
            "group": "Base Paper (Alam et al., 2026)",
            "model": "ResNet50 Model 2 (Paper)",
            "split": "70/20/10 (2,700 test)",
            "mode": "Linear Probe (2-hid)",
            "params": 1_182_986,
            "epochs": "N/R",
            "train_time_s": None,
            "val_loss": None,
            "train_acc": 92.97,
            "val_acc": 93.52,
            "test_acc": 93.37,
            "macro_f1": None,
            "errors": 179,
            "test_size": 2700,
            "error_rate_pct": 179 / 2700 * 100,
            "ac_pc_err": None,
            "hw_rv_err": None,
            "pc_pa_err": None,
        },
        {
            "group": "Base Paper (Alam et al., 2026)",
            "model": "ResNet50 Model 1 (Paper)",
            "split": "70/20/10 (2,700 test)",
            "mode": "Linear Probe (1-lin)",
            "params": 20_490,
            "epochs": "N/R",
            "train_time_s": None,
            "val_loss": None,
            "train_acc": 93.50,
            "val_acc": 93.11,
            "test_acc": 91.33,
            "macro_f1": None,
            "errors": 234,
            "test_size": 2700,
            "error_rate_pct": 234 / 2700 * 100,
            "ac_pc_err": None,
            "hw_rv_err": None,
            "pc_pa_err": None,
        },
        {
            "group": "Base Paper (Alam et al., 2026)",
            "model": "AlexNet Model 2 (Paper Best)",
            "split": "70/20/10 (2,700 test)",
            "mode": "Frozen Backbone",
            "params": 48_251_914,
            "epochs": "N/R",
            "train_time_s": None,
            "val_loss": None,
            "train_acc": 88.91,
            "val_acc": 92.09,
            "test_acc": 91.56,
            "macro_f1": None,
            "errors": 228,
            "test_size": 2700,
            "error_rate_pct": 228 / 2700 * 100,
            "ac_pc_err": None,
            "hw_rv_err": None,
            "pc_pa_err": None,
        },
        {
            "group": "Base Paper (Alam et al., 2026)",
            "model": "Custom CNN Model 3 (Paper)",
            "split": "70/20/10 (2,700 test)",
            "mode": "Scratch",
            "params": 2_243_547,
            "epochs": "N/R",
            "train_time_s": None,
            "val_loss": None,
            "train_acc": 97.44,
            "val_acc": 90.62,
            "test_acc": 91.52,
            "macro_f1": None,
            "errors": 229,
            "test_size": 2700,
            "error_rate_pct": 229 / 2700 * 100,
            "ac_pc_err": None,
            "hw_rv_err": None,
            "pc_pa_err": None,
        },
    ]

    trained_rows: List[Dict[str, Any]] = []
    task1_specs = [
        ("ResNet50 Baseline (70/15/15)", "resnet50_baseline", "Fine-tune (BN frozen)"),
        ("ResNet50-GCN (70/15/15)", "resnet50_gcn", "Fine-tune (BN frozen)"),
        ("ResNet50-GAT (70/15/15)", "resnet50_gat", "Fine-tune (BN frozen)"),
    ]
    for label, key, mode in task1_specs:
        ts = json.loads((PROJECT_ROOT / "checkpoints" / key / "train_summary.json").read_text())
        m = json.loads((PROJECT_ROOT / "outputs" / "results" / f"{key}_metrics.json").read_text())
        cp = m["confusing_pair_errors"]
        trained_rows.append(
            {
                "group": "Phase 1: ResNet50 & GNN (70/15/15)",
                "model": label,
                "split": "70/15/15 (4,050 test)",
                "mode": mode,
                "params": m["trainable_parameters"],
                "epochs": f"{ts['best_epoch']} / {ts['epochs_ran']}",
                "train_time_s": m["training_time_sec"],
                "val_loss": ts["best_val_loss"],
                "train_acc": m["training_accuracy"] * 100,
                "val_acc": m["validation_accuracy"] * 100,
                "test_acc": m["test_accuracy"] * 100,
                "macro_f1": m["macro_f1"] * 100,
                "errors": m["misclassified_images"],
                "test_size": m["test_set_size"],
                "error_rate_pct": m["misclassified_images"] / m["test_set_size"] * 100,
                "ac_pc_err": cp["AnnualCrop_vs_PermanentCrop"]["total_pair_errors"],
                "hw_rv_err": cp["Highway_vs_River"]["total_pair_errors"],
                "pc_pa_err": cp["PermanentCrop_vs_Pasture"]["total_pair_errors"],
                "inf_time_s": m["inference_time_sec"],
                "kappa": m["cohens_kappa"],
            }
        )

    ext_order = [
        ("resnet50_m3__linear_probe__seed42", "ResNet50-M3 (Linear Probe)", "Linear Probe"),
        ("resnet50_m3__fine_tune__seed42", "ResNet50-M3 (Fine-Tune)", "Fine-tune (BN frozen)"),
        ("convnext_tiny__linear_probe__seed42", "ConvNeXt-Tiny (Linear Probe)", "Linear Probe"),
        ("convnext_tiny__fine_tune__seed42", "ConvNeXt-Tiny (Fine-Tune)", "Fine-tune"),
        ("vit_b16__linear_probe__seed42", "ViT-B/16 (Linear Probe)", "Linear Probe"),
        ("vit_b16__fine_tune__seed42", "ViT-B/16 (Fine-Tune)", "Fine-tune"),
        ("swin_t__linear_probe__seed42", "Swin-T (Linear Probe)", "Linear Probe"),
    ]
    for run_name, label, mode in ext_order:
        m = json.loads((PROJECT_ROOT / "outputs_ext" / "runs" / run_name / "metrics.json").read_text())
        ts = json.loads((PROJECT_ROOT / "checkpoints_ext" / run_name / "train_summary.json").read_text())
        cp = m["confusing_pair_errors"]
        trained_rows.append(
            {
                "group": "Phase 2: Multi-Arch Benchmark (70/20/10)",
                "model": label,
                "split": "70/20/10 (2,700 test)",
                "mode": mode,
                "params": m["trainable_parameters"],
                "epochs": f"{ts['best_epoch']} / {ts['epochs_ran']}",
                "train_time_s": m["training_time_sec"],
                "val_loss": ts["best_val_loss"],
                "train_acc": m["training_accuracy"] * 100,
                "val_acc": m["validation_accuracy"] * 100,
                "test_acc": m["test_accuracy"] * 100,
                "macro_f1": m["macro_f1"] * 100,
                "errors": m["misclassified_images"],
                "test_size": m["test_set_size"],
                "error_rate_pct": m["misclassified_images"] / m["test_set_size"] * 100,
                "ac_pc_err": cp["AnnualCrop_vs_PermanentCrop"]["total_pair_errors"],
                "hw_rv_err": cp["Highway_vs_River"]["total_pair_errors"],
                "pc_pa_err": cp["PermanentCrop_vs_Pasture"]["total_pair_errors"],
                "inf_time_s": m["inference_time_sec"],
                "kappa": m["cohens_kappa"],
                "run_name": run_name,
            }
        )

    # Paired McNemar + Bootstrap CI on 2,700 test images vs resnet50_m3__fine_tune__seed42
    base_pred_df = pd.read_csv(PROJECT_ROOT / "outputs_ext" / "runs" / "resnet50_m3__fine_tune__seed42" / "test_predictions.csv")
    y_true = base_pred_df["label"].to_numpy()
    base_pred = base_pred_df["pred_label"].to_numpy()

    stat_rows = []
    for run_name, label, _ in ext_order:
        df_p = pd.read_csv(PROJECT_ROOT / "outputs_ext" / "runs" / run_name / "test_predictions.csv")
        yp = df_p["pred_label"].to_numpy()
        ci_lo, ci_hi = bootstrap_acc_ci(y_true, yp, n_resamples=1000, seed=42)
        acc = float((y_true == yp).mean()) * 100
        if run_name == "resnet50_m3__fine_tune__seed42":
            stat_rows.append(
                {
                    "model": label,
                    "acc_pct": acc,
                    "ci95": f"[{ci_lo*100:.2f}%, {ci_hi*100:.2f}%]",
                    "m_only": "-",
                    "b_only": "-",
                    "p_raw": np.nan,
                }
            )
        else:
            a_ok = y_true == yp
            b_ok = y_true == base_pred
            n11 = int(np.sum(a_ok & b_ok))
            n10 = int(np.sum(a_ok & ~b_ok))
            n01 = int(np.sum(~a_ok & b_ok))
            n00 = int(np.sum(~a_ok & ~b_ok))
            exact = (n10 + n01) < 25
            res = mcnemar([[n11, n10], [n01, n00]], exact=exact, correction=not exact)
            stat_rows.append(
                {
                    "model": label,
                    "acc_pct": acc,
                    "ci95": f"[{ci_lo*100:.2f}%, {ci_hi*100:.2f}%]",
                    "m_only": str(n10),
                    "b_only": str(n01),
                    "p_raw": float(res.pvalue),
                }
            )

    stat_df = pd.DataFrame(stat_rows)
    mask = stat_df["p_raw"].notna()
    stat_df["p_holm"] = np.nan
    stat_df["sig_005"] = "-"
    if mask.any():
        rej, ph, _, _ = multipletests(stat_df.loc[mask, "p_raw"].to_numpy(), alpha=0.05, method="holm")
        stat_df.loc[mask, "p_holm"] = ph
        stat_df.loc[mask, "sig_005"] = ["Yes" if r else "No" for r in rej]

    return paper_rows, trained_rows, stat_df


def generate_figures(paper_rows: List[Dict[str, Any]], trained_rows: List[Dict[str, Any]]) -> Dict[str, Path]:
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    paths: Dict[str, Path] = {}

    # 1. Accuracy & Error Rate comparison (Paper ResNet50 M3 & M2 vs all trained models)
    selected_paper = [paper_rows[0], paper_rows[1]]  # ResNet50 M3 & M2
    combined = selected_paper + trained_rows
    labels = [r["model"] for r in combined]
    accs = [r["test_acc"] for r in combined]
    errs = [r["error_rate_pct"] for r in combined]
    colors = []
    for r in combined:
        if "Base Paper" in r["group"]:
            colors.append("#718096")
        elif "Phase 1" in r["group"]:
            colors.append("#2b6cb0")
        elif "Linear Probe" in r["mode"]:
            colors.append("#ed8936")
        else:
            colors.append("#2f855a")

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 6.2))
    y_pos = np.arange(len(labels))
    ax1.barh(y_pos, accs, color=colors, height=0.68)
    for i, v in enumerate(accs):
        ax1.text(v + 0.15, i, f"{v:.2f}%", va="center", fontsize=8.5, fontweight="bold")
    ax1.set_yticks(y_pos)
    ax1.set_yticklabels(labels, fontsize=8.5)
    ax1.invert_yaxis()
    ax1.set_xlim(88.0, 100.8)
    ax1.axvline(96.96, color="#c53030", linestyle="--", linewidth=1.2, label="Paper ResNet50-M3 (96.96%)")
    ax1.set_title("Test Accuracy (%) vs. Base Paper Reference", fontweight="bold")
    ax1.set_xlabel("Test Accuracy (%)")
    ax1.legend(loc="lower right", fontsize=8)

    ax2.barh(y_pos, errs, color=colors, height=0.68)
    for i, (er, r) in enumerate(zip(errs, combined)):
        ax2.text(er + 0.12, i, f"{er:.2f}% ({r['errors']}/{r['test_size']})", va="center", fontsize=8.5)
    ax2.set_yticks(y_pos)
    ax2.set_yticklabels([""] * len(labels))
    ax2.invert_yaxis()
    ax2.set_xlim(0.0, max(errs) + 3.2)
    ax2.axvline(82 / 2700 * 100, color="#c53030", linestyle="--", linewidth=1.2, label="Paper ResNet50-M3 (3.04%)")
    ax2.set_title("Test Error Rate (%) & Misclassified Count", fontweight="bold")
    ax2.set_xlabel("Test Error Rate (%)")
    ax2.legend(loc="lower right", fontsize=8)

    plt.tight_layout()
    p1 = FIG_DIR / "accuracy_and_error_vs_paper.png"
    fig.savefig(p1, bbox_inches="tight")
    plt.close(fig)
    paths["acc_err"] = p1

    # 2. Best Validation Loss across all 10 trained models
    t_labels = [r["model"] for r in trained_rows]
    v_losses = [r["val_loss"] for r in trained_rows]
    t_colors = ["#2b6cb0" if "Phase 1" in r["group"] else ("#ed8936" if "Linear" in r["mode"] else "#2f855a") for r in trained_rows]

    fig, ax = plt.subplots(figsize=(11, 5.2))
    x = np.arange(len(t_labels))
    bars = ax.bar(x, v_losses, color=t_colors, width=0.6)
    for bar, val in zip(bars, v_losses):
        ax.text(bar.get_x() + bar.get_width() / 2, val + 0.005, f"{val:.4f}", ha="center", va="bottom", fontsize=8.5, fontweight="bold")
    ax.set_xticks(x)
    ax.set_xticklabels(t_labels, rotation=28, ha="right", fontsize=8.5)
    ax.set_ylabel("Best Validation Cross-Entropy Loss")
    ax.set_ylim(0, max(v_losses) * 1.16)
    ax.set_title("Best Validation Loss Across All Trained Models (Lower is Better)", fontweight="bold")
    plt.tight_layout()
    p2 = FIG_DIR / "validation_loss_comparison.png"
    fig.savefig(p2, bbox_inches="tight")
    plt.close(fig)
    paths["val_loss"] = p2

    # 3. Training Time (minutes) vs Test Accuracy (%)
    times_min = [r["train_time_s"] / 60.0 for r in trained_rows]
    test_accs = [r["test_acc"] for r in trained_rows]
    sizes = [max(80, np.sqrt(r["params"]) * 0.08) for r in trained_rows]

    fig, ax = plt.subplots(figsize=(11, 6.2))
    offset_map = {
        "ConvNeXt-Tiny (Fine-Tune)": (8, 6),
        "ResNet50 Baseline (70/15/15)": (8, -12),
        "ResNet50-GAT (70/15/15)": (-65, 11),
        "ResNet50-GCN (70/15/15)": (-18, 13),
        "ResNet50-M3 (Fine-Tune)": (-35, -22),
        "ViT-B/16 (Fine-Tune)": (-30, 11),
        "Swin-T (Linear Probe)": (8, 5),
        "ConvNeXt-Tiny (Linear Probe)": (-55, -16),
        "ResNet50-M3 (Linear Probe)": (8, 4),
        "ViT-B/16 (Linear Probe)": (8, 4),
    }
    for r, tm, acc, sz, col in zip(trained_rows, times_min, test_accs, sizes, t_colors):
        ax.scatter(tm, acc, s=sz, color=col, alpha=0.82, edgecolors="black", linewidths=0.8)
        dx, dy = offset_map.get(r["model"], (6, 5))
        ax.annotate(r["model"], (tm, acc), xytext=(dx, dy), textcoords="offset points", fontsize=8.2)
    ax.axhline(96.96, color="#c53030", linestyle="--", linewidth=1.2, label="Paper ResNet50-M3 Test Acc (96.96%)")
    ax.set_xlabel("Total Training Time (minutes, RTX 3050 6GB)")
    ax.set_ylabel("Test Accuracy (%)")
    ax.set_title("Training Time vs. Test Accuracy Trade-off (Bubble Size ~ Trainable Parameters)", fontweight="bold")
    ax.set_xlim(52, 160)
    ax.set_ylim(89.5, 99.6)
    ax.legend(loc="lower right")
    plt.tight_layout()
    p3 = FIG_DIR / "training_time_vs_accuracy.png"
    fig.savefig(p3, bbox_inches="tight")
    plt.close(fig)
    paths["time_acc"] = p3

    # 4. Confusing Pair Errors across all 10 trained models
    fig, ax = plt.subplots(figsize=(12, 5.5))
    x = np.arange(len(t_labels))
    w = 0.26
    ac_pc = [r["ac_pc_err"] for r in trained_rows]
    hw_rv = [r["hw_rv_err"] for r in trained_rows]
    pc_pa = [r["pc_pa_err"] for r in trained_rows]

    ax.bar(x - w, ac_pc, width=w, label="AnnualCrop <-> PermanentCrop", color="#c53030")
    ax.bar(x, hw_rv, width=w, label="Highway <-> River", color="#2b6cb0")
    ax.bar(x + w, pc_pa, width=w, label="PermanentCrop <-> Pasture", color="#38a169")
    for i in range(len(x)):
        ax.text(x[i] - w, ac_pc[i] + 0.3, str(ac_pc[i]), ha="center", fontsize=7.5)
        ax.text(x[i], hw_rv[i] + 0.3, str(hw_rv[i]), ha="center", fontsize=7.5)
        ax.text(x[i] + w, pc_pa[i] + 0.3, str(pc_pa[i]), ha="center", fontsize=7.5)
    ax.set_xticks(x)
    ax.set_xticklabels(t_labels, rotation=28, ha="right", fontsize=8.5)
    ax.set_ylabel("Misclassified Test Images (Bidirectional Pair Count)")
    ax.set_title("Confusing Class-Pair Errors Across Trained Models", fontweight="bold")
    ax.legend()
    plt.tight_layout()
    p4 = FIG_DIR / "confusing_pairs_comparison.png"
    fig.savefig(p4, bbox_inches="tight")
    plt.close(fig)
    paths["pairs"] = p4

    return paths


def _shade_cell(cell, hex_color: str) -> None:
    shading = parse_xml(f'<w:shd {nsdecls("w")} w:fill="{hex_color}"/>')
    cell._tc.get_or_add_tcPr().append(shading)


def _add_styled_table(doc: Document, headers: List[str], rows: List[List[str]]) -> None:
    table = doc.add_table(rows=1 + len(rows), cols=len(headers))
    table.style = "Table Grid"
    table.alignment = WD_TABLE_ALIGNMENT.CENTER

    hdr_cells = table.rows[0].cells
    for j, h in enumerate(headers):
        hdr_cells[j].text = h
        _shade_cell(hdr_cells[j], "1F4E78")
        for p in hdr_cells[j].paragraphs:
            for r in p.runs:
                r.bold = True
                r.font.size = Pt(8.5)
                r.font.color.rgb = RGBColor(255, 255, 255)

    for i, row_vals in enumerate(rows):
        cells = table.rows[i + 1].cells
        bg = "F2F6FA" if i % 2 == 1 else "FFFFFF"
        for j, val in enumerate(row_vals):
            cells[j].text = str(val)
            _shade_cell(cells[j], bg)
            for p in cells[j].paragraphs:
                for r in p.runs:
                    r.font.size = Pt(8.5)


def build_docx(
    paper_rows: List[Dict[str, Any]],
    trained_rows: List[Dict[str, Any]],
    stat_df: pd.DataFrame,
    fig_paths: Dict[str, Path],
) -> Path:
    doc = Document()
    style = doc.styles["Normal"]
    style.font.name = "Calibri"
    style.font.size = Pt(10.5)

    # Title
    title = doc.add_heading("Comparative Study: Base Paper Reference Models vs. Trained Architectures on EuroSAT LULC", level=0)
    title.alignment = WD_ALIGN_PARAGRAPH.CENTER

    meta = doc.add_paragraph()
    meta.alignment = WD_ALIGN_PARAGRAPH.CENTER
    r = meta.add_run(
        "Reference Paper: Alam et al., Ecological Informatics 95 (2026), Article 103786 (DOI: 10.1016/j.ecoinf.2026.103786)\n"
        "Hardware: NVIDIA GeForce RTX 3050 6GB Laptop GPU | Date: December 2026"
    )
    r.italic = True
    r.font.size = Pt(9.5)

    # 1. Executive Summary
    doc.add_heading("1. Executive Summary", level=1)
    doc.add_paragraph(
        "This report presents a quantitative comparative study between the baseline models reported in Alam et al. (2026) "
        "and all ten models trained to date in this workspace on the EuroSAT RGB dataset (27,000 images, 10 classes). "
        "The trained models span two experimental phases: (1) Phase 1 on a 70/15/15 split (4,050 test images) evaluating "
        "ResNet50-Baseline, ResNet50-GCN, and ResNet50-GAT; and (2) Phase 2 on the paper's 70/20/10 split (2,700 test images, seed=42) "
        "evaluating ResNet50-M3, ConvNeXt-Tiny, ViT-B/16, and Swin-T under both linear probing and full fine-tuning."
    )
    bullets = [
        "Highest Overall Accuracy & Lowest Errors: Fine-tuned ConvNeXt-Tiny achieved 98.89% test accuracy (30 errors out of 2,700; 1.11% error rate) and the lowest validation loss (0.0413) in the shortest fine-tuning time (3,496.4s / 58.3 min), outperforming the base paper's best ResNet50 Model 3 (96.96% accuracy, 82 errors) by +1.93 percentage points (-52 errors).",
        "Vision Transformer Comparison: Fine-tuned ViT-B/16 achieved 98.59% test accuracy (38 errors, val_loss=0.0442) in 8,720.9s (145.3 min), "
        "directionally above our paired ResNet50-M3 fine-tuned reproduction (98.37%, 44 errors; McNemar p_raw=0.4795, not statistically different on 1 seed) "
        "while reducing AnnualCrop <-> PermanentCrop errors to just 4.",
        "Reproducing the Base Paper ResNet50-M3: On the identical 70/20/10 split (2,700 test images), our fine-tuned ResNet50-M3 achieved 98.37% test accuracy (44 errors, val_loss=0.0489) and linear-probed ResNet50-M3 achieved 93.59% (173 errors, val_loss=0.1702)—closely tracking the paper's ResNet50 Model 2 (93.37%, 179 errors) while exceeding Model 3 (96.96%, 82 errors) due to ImageNet normalization, data augmentation, and AdamW + ReduceLROnPlateau scheduling.",
        "Graph Neural Network Hybrid Gains (Phase 1, 70/15/15): Replacing ResNet50's heavy layer4 with a 2-layer GCN or GAT over layer3 (14x14 nodes) improved test accuracy from 98.30% (69/4,050 errors) to 98.40% (65/4,050 errors) for ResNet50-GCN and 98.32% (68/4,050 errors) for ResNet50-GAT while cutting trainable parameters by ~63–64% (from 24.64M to 8.88M–9.08M), at a cost of ~1.6–1.8x longer training time.",
        "Scope Note (In-Progress Runs): Swin-T (fine-tune) was paused at Epoch 9/25 (reaching 98.44% validation accuracy and 0.0554 val_loss at Epoch 8) and is excluded from completed test tables; DOFA-Base (RGB & All-13) runs remain queued.",
    ]
    for b in bullets:
        doc.add_paragraph(b, style="List Bullet")

    # 2. Protocol Differences
    doc.add_heading("2. Experimental Protocol Comparison vs. Base Paper", level=1)
    proto_headers = ["Dimension", "Base Paper (Alam et al., 2026)", "Phase 1 (ResNet50 & GNN)", "Phase 2 (Multi-Arch Extension)"]
    proto_rows = [
        ["Train / Val / Test Split", "70% / 20% / 10% (2,700 test)", "70% / 15% / 15% (4,050 test)", "70% / 20% / 10% (2,700 test)"],
        ["Normalization", "Mean (0.5, 0.5, 0.5), Std (0.5, 0.5, 0.5)", "ImageNet Mean/Std", "ImageNet Mean/Std"],
        ["Training Augmentation", "Resize(224x224) only reported", "H/V Flip, ±15° Rot, ColorJitter", "H/V Flip, ±15° Rot, ColorJitter"],
        ["Optimizer & LR", "Adam, lr=1e-3", "AdamW, lr=1e-4, ReduceLROnPlateau", "AdamW, lr=1e-4, ReduceLROnPlateau"],
        ["Early Stopping", "patience=5, min_delta=0.001", "patience=7, min_delta=0.001 (max 50 ep)", "patience=5, min_delta=0.001 (max 25 ep)"],
        ["Hardware", "NVIDIA RTX A6000", "NVIDIA RTX 3050 6GB Laptop GPU", "NVIDIA RTX 3050 6GB Laptop GPU"],
        ["Training Time & Val Loss", "Not numerically reported in Table 5", "Logged per epoch & total (s)", "Logged per epoch & total (s)"],
    ]
    _add_styled_table(doc, proto_headers, proto_rows)

    # 3. Master Quantitative Comparison Table
    doc.add_heading("3. Master Comparison: Training Time, Accuracy, Validation Loss, and Errors", level=1)
    doc.add_paragraph(
        "Table 2 summarizes every reference model from Alam et al. (2026) alongside all ten completed models trained in this study. "
        "Because Phase 1 evaluated on 4,050 test images (15%) whereas Phase 2 and the base paper evaluated on 2,700 test images (10%), "
        "both raw misclassified counts and normalized test error rates (%) are reported."
    )
    main_headers = [
        "Model", "Split", "Epochs (Best/Ran)", "Train Time", "Best Val Loss",
        "Train Acc", "Val Acc", "Test Acc", "Errors (Rate)", "Trainable Params"
    ]
    main_rows: List[List[str]] = []
    for r in paper_rows + trained_rows:
        t_str = f"{r['train_time_s']:.1f}s ({r['train_time_s']/60:.1f}m)" if r["train_time_s"] is not None else "Not reported"
        vl_str = f"{r['val_loss']:.4f}" if r["val_loss"] is not None else "Not reported"
        main_rows.append([
            r["model"],
            r["split"],
            str(r["epochs"]),
            t_str,
            vl_str,
            f"{r['train_acc']:.2f}%",
            f"{r['val_acc']:.2f}%",
            f"{r['test_acc']:.2f}%",
            f"{r['errors']}/{r['test_size']} ({r['error_rate_pct']:.2f}%)",
            f"{r['params']:,}",
        ])
    _add_styled_table(doc, main_headers, main_rows)

    # Embed Fig 1 and Fig 2
    doc.add_heading("4. Accuracy, Error Rate, and Validation Loss Visualizations", level=1)
    doc.add_picture(str(fig_paths["acc_err"]), width=Inches(6.5))
    cap1 = doc.add_paragraph("Figure 1: Test accuracy (%) and test error rate (%) across all completed models compared against the base paper's ResNet50 Model 3 reference (96.96%, 82/2,700 errors).")
    cap1.alignment = WD_ALIGN_PARAGRAPH.CENTER
    cap1.runs[0].italic = True
    cap1.runs[0].font.size = Pt(9)

    doc.add_picture(str(fig_paths["val_loss"]), width=Inches(6.3))
    cap2 = doc.add_paragraph("Figure 2: Best validation cross-entropy loss across all ten trained models. Fine-tuned ConvNeXt-Tiny achieved the lowest loss (0.0413).")
    cap2.alignment = WD_ALIGN_PARAGRAPH.CENTER
    cap2.runs[0].italic = True
    cap2.runs[0].font.size = Pt(9)

    # 5. Training Time & Efficiency Analysis
    doc.add_heading("5. Training Time vs. Accuracy & Parameter Efficiency", level=1)
    doc.add_paragraph(
        "Training time on the RTX 3050 6GB GPU varied substantially across architectures due to convergence speed (early stopping) "
        "and computational structure:\n"
        "- Fastest High-Accuracy Model: ConvNeXt-Tiny (fine-tune) converged in just 12 epochs (best at Epoch 7) in 3,496.4s (58.3 min), "
        "achieving the highest accuracy (98.89%) and fastest inference (11.11s for 2,700 images = 4.11 ms/img).\n"
        "- ResNet50-M3 vs. GNN Hybrids: On the 70/15/15 split, ResNet50-GCN and ResNet50-GAT used ~63–64% fewer trainable parameters "
        "(8.88M and 9.08M vs. 24.64M) and beat ResNet50's test accuracy (98.40% and 98.32% vs. 98.30%), but sparse PyG graph message "
        "passing increased training time to 7,806.8s (130.1 min) and 7,042.9s (117.4 min) compared to 4,296.9s (71.6 min) for cuDNN ResNet50.\n"
        "- ViT-B/16 Fine-Tuning Cost: ViT-B/16 (85.81M params) required 8,720.9s (145.3 min, 20 epochs) to reach 98.59% test accuracy, "
        "and its frozen linear-probe features (90.70%, val_loss=0.2758) lagged CNN/Swin linear probes (93.48–94.48%) because self-supervised/ImageNet ViT CLS representations benefit strongly from end-to-end adaptation."
    )
    doc.add_picture(str(fig_paths["time_acc"]), width=Inches(6.2))
    cap3 = doc.add_paragraph("Figure 3: Training time (minutes) vs. test accuracy (%) across all ten completed models on the RTX 3050 6GB GPU.")
    cap3.alignment = WD_ALIGN_PARAGRAPH.CENTER
    cap3.runs[0].italic = True
    cap3.runs[0].font.size = Pt(9)

    # 6. Statistical Significance on Paired 2,700 Test Set
    doc.add_heading("6. Paired Statistical Comparison (70/20/10 Test Set, n = 2,700)", level=1)
    doc.add_paragraph(
        "Table 3 reports 1,000-resample bootstrap 95% confidence intervals and paired McNemar tests (with Holm-Bonferroni correction) "
        "comparing each completed Phase 2 model against our paired ResNet50-M3 (fine-tune) model on the exact same 2,700 test images."
    )
    stat_headers = ["Model", "Test Acc (%)", "95% Bootstrap CI", "Model+ / Base-", "Model- / Base+", "McNemar p (raw)", "Holm p", "Sig (α=0.05)"]
    stat_rows = []
    for _, sr in stat_df.iterrows():
        p_r = f"{sr['p_raw']:.4e}" if pd.notna(sr["p_raw"]) else "Reference"
        p_h = f"{sr['p_holm']:.4e}" if pd.notna(sr["p_holm"]) else "Reference"
        stat_rows.append([
            sr["model"],
            f"{sr['acc_pct']:.2f}%",
            sr["ci95"],
            sr["m_only"],
            sr["b_only"],
            p_r,
            p_h,
            sr["sig_005"],
        ])
    _add_styled_table(doc, stat_headers, stat_rows)
    cn_row = stat_df.loc[stat_df["model"] == "ConvNeXt-Tiny (Fine-Tune)"].iloc[0]
    bs_row = stat_df.loc[stat_df["model"] == "ResNet50-M3 (Fine-Tune)"].iloc[0]
    vt_row = stat_df.loc[stat_df["model"] == "ViT-B/16 (Fine-Tune)"].iloc[0]
    doc.add_paragraph(
        f"Key Statistical Finding: Fine-tuned ConvNeXt-Tiny ({cn_row['acc_pct']:.2f}%, 95% CI {cn_row['ci95']}) "
        f"corrected {cn_row['m_only']} errors made by fine-tuned ResNet50-M3 ({bs_row['acc_pct']:.2f}%, 95% CI {bs_row['ci95']}) "
        f"while regressing on {cn_row['b_only']} images (paired McNemar p_raw = {cn_row['p_raw']:.4f}, Holm-corrected p_holm = {cn_row['p_holm']:.4f}). "
        f"Fine-tuned ViT-B/16 ({vt_row['acc_pct']:.2f}%, 95% CI {vt_row['ci95']}) fixed {vt_row['m_only']} vs. {vt_row['b_only']} regressed "
        f"(p_raw = {vt_row['p_raw']:.4f}, p_holm = {vt_row['p_holm']:.4f}). Thus, on a single seed (n = 2,700), the fine-tuned improvements over "
        f"our ResNet50-M3 reproduction are directional rather than Holm-significant at alpha = 0.05 (reinforcing the need for 5-seed runs), "
        f"whereas all four linear-probe models are highly significantly worse than fine-tuned ResNet50-M3 (Holm p < 1e-16)."
    )

    # 7. Error & Confusing Pair Analysis
    doc.add_heading("7. Error & Confusing Class-Pair Analysis", level=1)
    doc.add_paragraph(
        "Alam et al. (2026) identified AnnualCrop <-> PermanentCrop, Highway <-> River, and PermanentCrop <-> Pasture as the dominant "
        "persistent confusion modes in RGB LULC imagery. Table 4 and Figure 4 track exact error counts across all ten trained models."
    )
    pair_headers = ["Trained Model", "Split", "Total Errors", "AnnualCrop <-> PermCrop", "Highway <-> River", "PermCrop <-> Pasture"]
    pair_rows = [
        [r["model"], r["split"], f"{r['errors']}/{r['test_size']}", str(r["ac_pc_err"]), str(r["hw_rv_err"]), str(r["pc_pa_err"])]
        for r in trained_rows
    ]
    _add_styled_table(doc, pair_headers, pair_rows)

    doc.add_picture(str(fig_paths["pairs"]), width=Inches(6.3))
    cap4 = doc.add_paragraph("Figure 4: Bidirectional misclassification counts on the three key confusing class pairs across all ten trained models.")
    cap4.alignment = WD_ALIGN_PARAGRAPH.CENTER
    cap4.runs[0].italic = True
    cap4.runs[0].font.size = Pt(9)

    doc.add_paragraph(
        "Observations on Errors:\n"
        "- Full fine-tuning dramatically reduces Highway <-> River confusion: linear-probe models made 12–23 errors on Highway <-> River, "
        "whereas fine-tuned ConvNeXt-Tiny and ViT-B/16 reduced this to just 1 error each (out of ~500 Highway+River test images).\n"
        "- ViT-B/16 (fine-tune) achieved the lowest AnnualCrop <-> PermanentCrop confusion (4 errors total), followed by ConvNeXt-Tiny (7 errors) "
        "and ResNet50-M3 (8 errors) on the 2,700-image test split.\n"
        "- In Phase 1 (4,050 test images), integrating GCN message passing cut AnnualCrop <-> PermanentCrop errors from 19 (ResNet50) to 13 (-31.6%)."
    )

    # 8. Conclusion & Next Steps
    doc.add_heading("8. Conclusions & Remaining Work", level=1)
    doc.add_paragraph(
        "1. Every fine-tuned architecture trained in this study surpassed the base paper's best ResNet50 Model 3 reference (96.96% test accuracy, 82 errors) "
        "in both accuracy (98.30%–98.89%) and error rate (1.11%–1.70%).\n"
        "2. ConvNeXt-Tiny (fine-tuned) currently offers the best accuracy-to-time trade-off: highest accuracy (98.89%), lowest validation loss (0.0413), "
        "fewest errors (30/2,700), and shortest training time (58.3 min).\n"
        "3. Remaining scheduled experiments when resumed: complete Swin-T (fine-tune) from Epoch 10, run DOFA-Base in RGB vs. All-13 Sentinel-2 modes, "
        "generate the 12-image XAI comparison figure, and scale to 5 seeds."
    )

    DOCX_PATH.parent.mkdir(parents=True, exist_ok=True)
    doc.save(DOCX_PATH)
    return DOCX_PATH


if __name__ == "__main__":
    paper_rows, trained_rows, stat_df = load_all_observed_records()
    figs = generate_figures(paper_rows, trained_rows)
    out_docx = build_docx(paper_rows, trained_rows, stat_df, figs)
    print("Generated DOCX:", out_docx)
    print("\nStatistical summary:")
    print(stat_df.to_string(index=False))
