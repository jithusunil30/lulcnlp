"""Statistical comparison, persistent-confusion analysis, RGB vs all13 ablation, and LaTeX tables."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List, Sequence, Set, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.metrics import confusion_matrix
from statsmodels.stats.contingency_tables import mcnemar
from statsmodels.stats.multitest import multipletests


plt.rcParams.update(
    {
        "figure.dpi": 150,
        "savefig.dpi": 300,
        "font.size": 10,
        "axes.titlesize": 12,
        "axes.labelsize": 11,
    }
)


def bootstrap_accuracy_ci(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    n_resamples: int = 1000,
    seed: int = 42,
) -> Tuple[float, float, float]:
    """Compute point accuracy and 95% bootstrap percentile CI over 1000 resamples."""
    rng = np.random.default_rng(seed)
    correct = (y_true == y_pred).astype(np.float64)
    n = len(correct)
    boot_accs = np.empty(n_resamples, dtype=np.float64)
    for b in range(n_resamples):
        idx = rng.integers(0, n, size=n)
        boot_accs[b] = correct[idx].mean()
    mean_acc = float(correct.mean())
    low, high = np.percentile(boot_accs, [2.5, 97.5])
    return mean_acc, float(low), float(high)


def paired_mcnemar_test(
    y_true: np.ndarray,
    pred_a: np.ndarray,
    pred_b: np.ndarray,
) -> Dict[str, Any]:
    """Run exact/continuity-corrected paired McNemar test on the same test images."""
    a_ok = y_true == pred_a
    b_ok = y_true == pred_b
    n11 = int(np.sum(a_ok & b_ok))
    n10 = int(np.sum(a_ok & ~b_ok))   # A right, B wrong
    n01 = int(np.sum(~a_ok & b_ok))   # A wrong, B right
    n00 = int(np.sum(~a_ok & ~b_ok))
    table = [[n11, n10], [n01, n00]]

    discordant = n10 + n01
    use_exact = discordant < 25
    res = mcnemar(table, exact=use_exact, correction=not use_exact)
    return {
        "n_both_correct": n11,
        "n_model_only_correct": n10,
        "n_baseline_only_correct": n01,
        "n_both_wrong": n00,
        "statistic": float(res.statistic),
        "p_value": float(res.pvalue),
        "exact_test": use_exact,
    }


def top_k_off_diagonal_pairs(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    classes: Sequence[str],
    k: int = 10,
) -> List[Tuple[str, str, int]]:
    """Return top-k off-diagonal (true_class, pred_class, count) pairs sorted descending."""
    cm = confusion_matrix(y_true, y_pred, labels=list(range(len(classes))))
    pairs: List[Tuple[str, str, int]] = []
    for i, c_true in enumerate(classes):
        for j, c_pred in enumerate(classes):
            if i != j and cm[i, j] > 0:
                pairs.append((c_true, c_pred, int(cm[i, j])))
    pairs.sort(key=lambda x: (-x[2], x[0], x[1]))
    return pairs[:k]


def _write_booktabs_latex(df: pd.DataFrame, out_path: Path, caption: str, label: str) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    latex = df.to_latex(
        index=False,
        escape=True,
        caption=caption,
        label=label,
    )
    out_path.write_text(latex, encoding="utf-8")


def run_extension_analysis(
    runs_dir: Path,
    results_dir: Path,
    classes: Sequence[str],
    baseline_key: str = "resnet50_m3__fine_tune",
) -> Dict[str, Any]:
    """Aggregate all completed extension runs and generate tables, stats, XAI inputs, and plots."""
    runs_dir = Path(runs_dir)
    results_dir = Path(results_dir)
    fig_dir = results_dir / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)

    run_records: List[Dict[str, Any]] = []
    preds_by_model_seed: Dict[Tuple[str, int], pd.DataFrame] = {}

    for run_path in sorted(runs_dir.iterdir()):
        metrics_file = run_path / "metrics.json"
        preds_file = run_path / "test_predictions.csv"
        if not (run_path.is_dir() and metrics_file.exists() and preds_file.exists()):
            continue
        with open(metrics_file, "r", encoding="utf-8") as f:
            m = json.load(f)
        run_id = f"{m['model_key']}__{m['train_mode']}"
        m["run_id"] = run_id
        run_records.append(m)
        preds_by_model_seed[(run_id, int(m["seed"]))] = pd.read_csv(preds_file)

    if not run_records:
        raise RuntimeError(f"No completed run artifacts found under {runs_dir}")

    runs_df = pd.DataFrame(run_records)
    runs_df.to_csv(results_dir / "all_seed_runs.csv", index=False)

    # 1. Main Summary Table (mean +/- std over seeds)
    summary_rows: List[Dict[str, Any]] = []
    for run_id, grp in runs_df.groupby("run_id", sort=False):
        n_seeds = len(grp)
        acc_mean, acc_std = grp["test_accuracy"].mean() * 100, grp["test_accuracy"].std(ddof=1) * 100 if n_seeds > 1 else 0.0
        f1_mean, f1_std = grp["macro_f1"].mean() * 100, grp["macro_f1"].std(ddof=1) * 100 if n_seeds > 1 else 0.0
        err_mean, err_std = grp["misclassified_images"].mean(), grp["misclassified_images"].std(ddof=1) if n_seeds > 1 else 0.0
        time_mean, time_std = grp["training_time_sec"].mean(), grp["training_time_sec"].std(ddof=1) if n_seeds > 1 else 0.0

        summary_rows.append(
            {
                "run_id": run_id,
                "model": grp["display_name"].iloc[0],
                "train_mode": grp["train_mode"].iloc[0],
                "modality": grp["modality"].iloc[0],
                "n_seeds": n_seeds,
                "acc_mean_pct": acc_mean,
                "acc_std_pct": acc_std,
                "macro_f1_mean_pct": f1_mean,
                "macro_f1_std_pct": f1_std,
                "errors_mean": err_mean,
                "errors_std": err_std,
                "total_params": int(grp["total_parameters"].iloc[0]),
                "trainable_params": int(grp["trainable_parameters"].iloc[0]),
                "train_time_mean_sec": time_mean,
                "train_time_std_sec": time_std,
                "Accuracy (%)": f"{acc_mean:.2f} +/- {acc_std:.2f}" if n_seeds > 1 else f"{acc_mean:.2f}",
                "Macro F1 (%)": f"{f1_mean:.2f} +/- {f1_std:.2f}" if n_seeds > 1 else f"{f1_mean:.2f}",
                "Errors (/2700)": f"{err_mean:.1f} +/- {err_std:.1f}" if n_seeds > 1 else f"{int(round(err_mean))}",
                "Trainable Params": f"{int(grp['trainable_parameters'].iloc[0]):,}",
                "Train Time (s)": f"{time_mean:.1f} +/- {time_std:.1f}" if n_seeds > 1 else f"{time_mean:.1f}",
            }
        )

    summary_df = pd.DataFrame(summary_rows)
    summary_df.to_csv(results_dir / "summary.csv", index=False)

    display_cols = ["model", "train_mode", "modality", "n_seeds", "Accuracy (%)", "Macro F1 (%)", "Errors (/2700)", "Trainable Params", "Train Time (s)"]
    _write_booktabs_latex(
        summary_df[display_cols],
        results_dir / "table_main.tex",
        caption="Comparison of baseline and proposed architectures on EuroSAT (70/20/10 split, 2,700 test images).",
        label="tab:main_comparison",
    )

    # 2. Statistical Tests (McNemar vs ResNet50 M3 + Bootstrap 95% CI + Holm correction)
    # Use seed 42 (or common seeds averaged/pooled across paired images)
    stat_rows: List[Dict[str, Any]] = []
    common_seeds = sorted(
        {s for (rid, s) in preds_by_model_seed if rid == baseline_key}
    )
    for run_id, grp in runs_df.groupby("run_id", sort=False):
        # Gather paired predictions over available shared seeds
        y_true_all, y_pred_all, base_pred_all = [], [], []
        for s in sorted(grp["seed"].unique()):
            s_int = int(s)
            if (run_id, s_int) in preds_by_model_seed:
                df_m = preds_by_model_seed[(run_id, s_int)]
                y_true_all.append(df_m["label"].to_numpy())
                y_pred_all.append(df_m["pred_label"].to_numpy())
                if (baseline_key, s_int) in preds_by_model_seed:
                    df_b = preds_by_model_seed[(baseline_key, s_int)]
                    base_pred_all.append(df_b["pred_label"].to_numpy())

        yt = np.concatenate(y_true_all)
        yp = np.concatenate(y_pred_all)
        acc_pt, ci_lo, ci_hi = bootstrap_accuracy_ci(yt, yp, n_resamples=1000, seed=42)

        row: Dict[str, Any] = {
            "run_id": run_id,
            "model": grp["display_name"].iloc[0],
            "train_mode": grp["train_mode"].iloc[0],
            "n_eval_samples": len(yt),
            "acc_pct": acc_pt * 100.0,
            "ci95_low_pct": ci_lo * 100.0,
            "ci95_high_pct": ci_hi * 100.0,
            "95% Bootstrap CI": f"[{ci_lo*100:.2f}%, {ci_hi*100:.2f}%]",
        }
        if base_pred_all and len(np.concatenate(base_pred_all)) == len(yt) and run_id != baseline_key:
            bp = np.concatenate(base_pred_all)
            mc = paired_mcnemar_test(yt, yp, bp)
            row.update(mc)
        else:
            row.update(
                {
                    "n_both_correct": np.nan,
                    "n_model_only_correct": np.nan,
                    "n_baseline_only_correct": np.nan,
                    "n_both_wrong": np.nan,
                    "statistic": np.nan,
                    "p_value": np.nan,
                    "exact_test": False,
                }
            )
        stat_rows.append(row)

    stats_df = pd.DataFrame(stat_rows)
    valid_p_mask = stats_df["p_value"].notna()
    stats_df["p_value_holm"] = np.nan
    stats_df["significant_holm_0_05"] = False
    if valid_p_mask.any():
        reject, p_holm, _, _ = multipletests(
            stats_df.loc[valid_p_mask, "p_value"].to_numpy(),
            alpha=0.05,
            method="holm",
        )
        stats_df.loc[valid_p_mask, "p_value_holm"] = p_holm
        stats_df.loc[valid_p_mask, "significant_holm_0_05"] = reject

    stats_df.to_csv(results_dir / "statistical_tests.csv", index=False)
    stats_tex = stats_df[
        ["model", "train_mode", "acc_pct", "95% Bootstrap CI", "n_model_only_correct", "n_baseline_only_correct", "p_value", "p_value_holm", "significant_holm_0_05"]
    ].copy()
    stats_tex.columns = ["Model", "Mode", "Acc (%)", "95% CI", "Model+ / Base-", "Model- / Base+", "McNemar p", "Holm p", "Sig (0.05)"]
    _write_booktabs_latex(
        stats_tex,
        results_dir / "table_stats.tex",
        caption="Paired McNemar tests vs. ResNet50-M3 (fine-tune) with Holm-Bonferroni correction and 1,000-resample bootstrap 95% CIs.",
        label="tab:statistical_tests",
    )

    # 3. Per-class accuracy heatmap (fine-tuned models x 10 classes)
    ft_records = [r for r in run_records if r["train_mode"] == "fine_tune"]
    if not ft_records:
        ft_records = run_records
    heatmap_data: Dict[str, List[float]] = {}
    for run_id, grp in pd.DataFrame(ft_records).groupby("run_id", sort=False):
        label = f"{grp['display_name'].iloc[0]} ({grp['train_mode'].iloc[0]})"
        per_cls_accs = {c: [] for c in classes}
        for _, r in grp.iterrows():
            for row_c in r["per_class_metrics"]:
                per_cls_accs[row_c["class"]].append(row_c["accuracy"] * 100.0)
        heatmap_data[label] = [float(np.mean(per_cls_accs[c])) for c in classes]

    hm_df = pd.DataFrame(heatmap_data, index=list(classes)).T
    hm_df.to_csv(results_dir / "per_class_accuracy_matrix.csv")

    fig, ax = plt.subplots(figsize=(13, max(4.5, 0.7 * len(hm_df) + 1.5)))
    sns.heatmap(hm_df, annot=True, fmt=".2f", cmap="YlGnBu", vmin=85.0, vmax=100.0, linewidths=0.4, ax=ax)
    ax.set_title("Per-Class Test Accuracy (%) Across Fine-Tuned Models", fontweight="bold")
    ax.set_xlabel("EuroSAT Class")
    ax.set_ylabel("Model")
    plt.xticks(rotation=30, ha="right")
    plt.yticks(rotation=0)
    plt.tight_layout()
    fig.savefig(fig_dir / "per_class_accuracy_heatmap.png", bbox_inches="tight")
    plt.close(fig)

    # 4. Persistent-confusion analysis (Top-10 off-diagonal pairs, Jaccard overlap, universal pairs)
    # Pool predictions across all available seeds per fine-tuned model so 1-seed and 5-seed runs work uniformly
    top10_sets: Dict[str, Set[Tuple[str, str]]] = {}
    top10_details: List[Dict[str, Any]] = []

    for run_id in pd.DataFrame(ft_records)["run_id"].unique():
        dfs = [
            preds_by_model_seed[(run_id, s)]
            for (rid, s) in sorted(preds_by_model_seed.keys())
            if rid == run_id
        ]
        if not dfs:
            continue
        df_p = pd.concat(dfs, ignore_index=True)
        pairs = top_k_off_diagonal_pairs(df_p["label"].to_numpy(), df_p["pred_label"].to_numpy(), classes, k=10)
        top10_sets[run_id] = {(a, b) for a, b, _ in pairs}
        for rank, (a, b, cnt) in enumerate(pairs, 1):
            top10_details.append({"run_id": run_id, "rank": rank, "true_class": a, "pred_class": b, "count": cnt, "avg_per_seed": cnt / len(dfs)})

    pd.DataFrame(top10_details).to_csv(results_dir / "top10_confusions_per_model.csv", index=False)

    model_ids = list(top10_sets.keys())
    jaccard_mat = np.zeros((len(model_ids), len(model_ids)), dtype=np.float64)
    for i, mi in enumerate(model_ids):
        for j, mj in enumerate(model_ids):
            inter = len(top10_sets[mi] & top10_sets[mj])
            union = len(top10_sets[mi] | top10_sets[mj])
            jaccard_mat[i, j] = inter / union if union > 0 else 1.0

    jac_df = pd.DataFrame(jaccard_mat, index=model_ids, columns=model_ids)
    jac_df.to_csv(results_dir / "top10_confusion_jaccard.csv")

    if len(model_ids) >= 2:
        fig, ax = plt.subplots(figsize=(8.5, 6.5))
        sns.heatmap(jac_df, annot=True, fmt=".2f", cmap="Oranges", vmin=0.0, vmax=1.0, linewidths=0.4, ax=ax)
        ax.set_title("Jaccard Overlap of Top-10 Off-Diagonal Confusion Pairs", fontweight="bold")
        plt.xticks(rotation=30, ha="right")
        plt.yticks(rotation=0)
        plt.tight_layout()
        fig.savefig(fig_dir / "confusion_jaccard_heatmap.png", bbox_inches="tight")
        plt.close(fig)

    universal_pairs = set.intersection(*top10_sets.values()) if top10_sets else set()

    # 5. RGB vs All-13 Ablation (DOFA RGB vs DOFA All-13, averaged across shared seeds)
    ablation_pairs = [
        ("AnnualCrop", "PermanentCrop"),
        ("Highway", "River"),
        ("Pasture", "HerbaceousVegetation"),
    ]
    ablation_rows: List[Dict[str, Any]] = []
    idx_map = {c: i for i, c in enumerate(classes)}
    for mode in ("linear_probe", "fine_tune"):
        rgb_id = f"dofa_rgb__{mode}"
        ms_id = f"dofa_all13__{mode}"
        rgb_seeds = {s for (rid, s) in preds_by_model_seed if rid == rgb_id}
        ms_seeds = {s for (rid, s) in preds_by_model_seed if rid == ms_id}
        shared_abl_seeds = sorted(rgb_seeds & ms_seeds)
        if not shared_abl_seeds:
            continue
        for c1, c2 in ablation_pairs:
            i, j = idx_map[c1], idx_map[c2]
            errs_rgb, errs_ms = [], []
            for s in shared_abl_seeds:
                df_rgb = preds_by_model_seed[(rgb_id, s)]
                df_ms = preds_by_model_seed[(ms_id, s)]
                cm_rgb = confusion_matrix(df_rgb["label"], df_rgb["pred_label"], labels=list(range(len(classes))))
                cm_ms = confusion_matrix(df_ms["label"], df_ms["pred_label"], labels=list(range(len(classes))))
                errs_rgb.append(int(cm_rgb[i, j] + cm_rgb[j, i]))
                errs_ms.append(int(cm_ms[i, j] + cm_ms[j, i]))
            mean_rgb = float(np.mean(errs_rgb))
            mean_ms = float(np.mean(errs_ms))
            ablation_rows.append(
                {
                    "train_mode": mode,
                    "n_seeds": len(shared_abl_seeds),
                    "pair": f"{c1} <-> {c2}",
                    "rgb_errors_mean": mean_rgb,
                    "all13_errors_mean": mean_ms,
                    "delta_errors": mean_ms - mean_rgb,
                }
            )
    ablation_df = pd.DataFrame(ablation_rows)
    ablation_df.to_csv(results_dir / "rgb_vs_all13_ablation.csv", index=False)
    if not ablation_df.empty:
        _write_booktabs_latex(
            ablation_df,
            results_dir / "table_ablation.tex",
            caption="RGB vs. 13-band Sentinel-2 ablation on DOFA-Base across key confusable LULC pairs.",
            label="tab:rgb_all13_ablation",
        )

    return {
        "summary_df": summary_df,
        "stats_df": stats_df,
        "universal_top10_pairs": sorted(list(universal_pairs)),
        "ablation_df": ablation_df,
    }
