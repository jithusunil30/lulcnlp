"""Explainability (Grad-CAM, Attention Rollout, Captum IG) on 12 Annual/Permanent Crop errors."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from PIL import Image
from captum.attr import IntegratedGradients
from pytorch_grad_cam import GradCAM
from pytorch_grad_cam.utils.image import show_cam_on_image
from pytorch_grad_cam.utils.model_targets import ClassifierOutputTarget
import torch
import torch.nn as nn
import torch.nn.functional as F

from src.ext_dataset import EuroSATMSDataset
from src.models import build_model_for_experiment
from src.preprocessing import denormalize_tensor, get_eval_transforms


def select_12_crop_misclassified_images(
    runs_dir: Path,
    model_keys: Sequence[str],
    seed: int = 42,
    n_images: int = 12,
) -> pd.DataFrame:
    """Select 12 test images misclassified on the AnnualCrop <-> PermanentCrop pair."""
    crop_classes = {"AnnualCrop", "PermanentCrop"}
    dfs: Dict[str, pd.DataFrame] = {}
    for mk in model_keys:
        pred_csv = Path(runs_dir) / f"{mk}__fine_tune__seed{seed}" / "test_predictions.csv"
        if pred_csv.exists():
            dfs[mk] = pd.read_csv(pred_csv)

    if not dfs:
        raise RuntimeError("No fine_tune prediction CSVs found for XAI image selection.")

    base_key = "resnet50_m3" if "resnet50_m3" in dfs else next(iter(dfs.keys()))
    ref_df = dfs[base_key].copy()
    mask_crop = ref_df["true_class"].isin(crop_classes)
    crop_indices = ref_df.index[mask_crop].tolist()

    scored: List[Dict[str, Any]] = []
    for idx in crop_indices:
        row = ref_df.iloc[idx]
        pair_errors = 0
        base_pair_err = int(
            row["true_class"] != row["pred_class"] and row["pred_class"] in crop_classes
        )
        for mk, df_m in dfs.items():
            r_m = df_m.iloc[idx]
            if r_m["true_class"] != r_m["pred_class"] and r_m["pred_class"] in crop_classes:
                pair_errors += 1
        if pair_errors > 0:
            scored.append(
                {
                    "test_idx": idx,
                    "rel_path": row["rel_path"],
                    "true_class": row["true_class"],
                    "label": int(row["label"]),
                    "base_pair_err": base_pair_err,
                    "num_models_crop_error": pair_errors,
                }
            )

    scored_df = pd.DataFrame(scored)
    if scored_df.empty:
        # Fallback to any Annual/Permanent Crop errors across models
        for idx in crop_indices:
            row = ref_df.iloc[idx]
            any_err = sum(
                int(df_m.iloc[idx]["true_class"] != df_m.iloc[idx]["pred_class"])
                for df_m in dfs.values()
            )
            if any_err > 0:
                scored.append(
                    {
                        "test_idx": idx,
                        "rel_path": row["rel_path"],
                        "true_class": row["true_class"],
                        "label": int(row["label"]),
                        "base_pair_err": int(row["true_class"] != row["pred_class"]),
                        "num_models_crop_error": any_err,
                    }
                )
        scored_df = pd.DataFrame(scored)

    scored_df = scored_df.sort_values(
        ["base_pair_err", "num_models_crop_error", "rel_path"],
        ascending=[False, False, True],
    ).reset_index(drop=True)

    # Balance AnnualCrop and PermanentCrop if enough candidates exist
    ac = scored_df[scored_df["true_class"] == "AnnualCrop"].head(n_images // 2)
    pc = scored_df[scored_df["true_class"] == "PermanentCrop"].head(n_images - len(ac))
    chosen = pd.concat([ac, pc], ignore_index=True)
    if len(chosen) < n_images:
        chosen = scored_df.head(n_images)
    return chosen.reset_index(drop=True)


def _normalize_map(cam: np.ndarray) -> np.ndarray:
    cam = cam.astype(np.float32)
    cam = cam - cam.min()
    mx = cam.max()
    if mx > 1e-8:
        cam = cam / mx
    return cam


def _gradcam_attribution(
    model: nn.Module,
    target_layer: nn.Module,
    input_tensor: torch.Tensor,
    target_class: int,
) -> np.ndarray:
    cam_engine = GradCAM(model=model, target_layers=[target_layer])
    grayscale_cam = cam_engine(
        input_tensor=input_tensor,
        targets=[ClassifierOutputTarget(target_class)],
    )
    return _normalize_map(grayscale_cam[0])


def _attention_rollout_attribution(
    model: nn.Module,
    blocks: nn.ModuleList,
    input_tensor: torch.Tensor,
    use_cls_token: bool = True,
) -> np.ndarray:
    """Compute Transformer Attention Rollout across blocks by temporarily disabling fused_attn."""
    attns: List[torch.Tensor] = []
    hooks = []
    prev_fused: List[Tuple[nn.Module, bool]] = []

    for blk in blocks:
        attn_mod = getattr(blk, "attn", None)
        if attn_mod is None:
            continue
        if hasattr(attn_mod, "fused_attn"):
            prev_fused.append((attn_mod, bool(attn_mod.fused_attn)))
            attn_mod.fused_attn = False
        drop_mod = getattr(attn_mod, "attn_drop", None)
        if drop_mod is not None:
            def _hook(_mod, _inp, out):
                attns.append(out.detach().float().cpu())
            hooks.append(drop_mod.register_forward_hook(_hook))

    try:
        with torch.no_grad():
            _ = model(input_tensor)
    finally:
        for h in hooks:
            h.remove()
        for mod, val in prev_fused:
            mod.fused_attn = val

    if not attns:
        return np.zeros((224, 224), dtype=np.float32)

    num_tokens = attns[0].size(-1)
    rollout = torch.eye(num_tokens)
    for a in attns:
        # a: [1, heads, N, N]
        a_mean = a[0].mean(dim=0)
        a_res = 0.5 * a_mean + 0.5 * torch.eye(num_tokens)
        a_res = a_res / (a_res.sum(dim=-1, keepdim=True) + 1e-8)
        rollout = a_res @ rollout

    if use_cls_token:
        mask = rollout[0, 1:]  # CLS -> patch tokens
    else:
        mask = rollout[1:, 1:].mean(dim=0)  # mean query -> patch tokens (DOFA global pool)

    grid_size = int(round(np.sqrt(mask.numel())))
    heatmap = mask.reshape(grid_size, grid_size).numpy()
    heatmap_t = torch.from_numpy(heatmap).unsqueeze(0).unsqueeze(0).float()
    upsampled = F.interpolate(heatmap_t, size=(224, 224), mode="bilinear", align_corners=False)
    return _normalize_map(upsampled.squeeze().numpy())


def _captum_ig_attribution(
    model: nn.Module,
    input_tensor: torch.Tensor,
    target_class: int,
    n_steps: int = 16,
) -> np.ndarray:
    """Compute smoothed Integrated Gradients attribution map via Captum."""
    ig = IntegratedGradients(model)
    baseline = torch.zeros_like(input_tensor)
    attr = ig.attribute(
        input_tensor,
        baselines=baseline,
        target=target_class,
        n_steps=n_steps,
        internal_batch_size=4,
    )
    # Sum absolute channel attributions -> (224, 224)
    attr_map = attr.detach().abs().sum(dim=1).squeeze(0)
    # Mild spatial smoothing for visual clarity
    attr_map = F.avg_pool2d(attr_map.unsqueeze(0).unsqueeze(0), kernel_size=9, stride=1, padding=4).squeeze()
    return _normalize_map(attr_map.cpu().numpy())


def generate_xai_comparison_figure(
    cfg: Dict[str, Any],
    rgb_root: Path,
    ms_root: Optional[Path],
    ms_stats: Optional[Tuple[np.ndarray, np.ndarray]],
    splits_df: pd.DataFrame,
    runs_dir: Path,
    checkpoints_dir: Path,
    results_dir: Path,
    device: torch.device,
    seed: int = 42,
) -> Path:
    """Run Grad-CAM / Attention Rollout / Captum on 12 Annual/Permanent Crop errors."""
    classes = cfg["dataset"]["classes"]
    model_specs = [m for m in cfg["models"] if m["modality"] == "rgb" or ms_root is not None]
    model_keys = [m["key"] for m in model_specs]

    chosen_df = select_12_crop_misclassified_images(
        runs_dir=runs_dir,
        model_keys=model_keys,
        seed=seed,
        n_images=12,
    )
    chosen_df.to_csv(results_dir / "xai_12_images.csv", index=False)

    eval_tf = get_eval_transforms(
        image_size=int(cfg["dataset"]["image_size"]),
        mean=cfg["preprocessing"]["imagenet_mean"],
        std=cfg["preprocessing"]["imagenet_std"],
    )

    # Prepare MS dataset helper for chosen 12 images if all13 is evaluated
    ms_ds = (
        EuroSATMSDataset(
            ms_root=ms_root,
            df=chosen_df,
            mean=ms_stats[0],
            std=ms_stats[1],
            image_size=int(cfg["dataset"]["image_size"]),
            augment=False,
        )
        if (ms_root is not None and ms_stats is not None)
        else None
    )

    rgb_imgs_np: List[np.ndarray] = []
    rgb_tensors: List[torch.Tensor] = []
    for _, row in chosen_df.iterrows():
        with Image.open(Path(rgb_root) / str(row["rel_path"])) as im:
            im_rgb = im.convert("RGB")
            t_rgb = eval_tf(im_rgb)
            rgb_tensors.append(t_rgb)
            rgb_imgs_np.append(denormalize_tensor(t_rgb))

    # Compute attributions model-by-model (one model in VRAM at a time)
    panels: Dict[str, List[Tuple[np.ndarray, str, bool]]] = {}
    cache_dir = cfg["paths"].get("model_cache_dir")

    for spec in model_specs:
        mk = spec["key"]
        ckpt_path = Path(checkpoints_dir) / f"{mk}__fine_tune__seed{seed}" / "best_model.pt"
        if not ckpt_path.exists():
            continue

        model, _ = build_model_for_experiment(
            model_key=mk,
            train_mode="fine_tune",
            num_classes=len(classes),
            cache_dir=cache_dir,
        )
        ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
        model.load_state_dict(ckpt["model_state_dict"])
        del ckpt
        model = model.to(device).eval()

        model_results: List[Tuple[np.ndarray, str, bool]] = []
        for idx_i, row in chosen_df.iterrows():
            if spec["modality"] == "all13":
                assert ms_ds is not None
                x_t, _ = ms_ds[idx_i]
            else:
                x_t = rgb_tensors[idx_i]
            x_in = x_t.unsqueeze(0).to(device)

            with torch.no_grad():
                logits = model(x_in)
                probs = torch.softmax(logits.float(), dim=1)
                pred_idx = int(probs.argmax(dim=1).item())
                conf = float(probs[0, pred_idx].item())

            is_correct = pred_idx == int(row["label"])
            short_pred = "AC" if classes[pred_idx] == "AnnualCrop" else ("PC" if classes[pred_idx] == "PermanentCrop" else classes[pred_idx][:4])
            title_txt = f"{short_pred} ({conf*100:.0f}%)"

            if mk == "resnet50_m3":
                cam = _gradcam_attribution(model, model.backbone.layer4[-1], x_in, pred_idx)
            elif mk == "convnext_tiny":
                cam = _gradcam_attribution(model, model.model.stages[-1].blocks[-1], x_in, pred_idx)
            elif mk == "vit_b16":
                cam = _attention_rollout_attribution(model, model.model.blocks, x_in, use_cls_token=True)
            elif mk in ("dofa_rgb", "dofa_all13"):
                cam = _attention_rollout_attribution(model, model.backbone.blocks, x_in, use_cls_token=False)
            elif mk == "swin_t":
                cam = _captum_ig_attribution(model, x_in, pred_idx)
            else:
                cam = np.zeros((224, 224), dtype=np.float32)

            overlay = show_cam_on_image(rgb_imgs_np[idx_i], cam, use_rgb=True)
            model_results.append((overlay, title_txt, is_correct))

        panels[spec["display_name"]] = model_results
        del model
        torch.cuda.empty_cache()

    # Plot side-by-side grid (12 rows x (1 + num_models) cols)
    n_rows = len(chosen_df)
    col_names = ["Original (True)"] + list(panels.keys())
    n_cols = len(col_names)

    fig, axes = plt.subplots(n_rows, n_cols, figsize=(2.4 * n_cols, 2.35 * n_rows))
    if n_rows == 1:
        axes = np.expand_dims(axes, axis=0)

    for r in range(n_rows):
        true_short = "AnnualCrop" if chosen_df.iloc[r]["true_class"] == "AnnualCrop" else "PermCrop"
        axes[r, 0].imshow(rgb_imgs_np[r])
        axes[r, 0].set_title(f"{true_short}", fontsize=8.5, fontweight="bold")
        axes[r, 0].axis("off")

        for c_idx, m_name in enumerate(panels.keys(), start=1):
            overlay, txt, ok = panels[m_name][r]
            axes[r, c_idx].imshow(overlay)
            axes[r, c_idx].set_title(
                txt,
                fontsize=8.5,
                color=("green" if ok else "crimson"),
                fontweight="bold",
            )
            axes[r, c_idx].axis("off")

    for c_idx, cname in enumerate(col_names):
        axes[0, c_idx].text(
            0.5,
            1.22,
            cname,
            transform=axes[0, c_idx].transAxes,
            ha="center",
            va="bottom",
            fontsize=9.5,
            fontweight="bold",
        )

    out_fig = results_dir / "figures" / "xai_annual_permanent_crop_12.png"
    out_fig.parent.mkdir(parents=True, exist_ok=True)
    fig.suptitle(
        "Explainability on 12 Misclassified AnnualCrop / PermanentCrop Test Images\n"
        "(Grad-CAM for CNNs, Attention Rollout for ViT/DOFA, Captum IG for Swin-T)",
        fontsize=12.5,
        fontweight="bold",
        y=1.01,
    )
    plt.tight_layout()
    fig.savefig(out_fig, dpi=300, bbox_inches="tight")
    plt.close(fig)
    return out_fig
