"""Verified model registry and builders for ResNet50-M3, ConvNeXt-Tiny, ViT-B/16, Swin-T, and DOFA."""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import timm
import torch
import torch.nn as nn
import torchgeo.models as tgm
from torchvision.models import ResNet50_Weights

from src.resnet50_baseline import ResNet50Baseline, count_parameters


# Sentinel-2 wavelengths in micrometers (um) matching TorchGeo EuroSAT all_band_names order:
# ('B01', 'B02', 'B03', 'B04', 'B05', 'B06', 'B07', 'B08', 'B09', 'B10', 'B11', 'B12', 'B8A')
EUROSAT_ALL13_WAVELENGTHS_UM: List[float] = [
    0.443,  # B01 (Coastal aerosol)
    0.490,  # B02 (Blue)
    0.560,  # B03 (Green)
    0.665,  # B04 (Red)
    0.705,  # B05 (Red Edge 1)
    0.740,  # B06 (Red Edge 2)
    0.783,  # B07 (Red Edge 3)
    0.842,  # B08 (NIR)
    0.945,  # B09 (Water vapour)
    1.375,  # B10 (SWIR - Cirrus)
    1.610,  # B11 (SWIR 1)
    2.190,  # B12 (SWIR 2)
    0.865,  # B8A (Narrow NIR)
]

# Standard RGB image channel order (R, G, B) -> Sentinel-2 (B04, B03, B02)
EUROSAT_RGB_WAVELENGTHS_UM: List[float] = [0.665, 0.560, 0.490]


MODEL_REGISTRY: Dict[str, Dict[str, Any]] = {
    "resnet50_m3": {
        "source": "torchvision",
        "model_name": "resnet50",
        "weight_tag": "ResNet50_Weights.IMAGENET1K_V1",
        "modality": "rgb",
    },
    "convnext_tiny": {
        "source": "timm",
        "model_name": "convnext_tiny.fb_in1k",
        "modality": "rgb",
    },
    "vit_b16": {
        "source": "timm",
        "model_name": "vit_base_patch16_224.augreg_in1k",
        "modality": "rgb",
    },
    "swin_t": {
        "source": "timm",
        "model_name": "swin_tiny_patch4_window7_224.ms_in1k",
        "modality": "rgb",
    },
    "dofa_rgb": {
        "source": "torchgeo",
        "model_name": "dofa_base_patch16_224",
        "weight_tag": "DOFABase16_Weights.DOFA_MAE",
        "modality": "rgb",
    },
    "dofa_all13": {
        "source": "torchgeo",
        "model_name": "dofa_base_patch16_224",
        "weight_tag": "DOFABase16_Weights.DOFA_MAE",
        "modality": "all13",
    },
}


class DOFAClassifierWrapper(nn.Module):
    """Wraps TorchGeo's DOFA so forward(x) matches standard image classifiers."""

    def __init__(
        self,
        backbone: tgm.DOFA,
        wavelengths_um: Sequence[float],
        linear_probe: bool = False,
    ) -> None:
        super().__init__()
        self.backbone = backbone
        self.wavelengths_um = list(wavelengths_um)
        self.linear_probe = linear_probe

    def train(self, mode: bool = True) -> "DOFAClassifierWrapper":
        super().train(mode)
        if mode and self.linear_probe:
            # Keep MAE encoder frozen in eval mode while training fc_norm & head
            self.backbone.patch_embed.eval()
            self.backbone.blocks.eval()
        return self

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.backbone(x, wavelengths=self.wavelengths_um)


class TimmClassifierWrapper(nn.Module):
    """Wraps a timm model with clean linear-probe vs full fine-tuning control."""

    def __init__(self, model: nn.Module, linear_probe: bool = False) -> None:
        super().__init__()
        self.model = model
        self.linear_probe = linear_probe

    def train(self, mode: bool = True) -> "TimmClassifierWrapper":
        super().train(mode)
        if mode and self.linear_probe:
            # Keep backbone layers in eval mode (freezes dropout/norms) except classifier head
            head = self.model.get_classifier()
            for m in self.model.modules():
                if m is not self.model:
                    m.eval()
            if isinstance(head, nn.Module):
                head.train(True)
        return self

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.model(x)


def configure_cache_env(cache_dir: Optional[str | Path] = None) -> None:
    """Point Torch/HF caches to a specified drive/directory to avoid filling C:."""
    if cache_dir is None:
        return
    base = Path(cache_dir)
    (base / "torch").mkdir(parents=True, exist_ok=True)
    (base / "hf").mkdir(parents=True, exist_ok=True)
    os.environ.setdefault("TORCH_HOME", str(base / "torch"))
    os.environ.setdefault("HF_HOME", str(base / "hf"))
    os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")


def verify_registered_models() -> Dict[str, Any]:
    """Verify that all timm and torchgeo model names and weight tags exist before use."""
    report: Dict[str, Any] = {}
    pretrained_timm = set(timm.list_models(pretrained=True))
    for key, spec in MODEL_REGISTRY.items():
        source = spec["source"]
        name = spec["model_name"]
        if source == "timm":
            exists = name in pretrained_timm
            if not exists:
                raise ValueError(f"Verified timm check FAILED: {name} not found in timm pretrained models.")
            report[key] = {"source": source, "model_name": name, "verified": True}
        elif source == "torchgeo":
            fn_exists = hasattr(tgm, name)
            w_cls_name, w_member = spec["weight_tag"].split(".")
            w_cls = getattr(tgm, w_cls_name, None)
            w_exists = w_cls is not None and hasattr(w_cls, w_member)
            if not (fn_exists and w_exists):
                raise ValueError(f"Verified torchgeo check FAILED for {name} / {spec['weight_tag']}")
            report[key] = {
                "source": source,
                "model_name": name,
                "weight_tag": spec["weight_tag"],
                "meta": getattr(w_cls, w_member).meta,
                "verified": True,
            }
        elif source == "torchvision":
            report[key] = {
                "source": source,
                "model_name": name,
                "weight_tag": spec["weight_tag"],
                "url": ResNet50_Weights.IMAGENET1K_V1.url,
                "verified": True,
            }
    return report


def _apply_linear_probe_resnet50(model: ResNet50Baseline) -> None:
    for param in model.backbone.parameters():
        param.requires_grad = False
    for param in model.classifier.parameters():
        param.requires_grad = True
    # Keep entire backbone in eval mode
    orig_train = model.train

    def _lp_train(mode: bool = True) -> ResNet50Baseline:
        orig_train(mode)
        if mode:
            model.backbone.eval()
        return model

    model.train = _lp_train  # type: ignore[method-assign]


def _apply_linear_probe_timm(model: nn.Module) -> None:
    for param in model.parameters():
        param.requires_grad = False
    head = model.get_classifier()
    if isinstance(head, nn.Module):
        for param in head.parameters():
            param.requires_grad = True
    else:
        # Fallback by parameter name
        for name, param in model.named_parameters():
            if any(tok in name for tok in ("head.fc", "head.", "fc.", "classifier.")):
                param.requires_grad = True


def build_model_for_experiment(
    model_key: str,
    train_mode: str = "fine_tune",
    num_classes: int = 10,
    cache_dir: Optional[str | Path] = None,
    log_path: Optional[Path] = None,
) -> Tuple[nn.Module, Dict[str, Any]]:
    """Instantiate a verified pretrained model in 'linear_probe' or 'fine_tune' mode.

    Returns (model, weight_and_param_info).
    """
    if model_key not in MODEL_REGISTRY:
        raise KeyError(f"Unknown model_key '{model_key}'. Valid: {list(MODEL_REGISTRY.keys())}")
    if train_mode not in ("linear_probe", "fine_tune"):
        raise ValueError(f"Invalid train_mode '{train_mode}'. Expected 'linear_probe' or 'fine_tune'.")

    configure_cache_env(cache_dir)
    verified = verify_registered_models()
    spec = MODEL_REGISTRY[model_key]
    is_lp = train_mode == "linear_probe"

    weight_info: Dict[str, Any] = {
        "model_key": model_key,
        "train_mode": train_mode,
        "source": spec["source"],
        "model_name": spec["model_name"],
        "modality": spec["modality"],
        "verification": verified[model_key],
    }

    if model_key == "resnet50_m3":
        model: nn.Module = ResNet50Baseline(
            num_classes=num_classes,
            hidden_dims=(512, 256),
            dropout=0.3,
            pretrained=True,
            freeze_bn=True,
        )
        if is_lp:
            _apply_linear_probe_resnet50(model)
        weight_info["loaded_weights"] = ResNet50_Weights.IMAGENET1K_V1.url

    elif spec["source"] == "timm":
        timm_name = spec["model_name"]
        raw_model = timm.create_model(timm_name, pretrained=True, num_classes=num_classes)
        cfg = getattr(raw_model, "pretrained_cfg", {})
        weight_info["loaded_weights"] = {
            "architecture": cfg.get("architecture", timm_name),
            "tag": cfg.get("tag"),
            "url": cfg.get("url"),
            "hf_hub_id": cfg.get("hf_hub_id"),
        }
        if is_lp:
            _apply_linear_probe_timm(raw_model)
        model = TimmClassifierWrapper(raw_model, linear_probe=is_lp)

    elif model_key in ("dofa_rgb", "dofa_all13"):
        weights_enum = tgm.DOFABase16_Weights.DOFA_MAE
        dofa = tgm.dofa_base_patch16_224(weights=weights_enum, num_classes=num_classes)
        if is_lp:
            for name, param in dofa.named_parameters():
                param.requires_grad = name.startswith("head.") or name.startswith("fc_norm.")
        wavelengths = (
            EUROSAT_RGB_WAVELENGTHS_UM if model_key == "dofa_rgb" else EUROSAT_ALL13_WAVELENGTHS_UM
        )
        weight_info["loaded_weights"] = {
            "enum": "DOFABase16_Weights.DOFA_MAE",
            "url": weights_enum.url,
            "wavelengths_um": wavelengths,
        }
        model = DOFAClassifierWrapper(dofa, wavelengths_um=wavelengths, linear_probe=is_lp)

    else:
        raise ValueError(f"Unhandled model_key: {model_key}")

    total_params, trainable_params = count_parameters(model)
    weight_info["total_parameters"] = total_params
    weight_info["trainable_parameters"] = trainable_params

    print(
        f"[Model Loaded] {model_key} ({train_mode}) | "
        f"weights={weight_info['loaded_weights']} | "
        f"total={total_params:,} | trainable={trainable_params:,}"
    )

    if log_path is not None:
        log_path = Path(log_path)
        log_path.parent.mkdir(parents=True, exist_ok=True)
        existing: Dict[str, Any] = {}
        if log_path.exists():
            with open(log_path, "r", encoding="utf-8") as f:
                existing = json.load(f)
        existing[f"{model_key}__{train_mode}"] = weight_info
        with open(log_path, "w", encoding="utf-8") as f:
            json.dump(existing, f, indent=2)

    return model, weight_info
