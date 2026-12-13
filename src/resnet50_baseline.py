"""ResNet50 Baseline (Model 3 from Alam et al., 2026) and shared backbone utilities."""

from __future__ import annotations

from typing import Dict, Sequence, Tuple

import torch
import torch.nn as nn
from torchvision.models import ResNet50_Weights, resnet50


def freeze_batchnorm_layers(module: nn.Module) -> int:
    """Freeze weights/biases of all BatchNorm2d layers and put them in eval mode.

    Returns the number of BatchNorm2d layers frozen.
    """
    bn_count = 0
    for submodule in module.modules():
        if isinstance(submodule, nn.BatchNorm2d):
            bn_count += 1
            submodule.eval()
            for param in submodule.parameters():
                param.requires_grad = False
    return bn_count


def count_parameters(model: nn.Module) -> Tuple[int, int]:
    """Return (total_parameters, trainable_parameters) for a PyTorch module."""
    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return total, trainable


def build_resnet50_backbone(
    pretrained: bool = True,
    freeze_bn: bool = True,
) -> nn.Module:
    """Load ResNet50 with ImageNet weights, optionally freezing BatchNorm2d layers."""
    weights = ResNet50_Weights.IMAGENET1K_V1 if pretrained else None
    backbone = resnet50(weights=weights)
    # Remove the original 1000-class fc layer
    backbone.fc = nn.Identity()

    for param in backbone.parameters():
        param.requires_grad = True

    if freeze_bn:
        freeze_batchnorm_layers(backbone)
    return backbone


class ResNet50Baseline(nn.Module):
    """ResNet50 Model 3 baseline: fine-tuned ResNet50 with frozen BatchNorm2d and MLP head."""

    def __init__(
        self,
        num_classes: int = 10,
        hidden_dims: Sequence[int] = (512, 256),
        dropout: float = 0.3,
        pretrained: bool = True,
        freeze_bn: bool = True,
    ) -> None:
        super().__init__()
        self.freeze_bn = freeze_bn
        self.backbone = build_resnet50_backbone(pretrained=pretrained, freeze_bn=freeze_bn)

        layers = []
        in_dim = 2048
        for h_dim in hidden_dims:
            layers.append(nn.Linear(in_dim, h_dim))
            layers.append(nn.ReLU(inplace=True))
            layers.append(nn.Dropout(p=dropout))
            in_dim = h_dim
        layers.append(nn.Linear(in_dim, num_classes))
        self.classifier = nn.Sequential(*layers)

    def train(self, mode: bool = True) -> "ResNet50Baseline":
        """Override train() so BatchNorm2d modules remain in eval mode when freeze_bn=True."""
        super().train(mode)
        if mode and self.freeze_bn:
            for submodule in self.backbone.modules():
                if isinstance(submodule, nn.BatchNorm2d):
                    submodule.eval()
        return self

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        features = self.backbone(x)
        logits = self.classifier(features)
        return logits


def get_parameter_breakdown(model: nn.Module) -> Dict[str, int]:
    """Return total, trainable, and frozen parameter counts."""
    total, trainable = count_parameters(model)
    return {
        "total_parameters": total,
        "trainable_parameters": trainable,
        "frozen_parameters": total - trainable,
    }
