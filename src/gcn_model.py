"""Hybrid ResNet50-GCN architecture for LULC classification."""

from __future__ import annotations

import torch
import torch.nn as nn
from torch_geometric.nn import GCNConv, global_max_pool, global_mean_pool
from torchvision.models import ResNet50_Weights, resnet50

from src.graph_construction import SpatialGridGraphBuilder
from src.resnet50_baseline import freeze_batchnorm_layers


class ResNet50Layer3Extractor(nn.Module):
    """Truncated ResNet50 backbone outputting layer3 spatial feature maps (B, 1024, 14, 14)."""

    def __init__(self, pretrained: bool = True, freeze_bn: bool = True) -> None:
        super().__init__()
        self.freeze_bn = freeze_bn
        weights = ResNet50_Weights.IMAGENET1K_V1 if pretrained else None
        full_resnet = resnet50(weights=weights)

        self.conv1 = full_resnet.conv1
        self.bn1 = full_resnet.bn1
        self.relu = full_resnet.relu
        self.maxpool = full_resnet.maxpool
        self.layer1 = full_resnet.layer1
        self.layer2 = full_resnet.layer2
        self.layer3 = full_resnet.layer3

        for param in self.parameters():
            param.requires_grad = True
        if freeze_bn:
            freeze_batchnorm_layers(self)

    def train(self, mode: bool = True) -> "ResNet50Layer3Extractor":
        super().train(mode)
        if mode and self.freeze_bn:
            for submodule in self.modules():
                if isinstance(submodule, nn.BatchNorm2d):
                    submodule.eval()
        return self

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.conv1(x)
        x = self.bn1(x)
        x = self.relu(x)
        x = self.maxpool(x)
        x = self.layer1(x)
        x = self.layer2(x)
        x = self.layer3(x)
        return x


class ResNet50GCN(nn.Module):
    """ResNet50 (up to layer3) + Spatial Graph Construction + 2-layer GCN + Global Pooling."""

    def __init__(
        self,
        num_classes: int = 10,
        in_channels: int = 1024,
        hidden_dim: int = 256,
        num_gnn_layers: int = 2,
        dropout: float = 0.3,
        pooling: str = "mean",
        pretrained: bool = True,
        freeze_bn: bool = True,
        eight_neighborhood: bool = True,
        self_loops: bool = True,
    ) -> None:
        super().__init__()
        self.freeze_bn = freeze_bn
        self.pooling = pooling.lower()
        if self.pooling not in ("mean", "max"):
            raise ValueError(f"Unsupported pooling: {pooling}. Expected 'mean' or 'max'.")

        self.feature_extractor = ResNet50Layer3Extractor(pretrained=pretrained, freeze_bn=freeze_bn)
        self.graph_builder = SpatialGridGraphBuilder(
            height=14,
            width=14,
            eight_neighborhood=eight_neighborhood,
            self_loops=self_loops,
        )

        # Since graph edges already include self-loops, add_self_loops=False avoids double counting
        self.gcn_layers = nn.ModuleList()
        self.norms = nn.ModuleList()
        curr_dim = in_channels
        for _ in range(num_gnn_layers):
            self.gcn_layers.append(GCNConv(curr_dim, hidden_dim, add_self_loops=False))
            self.norms.append(nn.LayerNorm(hidden_dim))
            curr_dim = hidden_dim

        self.act = nn.ReLU(inplace=True)
        self.dropout = nn.Dropout(p=dropout)
        self.classifier = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.ReLU(inplace=True),
            nn.Dropout(p=dropout),
            nn.Linear(hidden_dim // 2, num_classes),
        )

    def train(self, mode: bool = True) -> "ResNet50GCN":
        super().train(mode)
        if mode and self.freeze_bn:
            self.feature_extractor.train(True)
        return self

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        feat_map = self.feature_extractor(x)

        # Keep GNN scatter operations in float32 for numerical stability under AMP
        with torch.amp.autocast(device_type=feat_map.device.type, enabled=False):
            feat_map_fp32 = feat_map.float()
            node_x, edge_index, batch_vec = self.graph_builder(feat_map_fp32)

            h = node_x
            for conv, norm in zip(self.gcn_layers, self.norms):
                h = conv(h, edge_index)
                h = norm(h)
                h = self.act(h)
                h = self.dropout(h)

            if self.pooling == "mean":
                graph_emb = global_mean_pool(h, batch_vec)
            else:
                graph_emb = global_max_pool(h, batch_vec)

            logits = self.classifier(graph_emb)
        return logits
