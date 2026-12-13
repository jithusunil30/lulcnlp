"""Hybrid ResNet50-GAT architecture for LULC classification."""

from __future__ import annotations

import torch
import torch.nn as nn
from torch_geometric.nn import GATConv, global_max_pool, global_mean_pool

from src.gcn_model import ResNet50Layer3Extractor
from src.graph_construction import SpatialGridGraphBuilder


class ResNet50GAT(nn.Module):
    """ResNet50 (up to layer3) + Spatial Graph Construction + 2-layer GAT + Global Pooling."""

    def __init__(
        self,
        num_classes: int = 10,
        in_channels: int = 1024,
        hidden_dim: int = 256,
        heads: int = 4,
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
        if hidden_dim % heads != 0:
            raise ValueError(f"hidden_dim ({hidden_dim}) must be divisible by heads ({heads}).")

        self.feature_extractor = ResNet50Layer3Extractor(pretrained=pretrained, freeze_bn=freeze_bn)
        self.graph_builder = SpatialGridGraphBuilder(
            height=14,
            width=14,
            eight_neighborhood=eight_neighborhood,
            self_loops=self_loops,
        )

        self.gat_layers = nn.ModuleList()
        self.norms = nn.ModuleList()

        curr_dim = in_channels
        for layer_idx in range(num_gnn_layers):
            is_last = layer_idx == num_gnn_layers - 1
            if not is_last:
                out_per_head = hidden_dim // heads
                self.gat_layers.append(
                    GATConv(
                        in_channels=curr_dim,
                        out_channels=out_per_head,
                        heads=heads,
                        concat=True,
                        dropout=dropout,
                        add_self_loops=False,
                    )
                )
                curr_dim = out_per_head * heads
            else:
                self.gat_layers.append(
                    GATConv(
                        in_channels=curr_dim,
                        out_channels=hidden_dim,
                        heads=heads,
                        concat=False,
                        dropout=dropout,
                        add_self_loops=False,
                    )
                )
                curr_dim = hidden_dim
            self.norms.append(nn.LayerNorm(curr_dim))

        self.act = nn.ELU(inplace=True)
        self.dropout = nn.Dropout(p=dropout)
        self.classifier = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.ReLU(inplace=True),
            nn.Dropout(p=dropout),
            nn.Linear(hidden_dim // 2, num_classes),
        )

    def train(self, mode: bool = True) -> "ResNet50GAT":
        super().train(mode)
        if mode and self.freeze_bn:
            self.feature_extractor.train(True)
        return self

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        feat_map = self.feature_extractor(x)

        with torch.amp.autocast(device_type=feat_map.device.type, enabled=False):
            feat_map_fp32 = feat_map.float()
            node_x, edge_index, batch_vec = self.graph_builder(feat_map_fp32)

            h = node_x
            for conv, norm in zip(self.gat_layers, self.norms):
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
