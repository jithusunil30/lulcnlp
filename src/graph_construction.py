"""Spatial graph construction from intermediate ResNet50 feature maps."""

from __future__ import annotations

from typing import Tuple

import torch
import torch.nn as nn
from torch_geometric.data import Batch, Data


def build_grid_edge_index(
    height: int,
    width: int,
    eight_neighborhood: bool = True,
    self_loops: bool = True,
) -> torch.Tensor:
    """Build directed edge_index [2, E] for a 2D spatial grid of size height x width.

    Nodes are indexed in row-major order: node_id = r * width + c.
    """
    if eight_neighborhood:
        offsets = [
            (-1, -1), (-1, 0), (-1, 1),
            (0, -1),           (0, 1),
            (1, -1),  (1, 0),  (1, 1),
        ]
    else:
        offsets = [(-1, 0), (0, -1), (0, 1), (1, 0)]

    if self_loops:
        offsets.append((0, 0))

    src_nodes = []
    dst_nodes = []
    for r in range(height):
        for c in range(width):
            u = r * width + c
            for dr, dc in offsets:
                nr, nc = r + dr, c + dc
                if 0 <= nr < height and 0 <= nc < width:
                    v = nr * width + nc
                    src_nodes.append(u)
                    dst_nodes.append(v)

    return torch.tensor([src_nodes, dst_nodes], dtype=torch.long)


class SpatialGridGraphBuilder(nn.Module):
    """Converts a batch of CNN feature maps (B, C, H, W) into disjoint PyG batched graphs.

    Each image in the batch becomes an independent graph of H*W nodes with C-dim features.
    No edges ever cross between different images.
    """

    def __init__(
        self,
        height: int = 14,
        width: int = 14,
        eight_neighborhood: bool = True,
        self_loops: bool = True,
    ) -> None:
        super().__init__()
        self.height = height
        self.width = width
        self.num_nodes_per_graph = height * width
        self.eight_neighborhood = eight_neighborhood
        self.self_loops = self_loops

        edge_index = build_grid_edge_index(
            height=height,
            width=width,
            eight_neighborhood=eight_neighborhood,
            self_loops=self_loops,
        )
        self.register_buffer("base_edge_index", edge_index)

    def forward(self, feature_map: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Convert feature_map (B, C, H, W) -> (node_features, edge_index, batch_index).

        Preserves gradients from node_features back into feature_map.
        """
        batch_size, channels, h, w = feature_map.shape
        if h != self.height or w != self.width:
            edge_index_single = build_grid_edge_index(
                height=h,
                width=w,
                eight_neighborhood=self.eight_neighborhood,
                self_loops=self.self_loops,
            ).to(feature_map.device)
        else:
            edge_index_single = self.base_edge_index

        num_nodes = h * w
        num_edges = edge_index_single.size(1)

        # Preserve gradient flow: (B, C, H, W) -> (B, H, W, C) -> (B * H * W, C)
        node_features = feature_map.permute(0, 2, 3, 1).contiguous().view(batch_size * num_nodes, channels)

        # Offset edges per image so each image has an isolated graph
        offsets = (torch.arange(batch_size, device=feature_map.device, dtype=torch.long) * num_nodes).view(
            1, batch_size, 1
        )
        batched_edge_index = (edge_index_single.unsqueeze(1) + offsets).reshape(2, batch_size * num_edges)

        batch_vec = torch.arange(batch_size, device=feature_map.device, dtype=torch.long).repeat_interleave(
            num_nodes
        )
        return node_features, batched_edge_index, batch_vec

    def to_pyg_batch(self, feature_map: torch.Tensor) -> Batch:
        """Create an explicit torch_geometric.data.Batch object (useful for inspection/testing)."""
        batch_size, channels, h, w = feature_map.shape
        edge_index_single = (
            self.base_edge_index
            if (h == self.height and w == self.width)
            else build_grid_edge_index(h, w, self.eight_neighborhood, self.self_loops).to(feature_map.device)
        )
        data_list = []
        for i in range(batch_size):
            x_i = feature_map[i].permute(1, 2, 0).contiguous().view(h * w, channels)
            data_list.append(Data(x=x_i, edge_index=edge_index_single))
        return Batch.from_data_list(data_list)
