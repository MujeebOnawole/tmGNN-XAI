"""
model.py - RGCN Model for Transition Metal Complexes (Pure PyTorch)

Adapted for tmQM dataset (HOMO-LUMO gap prediction).

Parsimonious design with 4 edge types (real bonds only):
- SINGLE (0): Single covalent bonds
- DOUBLE (1): Double covalent bonds
- TRIPLE (2): Triple covalent bonds
- METAL_COORD (3): Metal coordination (dative) bonds
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.nn import RGCNConv, global_mean_pool
from torch_geometric.data import Data
from typing import List, Dict, Optional
import numpy as np

from config import TMC_PROPERTY_NAMES, TMC_PROPERTY_WEIGHTS


class RGCNMetal(nn.Module):
    """
    Relational Graph Convolutional Network for Transition Metal Complexes.

    Pure PyTorch implementation (no pytorch_lightning).

    Key features:
    - 4 edge types (parsimonious: SINGLE, DOUBLE, TRIPLE, METAL_COORD)
    - Aromaticity encoded as node feature, not edge type
    - Handles metal node at index 0
    - Multi-property prediction (primary: HL_Gap)
    """

    def __init__(
        self,
        node_feature_dim: int = 100,
        hidden_dim: int = 128,
        num_conv_layers: int = 3,
        num_edge_types: int = 4,
        dropout: float = 0.2,
        num_properties: int = 1,
    ):
        super().__init__()

        self.node_feature_dim = node_feature_dim
        self.hidden_dim = hidden_dim
        self.num_conv_layers = num_conv_layers
        self.num_edge_types = num_edge_types
        self.num_properties = num_properties

        # Input projection
        self.input_proj = nn.Sequential(
            nn.Linear(node_feature_dim, hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout)
        )

        # RGCN convolution layers
        self.convs = nn.ModuleList()
        self.norms = nn.ModuleList()

        for _ in range(num_conv_layers):
            self.convs.append(
                RGCNConv(hidden_dim, hidden_dim, num_relations=num_edge_types, aggr='mean')
            )
            self.norms.append(nn.LayerNorm(hidden_dim))

        self.dropout = nn.Dropout(dropout)

        # Output head
        self.output_head = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim // 2, num_properties)
        )

    def forward(self, data: Data) -> torch.Tensor:
        """
        Forward pass.

        Args:
            data: PyG Data object with x, edge_index, edge_type, batch

        Returns:
            Tensor of shape (batch_size, num_properties)
        """
        x = data.x
        edge_index = data.edge_index
        # Use edge_type (1D indices), not edge_attr (2D one-hot)
        edge_type = data.edge_type if hasattr(data, 'edge_type') and data.edge_type is not None else None
        batch = data.batch

        # Input projection
        x = self.input_proj(x)

        # Graph convolutions with residual connections
        for conv, norm in zip(self.convs, self.norms):
            x_res = x
            x = conv(x, edge_index, edge_type)
            x = norm(x)
            x = F.relu(x)
            x = self.dropout(x)
            x = x + x_res  # Residual connection

        # Global pooling
        x = global_mean_pool(x, batch)

        # Output
        out = self.output_head(x)
        return out


def create_model(
    node_feature_dim: int = 100,
    hidden_dim: int = 128,
    num_conv_layers: int = 3,
    num_edge_types: int = 4,
    dropout: float = 0.2,
    num_properties: int = 1,
) -> RGCNMetal:
    """Create model with specified parameters."""
    return RGCNMetal(
        node_feature_dim=node_feature_dim,
        hidden_dim=hidden_dim,
        num_conv_layers=num_conv_layers,
        num_edge_types=num_edge_types,
        dropout=dropout,
        num_properties=num_properties,
    )


def count_parameters(model: nn.Module) -> int:
    """Count trainable parameters."""
    return sum(p.numel() for p in model.parameters() if p.requires_grad)
