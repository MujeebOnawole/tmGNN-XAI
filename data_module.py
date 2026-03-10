"""
data_module.py - Data loading utilities for tmQM RGCN_Metal (Pure PyTorch)
"""

import os
import torch
import pandas as pd
from torch_geometric.data import Data
from torch_geometric.loader import DataLoader
from typing import Optional, List, Dict, Tuple
import logging

logger = logging.getLogger(__name__)


def load_dataset(
    graphs_path: str,
    meta_path: str,
    property_names: List[str] = None,
) -> Tuple[List[Data], pd.DataFrame]:
    """
    Load graphs and metadata.

    Args:
        graphs_path: Path to .pt file with graphs
        meta_path: Path to .csv file with metadata
        property_names: List of property names to use as labels

    Returns:
        Tuple of (graphs list, metadata DataFrame)
    """
    property_names = property_names or ['HL_Gap']

    # Load graphs
    logger.info(f"Loading graphs from {graphs_path}")
    graphs = torch.load(graphs_path)

    # Load metadata
    logger.info(f"Loading metadata from {meta_path}")
    meta_df = pd.read_csv(meta_path)

    # Assign labels to graphs
    for i, graph in enumerate(graphs):
        if i < len(meta_df):
            labels = []
            for prop in property_names:
                if prop in meta_df.columns:
                    val = meta_df.iloc[i][prop]
                    labels.append(float(val) if pd.notna(val) else float('nan'))
                else:
                    labels.append(float('nan'))
            graph.y = torch.tensor(labels, dtype=torch.float32)

    logger.info(f"Loaded {len(graphs)} graphs with {len(property_names)} properties")

    return graphs, meta_df


def get_data_splits(
    graphs: List[Data],
    meta_df: pd.DataFrame,
) -> Tuple[List[Data], List[Data], List[Data]]:
    """
    Split graphs by group column in metadata.

    Args:
        graphs: List of PyG Data objects
        meta_df: Metadata DataFrame with 'group' column

    Returns:
        Tuple of (train_graphs, val_graphs, test_graphs)
    """
    train_graphs = []
    val_graphs = []
    test_graphs = []

    for i, graph in enumerate(graphs):
        if i < len(meta_df):
            group = meta_df.iloc[i].get('group', 'training')
            if group == 'training':
                train_graphs.append(graph)
            elif group in ['valid', 'validation']:
                val_graphs.append(graph)
            elif group == 'test':
                test_graphs.append(graph)
            else:
                train_graphs.append(graph)

    logger.info(f"Split: train={len(train_graphs)}, val={len(val_graphs)}, test={len(test_graphs)}")

    return train_graphs, val_graphs, test_graphs


def create_dataloaders(
    train_graphs: List[Data],
    val_graphs: List[Data],
    test_graphs: List[Data],
    batch_size: int = 32,
    num_workers: int = 0,
) -> Tuple[DataLoader, DataLoader, DataLoader]:
    """
    Create DataLoaders for train/val/test.

    Args:
        train_graphs: Training graphs
        val_graphs: Validation graphs
        test_graphs: Test graphs
        batch_size: Batch size
        num_workers: Number of workers

    Returns:
        Tuple of (train_loader, val_loader, test_loader)
    """
    train_loader = DataLoader(
        train_graphs,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
    )
    val_loader = DataLoader(
        val_graphs,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
    )
    test_loader = DataLoader(
        test_graphs,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
    )

    return train_loader, val_loader, test_loader
