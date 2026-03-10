"""
train.py - Single model training for tmQM RGCN_Metal (Pure PyTorch)

Note: Usually skip this and use stat_val.py for cross-validation instead.
"""

import os
import json
import argparse
import torch
import numpy as np
from torch_geometric.loader import DataLoader
from datetime import datetime
import logging

from config import get_config
from model import RGCNMetal
from data_module import load_dataset, get_data_splits

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)


def masked_mse_loss(outputs, targets):
    """Compute MSE loss with NaN masking."""
    valid_mask = ~torch.isnan(targets)
    if valid_mask.sum() == 0:
        return torch.tensor(0.0, device=outputs.device, requires_grad=True)
    diff = outputs[valid_mask] - targets[valid_mask]
    return (diff ** 2).mean()


def train_model(config, max_epochs=200):
    """Train a single model."""

    # Paths
    graphs_path = os.path.join(config.output_dir, f"{config.task_name}_graphs.pt")
    meta_path = os.path.join(config.output_dir, f"{config.task_name}_meta.csv")

    if not os.path.exists(graphs_path):
        raise FileNotFoundError(f"Graphs not found: {graphs_path}")

    # Load data
    graphs, meta_df = load_dataset(graphs_path, meta_path, config.property_names)
    train_graphs, val_graphs, test_graphs = get_data_splits(graphs, meta_df)

    # Auto-detect node feature dimension from actual data
    node_feature_dim = graphs[0].x.shape[1]
    logger.info(f"Auto-detected node feature dimension: {node_feature_dim}")

    logger.info(f"Train: {len(train_graphs)}, Val: {len(val_graphs)}, Test: {len(test_graphs)}")

    # Load hyperparameters
    hp_path = os.path.join(config.output_dir, 'best_hyperparameters.json')
    if os.path.exists(hp_path):
        with open(hp_path, 'r') as f:
            hp = json.load(f)
        logger.info(f"Loaded hyperparameters from {hp_path}")
    else:
        hp = {'hidden_dim': 128, 'num_conv_layers': 3, 'dropout': 0.2,
              'learning_rate': 1e-3, 'weight_decay': 1e-5, 'batch_size': 32}

    # Data loaders
    train_loader = DataLoader(train_graphs, batch_size=hp.get('batch_size', 32), shuffle=True)
    val_loader = DataLoader(val_graphs, batch_size=hp.get('batch_size', 32), shuffle=False)

    # Model (use auto-detected node_feature_dim, not config)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model = RGCNMetal(
        node_feature_dim=node_feature_dim,
        hidden_dim=hp.get('hidden_dim', 128),
        num_conv_layers=hp.get('num_conv_layers', 3),
        num_edge_types=config.num_edge_types,
        dropout=hp.get('dropout', 0.2),
        num_properties=len(config.property_names),
    ).to(device)

    optimizer = torch.optim.AdamW(model.parameters(), lr=hp.get('learning_rate', 1e-3),
                                   weight_decay=hp.get('weight_decay', 1e-5))
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode='min', factor=0.5, patience=10)

    best_val_mae = float('inf')
    best_state = None
    patience = 20
    no_improve = 0

    for epoch in range(max_epochs):
        # Train
        model.train()
        train_loss = 0
        for batch in train_loader:
            batch = batch.to(device)
            optimizer.zero_grad()
            preds = model(batch)
            targets = batch.y
            if preds.dim() == 1:
                preds = preds.unsqueeze(1)
            if targets.dim() == 1:
                targets = targets.unsqueeze(1)
            loss = masked_mse_loss(preds, targets)
            if loss.requires_grad:
                loss.backward()
                optimizer.step()
            train_loss += loss.item()
        train_loss /= len(train_loader)

        # Validate
        model.eval()
        val_preds, val_targets = [], []
        with torch.no_grad():
            for batch in val_loader:
                batch = batch.to(device)
                preds = model(batch)
                if preds.dim() == 1:
                    preds = preds.unsqueeze(1)
                val_preds.append(preds.cpu().numpy())
                val_targets.append(batch.y.cpu().numpy())

        val_preds = np.concatenate(val_preds)
        val_targets = np.concatenate(val_targets)
        mask = ~np.isnan(val_targets[:, 0])
        val_mae = np.mean(np.abs(val_preds[mask, 0] - val_targets[mask, 0]))

        scheduler.step(val_mae)

        if (epoch + 1) % 10 == 0:
            logger.info(f"Epoch {epoch+1:3d} | Train Loss: {train_loss:.4f} | Val MAE: {val_mae:.4f} eV")

        if val_mae < best_val_mae:
            best_val_mae = val_mae
            best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}
            no_improve = 0
        else:
            no_improve += 1
            if no_improve >= patience:
                logger.info(f"Early stopping at epoch {epoch+1}")
                break

    # Save model (include node_feature_dim for loading)
    ckpt_path = os.path.join(config.output_dir, 'model_checkpoint.pt')
    torch.save({'model_state_dict': best_state, 'val_mae': best_val_mae, 'hyperparameters': hp, 'node_feature_dim': node_feature_dim}, ckpt_path)
    logger.info(f"Model saved to {ckpt_path}")
    logger.info(f"Best Val MAE: {best_val_mae:.4f} eV")

    return best_val_mae


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--max_epochs', type=int, default=200)
    parser.add_argument('--output_dir', type=str, default=None)
    args = parser.parse_args()

    config = get_config()
    if args.output_dir:
        config.output_dir = args.output_dir

    logger.info(f"Start: {datetime.now()}")
    train_model(config, args.max_epochs)
    logger.info(f"End: {datetime.now()}")


if __name__ == '__main__':
    main()
