"""
stat_val.py - Statistical Validation (3x5 CV) for tmQM RGCN_Metal (Pure PyTorch)

Supports both single-task (HL_Gap) and multi-task (7 properties) modes.
MTL mode includes physics constraint: HL_Gap = LUMO - HOMO

Usage:
    python stat_val.py --mode mtl --n_repeats 3 --n_folds 5
    python stat_val.py --mode single --n_repeats 3 --n_folds 5
"""

import os
import json
import argparse
import torch
import torch.nn as nn
import numpy as np
import pandas as pd
from sklearn.model_selection import RepeatedKFold
from torch_geometric.loader import DataLoader
from datetime import datetime
import logging

from config import get_config, TMC_PROPERTY_STATS, TMC_PROPERTY_WEIGHTS, PHYSICS_CONSTRAINT
from model import RGCNMetal
from data_module import load_dataset
from loss import (
    mtl_loss,
    masked_mse_loss,
    compute_per_property_mae,
    compute_physics_constraint_satisfaction,
    normalize_targets,
    denormalize_predictions,
    get_normalization_tensors,
)

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)


def train_fold(
    model,
    train_loader,
    val_loader,
    device,
    learning_rate,
    weight_decay,
    config,
    max_epochs=100,
    patience=15,
    property_weights=None,
):
    """
    Train model for one fold with MTL support.

    Args:
        model: RGCN model
        train_loader, val_loader: Data loaders
        device: torch device
        learning_rate, weight_decay: Optimizer params
        config: Configuration object (for MTL settings)
        max_epochs, patience: Training params
        property_weights: Tensor of inverse-variance weights for each property

    Returns:
        Tuple of (val_mae_dict, best_state)
    """
    model = model.to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=learning_rate, weight_decay=weight_decay)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode='min', factor=0.5, patience=5)

    # MTL settings
    use_physics = config.use_physics_constraint and config.mtl_mode
    physics_alpha = config.physics_alpha if hasattr(config, 'physics_alpha') else 0.1

    best_val_mae = float('inf')  # Primary property MAE for early stopping
    best_state = None
    no_improve = 0

    for epoch in range(max_epochs):
        # Training
        model.train()
        train_loss = 0
        n_batches = 0
        num_properties = len(config.property_names)

        for batch in train_loader:
            batch = batch.to(device)
            optimizer.zero_grad()

            preds = model(batch)
            targets = batch.y

            # Reshape targets from [batch_size * num_props] to [batch_size, num_props]
            # PyG concatenates y tensors when batching
            if targets.dim() == 1 and num_properties > 1:
                targets = targets.view(-1, num_properties)
            elif targets.dim() == 1:
                targets = targets.unsqueeze(1)

            if preds.dim() == 1:
                preds = preds.unsqueeze(1)

            # Use MTL loss if enabled (with inverse-variance weighting)
            if config.mtl_mode:
                loss, _ = mtl_loss(
                    preds, targets,
                    property_weights=property_weights,
                    use_physics_constraint=use_physics,
                    physics_alpha=physics_alpha,
                )
            else:
                loss = masked_mse_loss(preds, targets, weights=property_weights)

            if loss.requires_grad:
                loss.backward()
                optimizer.step()

            train_loss += loss.item()
            n_batches += 1

        train_loss /= max(n_batches, 1)

        # Validation
        model.eval()
        val_preds = []
        val_targets = []

        with torch.no_grad():
            for batch in val_loader:
                batch = batch.to(device)
                preds = model(batch)
                targets = batch.y

                # Reshape targets from [batch_size * num_props] to [batch_size, num_props]
                if targets.dim() == 1 and num_properties > 1:
                    targets = targets.view(-1, num_properties)
                elif targets.dim() == 1:
                    targets = targets.unsqueeze(1)

                if preds.dim() == 1:
                    preds = preds.unsqueeze(1)

                val_preds.append(preds.cpu().numpy())
                val_targets.append(targets.cpu().numpy())

        val_preds = np.concatenate(val_preds, axis=0)
        val_targets = np.concatenate(val_targets, axis=0)

        # Calculate MAE for all properties
        mae_dict = compute_per_property_mae(val_preds, val_targets, config.property_names)

        # Primary property MAE for early stopping (HL_Gap)
        primary_mae = mae_dict.get(config.primary_property, mae_dict.get('HL_Gap', float('inf')))

        scheduler.step(primary_mae)

        if (epoch + 1) % 20 == 0:
            logger.info(f"  Epoch {epoch+1:3d} | Train Loss: {train_loss:.4f} | Val MAE: {primary_mae:.4f} eV")

        # Early stopping based on primary property
        if primary_mae < best_val_mae:
            best_val_mae = primary_mae
            best_mae_dict = mae_dict.copy()
            best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}
            no_improve = 0
        else:
            no_improve += 1
            if no_improve >= patience:
                logger.info(f"  Early stopping at epoch {epoch+1}")
                break

    return best_mae_dict, best_state


def run_statistical_validation(config, n_repeats=3, n_folds=5):
    """
    Run repeated k-fold cross-validation with MTL support.

    Returns per-property MAE statistics and physics constraint metrics.
    """

    # Paths
    graphs_path = os.path.join(config.output_dir, f"{config.task_name}_graphs.pt")
    meta_path = os.path.join(config.output_dir, f"{config.task_name}_meta.csv")

    if not os.path.exists(graphs_path):
        raise FileNotFoundError(f"Graphs not found: {graphs_path}. Run prep_data.py first.")

    # Load dataset
    graphs, meta_df = load_dataset(graphs_path, meta_path, config.property_names)
    logger.info(f"Loaded {len(graphs)} complexes")
    logger.info(f"Properties: {config.property_names}")
    logger.info(f"MTL mode: {config.mtl_mode}")
    logger.info(f"Physics constraint: {config.use_physics_constraint}")

    # Auto-detect node feature dimension from actual data
    node_feature_dim = graphs[0].x.shape[1]
    logger.info(f"Auto-detected node feature dimension: {node_feature_dim}")

    # Get train+val indices (exclude test)
    train_val_mask = meta_df['group'].isin(['training', 'validation'])
    train_val_indices = meta_df[train_val_mask].index.tolist()
    train_val_indices = [i for i in train_val_indices if i < len(graphs)]
    train_val_graphs = [graphs[i] for i in train_val_indices]

    logger.info(f"Train+Val: {len(train_val_graphs)} graphs")

    # Load hyperparameters
    hp_path = os.path.join(config.output_dir, 'best_hyperparameters.json')
    if os.path.exists(hp_path):
        with open(hp_path, 'r') as f:
            hp = json.load(f)
        logger.info(f"Loaded hyperparameters from {hp_path}")
    else:
        hp = {
            'hidden_dim': 128,
            'num_conv_layers': 3,
            'dropout': 0.2,
            'learning_rate': 1e-3,
            'weight_decay': 1e-5,
            'batch_size': 32
        }
        logger.info("Using default hyperparameters")

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    logger.info(f"Using device: {device}")

    # Create inverse-variance property weights tensor
    # This ensures each property contributes equally to the loss regardless of scale
    if config.mtl_mode:
        weights_list = [TMC_PROPERTY_WEIGHTS.get(prop, 1.0) for prop in config.property_names]
        property_weights = torch.tensor(weights_list, dtype=torch.float32, device=device)
        logger.info(f"\nInverse-variance property weights (normalized):")
        for prop, w in zip(config.property_names, weights_list):
            logger.info(f"  {prop}: {w:.4f}")
    else:
        property_weights = None

    # Results storage - now stores per-property MAEs
    results = []
    checkpoints_dir = os.path.join(config.output_dir, 'cv_results', 'checkpoints')
    os.makedirs(checkpoints_dir, exist_ok=True)

    # Repeated K-Fold CV
    rkf = RepeatedKFold(n_splits=n_folds, n_repeats=n_repeats, random_state=42)

    for fold_idx, (train_idx, val_idx) in enumerate(rkf.split(train_val_graphs)):
        repeat_num = fold_idx // n_folds
        fold_num = fold_idx % n_folds

        logger.info(f"\n--- Repeat {repeat_num+1}/{n_repeats}, Fold {fold_num+1}/{n_folds} ---")

        # Split data
        train_graphs_fold = [train_val_graphs[i] for i in train_idx]
        val_graphs_fold = [train_val_graphs[i] for i in val_idx]

        train_loader = DataLoader(train_graphs_fold, batch_size=hp.get('batch_size', 32), shuffle=True)
        val_loader = DataLoader(val_graphs_fold, batch_size=hp.get('batch_size', 32), shuffle=False)

        # Create model
        model = RGCNMetal(
            node_feature_dim=node_feature_dim,
            hidden_dim=hp.get('hidden_dim', 128),
            num_conv_layers=hp.get('num_conv_layers', 3),
            num_edge_types=config.num_edge_types,
            dropout=hp.get('dropout', 0.2),
            num_properties=len(config.property_names),
        )

        # Train - now returns mae_dict (with inverse-variance weighted loss)
        mae_dict, best_state = train_fold(
            model, train_loader, val_loader, device,
            hp.get('learning_rate', 1e-3),
            hp.get('weight_decay', 1e-5),
            config=config,
            property_weights=property_weights,
        )

        # Log result
        primary_mae = mae_dict.get(config.primary_property, mae_dict.get('HL_Gap', float('nan')))
        logger.info(f"  Result: {config.primary_property} MAE = {primary_mae:.4f}")

        if config.mtl_mode:
            for prop, mae in mae_dict.items():
                if prop != config.primary_property:
                    unit = TMC_PROPERTY_STATS.get(prop, {}).get('unit', '')
                    logger.info(f"          {prop} MAE = {mae:.4f} {unit}")

        # Save checkpoint with all MAEs
        ckpt_path = os.path.join(checkpoints_dir, f"repeat{repeat_num}_fold{fold_num}_best.pt")
        torch.save({
            'model_state_dict': best_state,
            'val_mae': primary_mae,  # Primary for compatibility
            'val_mae_dict': mae_dict,  # All properties
            'repeat': repeat_num,
            'fold': fold_num,
            'hyperparameters': hp,
            'property_names': config.property_names,
        }, ckpt_path)

        # Store result
        result = {
            'repeat': repeat_num,
            'fold': fold_num,
        }
        for prop, mae in mae_dict.items():
            result[f'{prop}_mae'] = mae
        results.append(result)

    # =========================================================================
    # Summary statistics - per property
    # =========================================================================
    results_df = pd.DataFrame(results)

    summary = {
        'n_repeats': n_repeats,
        'n_folds': n_folds,
        'total_folds': len(results),
        'node_feature_dim': node_feature_dim,
        'mtl_mode': config.mtl_mode,
        'use_physics_constraint': config.use_physics_constraint,
        'property_names': config.property_names,
    }

    # Per-property statistics
    for prop in config.property_names:
        col = f'{prop}_mae'
        if col in results_df.columns:
            maes = results_df[col].dropna().values
            if len(maes) > 0:
                unit = TMC_PROPERTY_STATS.get(prop, {}).get('unit', '')
                summary[f'{prop}_mae'] = {
                    'mean': float(np.mean(maes)),
                    'std': float(np.std(maes)),
                    'min': float(np.min(maes)),
                    'max': float(np.max(maes)),
                    'unit': unit,
                }

    # Save results
    results_dir = os.path.join(config.output_dir, 'cv_results')
    os.makedirs(results_dir, exist_ok=True)

    results_df.to_csv(os.path.join(results_dir, 'cv_fold_results.csv'), index=False)

    with open(os.path.join(results_dir, 'cv_statistics.json'), 'w') as f:
        json.dump(summary, f, indent=2)

    with open(os.path.join(config.output_dir, 'cv_summary.json'), 'w') as f:
        json.dump(summary, f, indent=2)

    # =========================================================================
    # Print summary
    # =========================================================================
    logger.info("\n" + "="*60)
    logger.info("CROSS-VALIDATION SUMMARY")
    logger.info("="*60)

    for prop in config.property_names:
        key = f'{prop}_mae'
        if key in summary:
            stats = summary[key]
            unit = stats.get('unit', '')
            logger.info(f"{prop}: MAE = {stats['mean']:.4f} ± {stats['std']:.4f} {unit}")

    if config.mtl_mode:
        logger.info("\nPhysics constraint was " + ("ENABLED" if config.use_physics_constraint else "DISABLED"))

    return summary


def main():
    parser = argparse.ArgumentParser(description='Statistical validation for tmQM RGCN_Metal')
    parser.add_argument('--mode', type=str, default='mtl', choices=['mtl', 'single'],
                        help='mtl: 7 properties with physics constraint, single: HL_Gap only')
    parser.add_argument('--n_repeats', type=int, default=3)
    parser.add_argument('--n_folds', type=int, default=5)
    parser.add_argument('--output_dir', type=str, default=None)
    parser.add_argument('--no_physics', action='store_true',
                        help='Disable physics constraint (MTL mode only)')
    args = parser.parse_args()

    config = get_config(mode=args.mode)

    if args.output_dir:
        config.output_dir = args.output_dir

    if args.no_physics:
        config.use_physics_constraint = False

    logger.info(f"=" * 60)
    logger.info(f"RGCN_Metal Statistical Validation")
    logger.info(f"=" * 60)
    logger.info(f"Mode: {args.mode.upper()}")
    logger.info(f"Properties: {config.property_names}")
    logger.info(f"Physics constraint: {config.use_physics_constraint}")
    logger.info(f"Start time: {datetime.now()}")

    summary = run_statistical_validation(config, args.n_repeats, args.n_folds)

    logger.info(f"End time: {datetime.now()}")


if __name__ == '__main__':
    main()
