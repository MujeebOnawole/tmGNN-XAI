#!/usr/bin/env python
# predict.py
# RGCN_Metal: Predict properties for transition metal complexes using trained ensemble

"""
Predict TMC properties using trained CV ensemble.

Usage:
    python predict.py --output_dir /path/to/output --top_k 5
    python predict.py --output_dir /path/to/output --mode mtl --top_k 5
"""

from __future__ import print_function, division

import os
import sys
import json
import argparse
import warnings
from datetime import datetime
from glob import glob

import numpy as np
import pandas as pd
import torch
from torch_geometric.loader import DataLoader
from tqdm import tqdm

from config import get_config, TMC_PROPERTY_STATS, TMC_PROPERTY_NAMES_MTL
from model import RGCNMetal
from data_module import load_dataset, get_data_splits


def load_hyperparameters(hp_file: str, config):
    """Load hyperparameters from JSON file and update config."""
    if hp_file and os.path.exists(hp_file):
        print(f"Loading hyperparameters from: {hp_file}")
        with open(hp_file, 'r') as f:
            hp = json.load(f)

        if 'hidden_dim' in hp:
            config.hidden_dim = hp['hidden_dim']
        if 'num_conv_layers' in hp:
            config.num_conv_layers = hp['num_conv_layers']
        if 'dropout' in hp:
            config.dropout = hp['dropout']

        print(f"  hidden_dim: {config.hidden_dim}")
        print(f"  num_conv_layers: {config.num_conv_layers}")
        print(f"  dropout: {config.dropout}")

    return config


def load_cv_checkpoints(cv_checkpoints_dir: str, n_ensemble: int = 5, device='cpu'):
    """Load CV checkpoints for ensemble prediction."""
    ckpt_pattern = os.path.join(cv_checkpoints_dir, '*.pt')
    ckpt_files = glob(ckpt_pattern)

    if not ckpt_files:
        print(f"WARNING: No checkpoints matching {ckpt_pattern}")
        return None, None

    print(f"Found {len(ckpt_files)} CV checkpoints")

    # Load all checkpoints
    checkpoints = []
    for ckpt_path in ckpt_files:
        ckpt = torch.load(ckpt_path, map_location=device)
        ckpt['path'] = ckpt_path
        checkpoints.append(ckpt)

    # Sort by MAE (best first)
    checkpoints.sort(key=lambda x: x.get('val_mae', float('inf')))

    # Select ensemble with fold diversity
    selected = []
    selected_folds = set()
    selected_paths = set()

    # First pass: pick best from each fold
    for ckpt in checkpoints:
        fold = ckpt.get('fold', -1)
        if fold not in selected_folds and len(selected) < n_ensemble:
            selected.append(ckpt)
            selected_folds.add(fold)
            selected_paths.add(ckpt['path'])

    # Second pass: fill remaining slots
    for ckpt in checkpoints:
        if ckpt['path'] not in selected_paths and len(selected) < n_ensemble:
            selected.append(ckpt)
            selected_paths.add(ckpt['path'])

    print(f"Selected {len(selected)} models for ensemble")
    for ckpt in selected:
        print(f"  - {os.path.basename(ckpt['path'])}: MAE={ckpt.get('val_mae', 'N/A'):.4f}")

    return selected, checkpoints


def create_models_from_checkpoints(checkpoints, config, node_feature_dim, device):
    """Create model instances from loaded checkpoints."""
    models = []

    for ckpt in checkpoints:
        hp = ckpt.get('hyperparameters', {})

        model = RGCNMetal(
            node_feature_dim=node_feature_dim,
            hidden_dim=hp.get('hidden_dim', config.hidden_dim),
            num_conv_layers=hp.get('num_conv_layers', config.num_conv_layers),
            num_edge_types=config.num_edge_types,
            dropout=0.0,  # No dropout for inference
            num_properties=len(config.property_names),
        )

        model.load_state_dict(ckpt['model_state_dict'])
        model = model.to(device)
        model.eval()
        models.append(model)

    return models


def predict_batch(models, batch, device, num_properties=1):
    """Get ensemble predictions for a batch."""
    batch = batch.to(device)

    model_preds = []
    with torch.no_grad():
        for model in models:
            preds = model(batch)
            if preds.dim() == 1:
                preds = preds.unsqueeze(1)
            model_preds.append(preds.cpu().numpy())

    # Stack: (n_models, batch_size, n_properties)
    model_preds = np.stack(model_preds, axis=0)

    # Mean and std across models
    mean_preds = np.mean(model_preds, axis=0)
    std_preds = np.std(model_preds, axis=0)

    return mean_preds, std_preds


def predict_dataset(graphs, models, config, device, batch_size=32):
    """Predict properties for a list of graphs."""
    loader = DataLoader(graphs, batch_size=batch_size, shuffle=False)
    num_properties = len(config.property_names)

    all_mean_preds = []
    all_std_preds = []
    all_targets = []

    for batch in tqdm(loader, desc="Predicting"):
        mean_preds, std_preds = predict_batch(models, batch, device, num_properties)
        all_mean_preds.append(mean_preds)
        all_std_preds.append(std_preds)

        # Collect targets
        targets = batch.y
        if targets.dim() == 1 and num_properties > 1:
            targets = targets.view(-1, num_properties)
        elif targets.dim() == 1:
            targets = targets.unsqueeze(1)
        all_targets.append(targets.cpu().numpy())

    all_mean_preds = np.concatenate(all_mean_preds, axis=0)
    all_std_preds = np.concatenate(all_std_preds, axis=0)
    all_targets = np.concatenate(all_targets, axis=0)

    return all_mean_preds, all_std_preds, all_targets


def main():
    parser = argparse.ArgumentParser(description='RGCN_Metal Prediction')

    parser.add_argument('--output_dir', type=str, default=None,
                        help='Output directory with graphs and checkpoints')
    parser.add_argument('--mode', type=str, default='mtl', choices=['mtl', 'single'],
                        help='mtl: 7 properties, single: HL_Gap only')
    parser.add_argument('--hp_file', type=str, default=None,
                        help='Path to hyperparameters JSON file')
    parser.add_argument('--top_k', type=int, default=5,
                        help='Number of top models for ensemble')
    parser.add_argument('--split', type=str, default='test',
                        choices=['train', 'val', 'test', 'all'],
                        help='Which split to predict on')
    parser.add_argument('--output', type=str, default=None,
                        help='Output file path (default: predictions.csv in output_dir)')
    parser.add_argument('--cuda', action='store_true',
                        help='Use CUDA if available')

    args = parser.parse_args()

    # Device
    if args.cuda and torch.cuda.is_available():
        device = torch.device('cuda')
        print(f"Using CUDA: {torch.cuda.get_device_name(0)}")
    else:
        device = torch.device('cpu')
        print("Using CPU")

    print(f"\nStart time: {datetime.now()}")

    # Load configuration
    config = get_config(mode=args.mode)

    if args.output_dir:
        config.output_dir = args.output_dir

    print(f"Output dir: {config.output_dir}")
    print(f"Mode: {args.mode.upper()}")
    print(f"Properties: {config.property_names}")

    # Load hyperparameters if provided
    hp_path = args.hp_file or os.path.join(config.output_dir, 'best_hyperparameters.json')
    if os.path.exists(hp_path):
        config = load_hyperparameters(hp_path, config)

    # Load checkpoints
    checkpoints_dir = os.path.join(config.output_dir, 'cv_results', 'checkpoints')
    checkpoints, _ = load_cv_checkpoints(checkpoints_dir, args.top_k, device)

    if checkpoints is None or len(checkpoints) == 0:
        print("ERROR: No checkpoints loaded")
        sys.exit(1)

    # Load data
    graphs_path = os.path.join(config.output_dir, f"{config.task_name}_graphs.pt")
    meta_path = os.path.join(config.output_dir, f"{config.task_name}_meta.csv")

    graphs, meta_df = load_dataset(graphs_path, meta_path, config.property_names)

    # Auto-detect node feature dimension
    node_feature_dim = graphs[0].x.shape[1]
    print(f"Auto-detected node feature dimension: {node_feature_dim}")

    # Create models
    models = create_models_from_checkpoints(checkpoints, config, node_feature_dim, device)
    print(f"Created ensemble of {len(models)} models")

    # Get split
    train_graphs, val_graphs, test_graphs = get_data_splits(graphs, meta_df)

    if args.split == 'train':
        predict_graphs = train_graphs
        split_name = 'Training'
    elif args.split == 'val':
        predict_graphs = val_graphs
        split_name = 'Validation'
    elif args.split == 'test':
        predict_graphs = test_graphs
        split_name = 'Test'
    else:
        predict_graphs = graphs
        split_name = 'All'

    print(f"\n{split_name} set: {len(predict_graphs)} samples")

    # Predict
    mean_preds, std_preds, targets = predict_dataset(
        predict_graphs, models, config, device
    )

    # Create output DataFrame
    df_pred = pd.DataFrame()

    # Get IDs from metadata based on split
    if args.split == 'train':
        ids = meta_df[meta_df['group'] == 'training']['CSD_code'].tolist()
    elif args.split == 'val':
        ids = meta_df[meta_df['group'].isin(['valid', 'validation'])]['CSD_code'].tolist()
    elif args.split == 'test':
        ids = meta_df[meta_df['group'] == 'test']['CSD_code'].tolist()
    else:
        ids = meta_df['CSD_code'].tolist()

    ids = ids[:len(mean_preds)]
    df_pred['CSD_code'] = ids

    for i, prop in enumerate(config.property_names):
        df_pred[f'{prop}_true'] = targets[:, i]
        df_pred[f'{prop}_pred'] = mean_preds[:, i]
        df_pred[f'{prop}_std'] = std_preds[:, i]

    # Save
    output_path = args.output or os.path.join(config.output_dir, f'predictions_{args.split}.csv')
    df_pred.to_csv(output_path, index=False)
    print(f"\nPredictions saved to: {output_path}")

    # Summary statistics
    print(f"\n{'='*60}")
    print("Prediction Summary")
    print(f"{'='*60}")
    print(f"Total structures: {len(df_pred)}")
    print(f"Ensemble size: {len(models)}")

    for prop in config.property_names:
        pred_col = f'{prop}_pred'
        true_col = f'{prop}_true'
        std_col = f'{prop}_std'

        if pred_col in df_pred.columns and true_col in df_pred.columns:
            valid_mask = ~(df_pred[true_col].isna() | df_pred[pred_col].isna())
            if valid_mask.sum() > 0:
                y_true = df_pred.loc[valid_mask, true_col]
                y_pred = df_pred.loc[valid_mask, pred_col]
                y_std = df_pred.loc[valid_mask, std_col]

                mae = np.abs(y_true - y_pred).mean()
                rmse = np.sqrt(((y_true - y_pred) ** 2).mean())
                unit = TMC_PROPERTY_STATS.get(prop, {}).get('unit', '')

                print(f"\n{prop}:")
                print(f"  MAE:  {mae:.4f} {unit}")
                print(f"  RMSE: {rmse:.4f} {unit}")
                print(f"  Mean uncertainty: {y_std.mean():.4f}")
                print(f"  Samples: {valid_mask.sum()}")

    print(f"\nEnd time: {datetime.now()}")


if __name__ == '__main__':
    main()
