"""
final_eval.py - Ensemble evaluation on test set for tmQM RGCN_Metal (Pure PyTorch)

Supports both single-task (HL_Gap) and multi-task (7 properties) modes.
Reports per-property metrics and physics constraint satisfaction.

Usage:
    python final_eval.py --mode mtl --top_k 5
    python final_eval.py --mode single --top_k 5
"""

import os
import json
import argparse
import glob
import torch
import numpy as np
import pandas as pd
from torch_geometric.loader import DataLoader
from datetime import datetime
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
import logging

from config import get_config, TMC_PROPERTY_STATS
from model import RGCNMetal
from data_module import load_dataset, get_data_splits
from loss import compute_per_property_mae, compute_physics_constraint_satisfaction

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)


def load_ensemble(checkpoints_dir, config, hp, device, node_feature_dim, top_k=5):
    """Load diverse ensemble: best-per-fold with all repeats represented.

    Selection strategy (ensures both fold AND repeat diversity):
    1. Parse all checkpoints, index by (repeat, fold).
    2. Pick the single best fold for each repeat (guarantees all repeats present).
    3. Fill remaining slots (up to top_k) with best-per-fold from uncovered folds,
       preferring folds not yet selected.

    Rationale: Different folds = different training data (80% splits) = genuine
    model diversity. Different repeats = different random seeds = guards against
    unlucky initializations. Both matter for robust uncertainty estimation.
    """
    import re
    from collections import defaultdict

    ckpt_files = glob.glob(os.path.join(checkpoints_dir, '*.pt'))
    if not ckpt_files:
        raise FileNotFoundError(f"No checkpoints found in {checkpoints_dir}")

    # Parse all checkpoints: (repeat, fold) -> (filepath, val_mae, ckpt_dict)
    all_ckpts = {}
    for f in ckpt_files:
        basename = os.path.basename(f)
        match = re.match(r'repeat(\d+)_fold(\d+)_best\.pt', basename)
        if not match:
            logger.warning(f"Skipping unrecognized checkpoint: {basename}")
            continue
        repeat_id = int(match.group(1))
        fold_id = int(match.group(2))
        ckpt = torch.load(f, map_location='cpu')
        val_mae = ckpt.get('val_mae', float('inf'))
        all_ckpts[(repeat_id, fold_id)] = (f, val_mae, ckpt)

    if not all_ckpts:
        raise FileNotFoundError(f"No valid repeat*_fold*_best.pt checkpoints in {checkpoints_dir}")

    # Step 1: Best fold for each repeat (guarantees all repeats represented)
    repeats = sorted(set(r for r, f in all_ckpts.keys()))
    selected = {}  # (repeat, fold) -> (filepath, val_mae, ckpt)
    used_folds = set()

    for rep in repeats:
        rep_ckpts = {(r, f): v for (r, f), v in all_ckpts.items() if r == rep}
        best_key = min(rep_ckpts, key=lambda k: rep_ckpts[k][1])
        selected[best_key] = rep_ckpts[best_key]
        used_folds.add(best_key[1])

    # Step 2: Fill remaining slots with best-per-fold from uncovered folds
    all_folds = sorted(set(f for r, f in all_ckpts.keys()))
    remaining_folds = [f for f in all_folds if f not in used_folds]

    for fold_id in remaining_folds:
        if len(selected) >= top_k:
            break
        fold_ckpts = {(r, f): v for (r, f), v in all_ckpts.items() if f == fold_id}
        best_key = min(fold_ckpts, key=lambda k: fold_ckpts[k][1])
        selected[best_key] = fold_ckpts[best_key]

    # Sort by (repeat, fold) for deterministic ordering
    top_checkpoints = [selected[k] for k in sorted(selected.keys())]

    # Log selection
    repeats_used = sorted(set(k[0] for k in selected.keys()))
    folds_used = sorted(set(k[1] for k in selected.keys()))
    logger.info(f"Loading diverse ensemble ({len(top_checkpoints)} models):")
    logger.info(f"  Repeats represented: {repeats_used}")
    logger.info(f"  Folds represented: {folds_used}")
    for f, mae, _ in top_checkpoints:
        logger.info(f"  {os.path.basename(f)}: val_MAE = {mae:.6f}")

    # Load models (use auto-detected node_feature_dim, not config)
    models = []
    for _, _, ckpt in top_checkpoints:
        model = RGCNMetal(
            node_feature_dim=node_feature_dim,
            hidden_dim=hp.get('hidden_dim', 128),
            num_conv_layers=hp.get('num_conv_layers', 3),
            num_edge_types=config.num_edge_types,
            dropout=hp.get('dropout', 0.2),
            num_properties=len(config.property_names),
        )
        model.load_state_dict(ckpt['model_state_dict'])
        model.to(device)
        model.eval()
        models.append(model)

    return models


def ensemble_predict(models, data_loader, device, num_properties=1):
    """Get ensemble predictions (mean of all models)."""
    all_preds = []
    all_targets = []

    with torch.no_grad():
        for batch in data_loader:
            batch = batch.to(device)

            # Get predictions from all models
            model_preds = []
            for model in models:
                preds = model(batch)
                if preds.dim() == 1:
                    preds = preds.unsqueeze(1)
                model_preds.append(preds.cpu().numpy())

            # Ensemble mean
            ensemble_pred = np.mean(model_preds, axis=0)
            all_preds.append(ensemble_pred)

            targets = batch.y
            # Reshape targets from [batch_size * num_props] to [batch_size, num_props]
            if targets.dim() == 1 and num_properties > 1:
                targets = targets.view(-1, num_properties)
            elif targets.dim() == 1:
                targets = targets.unsqueeze(1)
            all_targets.append(targets.cpu().numpy())

    all_preds = np.concatenate(all_preds, axis=0)
    all_targets = np.concatenate(all_targets, axis=0)

    return all_preds, all_targets


def evaluate_ensemble(config, top_k=5):
    """
    Evaluate ensemble on test set with MTL support.

    Reports per-property metrics and physics constraint satisfaction.
    """

    # Paths
    graphs_path = os.path.join(config.output_dir, f"{config.task_name}_graphs.pt")
    meta_path = os.path.join(config.output_dir, f"{config.task_name}_meta.csv")
    checkpoints_dir = os.path.join(config.output_dir, 'cv_results', 'checkpoints')

    # Load data
    graphs, meta_df = load_dataset(graphs_path, meta_path, config.property_names)
    _, _, test_graphs = get_data_splits(graphs, meta_df)

    # Auto-detect node feature dimension from actual data
    node_feature_dim = graphs[0].x.shape[1]
    logger.info(f"Auto-detected node feature dimension: {node_feature_dim}")
    logger.info(f"Properties: {config.property_names}")
    logger.info(f"MTL mode: {config.mtl_mode}")

    if len(test_graphs) == 0:
        logger.warning("No test data found!")
        return None

    logger.info(f"Test set: {len(test_graphs)} samples")

    # Load hyperparameters
    hp_path = os.path.join(config.output_dir, 'best_hyperparameters.json')
    hp = json.load(open(hp_path)) if os.path.exists(hp_path) else {}

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    # Load ensemble
    models = load_ensemble(checkpoints_dir, config, hp, device, node_feature_dim, top_k)

    # Predict
    test_loader = DataLoader(test_graphs, batch_size=32, shuffle=False)
    num_properties = len(config.property_names)
    preds, targets = ensemble_predict(models, test_loader, device, num_properties)

    # =========================================================================
    # Calculate metrics for ALL properties
    # =========================================================================
    results = {
        'ensemble_size': len(models),
        'test_samples': len(test_graphs),
        'mtl_mode': config.mtl_mode,
        'property_names': config.property_names,
    }

    # Per-property MAE
    mae_dict = compute_per_property_mae(preds, targets, config.property_names)

    for prop in config.property_names:
        mask = ~np.isnan(targets[:, config.property_names.index(prop)])
        if mask.sum() > 0:
            y_true = targets[mask, config.property_names.index(prop)]
            y_pred = preds[mask, config.property_names.index(prop)]

            mae = mean_absolute_error(y_true, y_pred)
            rmse = np.sqrt(mean_squared_error(y_true, y_pred))
            r2 = r2_score(y_true, y_pred) if len(y_true) > 1 else 0.0

            unit = TMC_PROPERTY_STATS.get(prop, {}).get('unit', '')
            results[prop] = {
                'mae': float(mae),
                'rmse': float(rmse),
                'r2': float(r2),
                'unit': unit,
                'n_samples': int(mask.sum()),
            }

    # =========================================================================
    # Physics constraint satisfaction (MTL mode only)
    # =========================================================================
    if config.mtl_mode and len(config.property_names) >= 3:
        physics_metrics = compute_physics_constraint_satisfaction(
            preds,
            gap_idx=0,  # HL_Gap
            homo_idx=1,  # HOMO_Energy
            lumo_idx=2,  # LUMO_Energy
            tolerance=0.01,  # Ha
        )
        results['physics_constraint'] = physics_metrics

    # =========================================================================
    # Save results
    # =========================================================================
    with open(os.path.join(config.output_dir, 'ensemble_summary.json'), 'w') as f:
        json.dump(results, f, indent=2)

    # Save predictions (all properties)
    pred_df = pd.DataFrame()
    for i, prop in enumerate(config.property_names):
        pred_df[f'{prop}_true'] = targets[:, i]
        pred_df[f'{prop}_pred'] = preds[:, i]
    pred_df.to_csv(os.path.join(config.output_dir, 'test_predictions.csv'), index=False)

    # =========================================================================
    # Print summary
    # =========================================================================
    logger.info("\n" + "="*60)
    logger.info("ENSEMBLE TEST RESULTS")
    logger.info("="*60)

    for prop in config.property_names:
        if prop in results:
            r = results[prop]
            unit = r.get('unit', '')
            logger.info(f"{prop}: MAE={r['mae']:.4f} {unit}, RMSE={r['rmse']:.4f} {unit}, R²={r['r2']:.3f}")

    if 'physics_constraint' in results:
        pc = results['physics_constraint']
        logger.info(f"\nPhysics Constraint (Gap = LUMO - HOMO):")
        logger.info(f"  MAE: {pc['constraint_mae']:.4f} Ha")
        logger.info(f"  Satisfaction rate: {pc['satisfaction_rate']*100:.1f}% (tolerance: {pc['tolerance_used']} Ha)")

    return results


def main():
    parser = argparse.ArgumentParser(description='Ensemble evaluation for tmQM RGCN_Metal')
    parser.add_argument('--mode', type=str, default='mtl', choices=['mtl', 'single'],
                        help='mtl: 7 properties, single: HL_Gap only')
    parser.add_argument('--top_k', type=int, default=5, help='Max models (uses best-per-fold selection, so this caps at num_folds)')
    parser.add_argument('--output_dir', type=str, default=None)
    args = parser.parse_args()

    config = get_config(mode=args.mode)

    if args.output_dir:
        config.output_dir = args.output_dir

    logger.info(f"=" * 60)
    logger.info(f"RGCN_Metal Ensemble Evaluation")
    logger.info(f"=" * 60)
    logger.info(f"Mode: {args.mode.upper()}")
    logger.info(f"Properties: {config.property_names}")
    logger.info(f"Top-k: {args.top_k}")
    logger.info(f"Start: {datetime.now()}")

    evaluate_ensemble(config, args.top_k)

    logger.info(f"End: {datetime.now()}")


if __name__ == '__main__':
    main()
