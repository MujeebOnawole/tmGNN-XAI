#!/usr/bin/env python
# xai_multiproperty.py
# RGCN_Metal: Multi-Property XAI using Substructure Masking

"""
Multi-Property XAI module for RGCN_Metal using SUBSTRUCTURE MASKING.

This is a convenience script that wraps xai.py for analyzing ALL 7 properties:
  - HL_Gap, HOMO_Energy, LUMO_Energy, Metal_q, Dipole_M, Polarizability, avg_ml_dist

Uses the same Scenario A framework as xai.py:
  - Consensus: CV < 10% (ensemble models agree)
  - XAI Agreement (DUAL CRITERIA - either satisfies):
    * Criterion 1: ≥70% of ALL node attributions have expected direction
    * Criterion 2: Mean signed attribution has expected direction

COMPUTE EFFICIENCY:
  - Uses ALL models for ensemble PREDICTION
  - Uses ONLY best model for XAI ATTRIBUTION

Usage:
    python xai_multiproperty.py --mode mtl --top_k 5
    python xai_multiproperty.py --mode mtl --top_k 5 --split test
"""

from __future__ import print_function, division

import os
import sys
import json
import argparse
from datetime import datetime
from glob import glob
from collections import defaultdict

import numpy as np
import pandas as pd
import torch
from torch_geometric.data import Batch
from tqdm import tqdm
import logging

from config import get_config, TMC_PROPERTY_STATS
from model import RGCNMetal
from data_module import load_dataset, get_data_splits

# Import from xai.py
from xai import (
    CV_THRESHOLD, AGREEMENT_THRESHOLD, TOP_K_NODES,
    substructure_masking_all_properties,
    get_ensemble_prediction_all_properties,
    check_xai_agreement_regression,
    classify_scenario_regression,
)

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)


PROPERTY_UNITS = {
    'HL_Gap': 'Ha',
    'HOMO_Energy': 'Ha',
    'LUMO_Energy': 'Ha',
    'Metal_q': 'e',
    'Dipole_M': 'Debye',
    'Polarizability': 'a.u.',
    'avg_ml_dist': 'Angstrom',
}


def load_ensemble_models(checkpoints_dir, config, hp, device, node_feature_dim, top_k=5):
    """
    Load ensemble models using best-per-fold selection.

    Selects one model per fold (the best across all repeats for that fold).
    This ensures maximum diversity in training splits, matching the web app
    ensemble strategy. Falls back to top-k by MAE if fold info unavailable.

    Returns:
        models: All models for ensemble prediction
        best_model: Best model for XAI attribution
    """
    ckpt_files = glob(os.path.join(checkpoints_dir, '*.pt'))

    if not ckpt_files:
        raise FileNotFoundError(f"No checkpoints in {checkpoints_dir}")

    checkpoints = []
    for f in ckpt_files:
        ckpt = torch.load(f, map_location='cpu')
        mae = ckpt.get('val_mae', float('inf'))
        basename = os.path.basename(f)
        fold = None
        if '_fold' in basename:
            try:
                fold = int(basename.split('_fold')[1].split('_')[0])
            except (ValueError, IndexError):
                pass
        checkpoints.append((f, mae, ckpt, fold))

    # Best-per-fold: one model per fold, best MAE wins
    fold_best = {}
    for f, mae, ckpt, fold in checkpoints:
        if fold is not None:
            if fold not in fold_best or mae < fold_best[fold][1]:
                fold_best[fold] = (f, mae, ckpt, fold)

    if len(fold_best) >= top_k:
        selected = sorted(fold_best.values(), key=lambda x: x[1])[:top_k]
        logger.info(f"Best-per-fold selection ({len(selected)} models, one per fold):")
    else:
        checkpoints.sort(key=lambda x: x[1])
        selected = checkpoints[:top_k]
        logger.info(f"Fallback: top {len(selected)} models by MAE:")

    top_checkpoints = [(f, mae, ckpt) for f, mae, ckpt, _ in selected]

    for f, mae, _ in top_checkpoints:
        logger.info(f"  {os.path.basename(f)}: MAE = {mae:.4f}")

    models = []
    for _, _, ckpt in top_checkpoints:
        model = RGCNMetal(
            node_feature_dim=node_feature_dim,
            hidden_dim=hp.get('hidden_dim', 128),
            num_conv_layers=hp.get('num_conv_layers', 3),
            num_edge_types=config.num_edge_types,
            dropout=0.0,
            num_properties=len(config.property_names),
        )
        model.load_state_dict(ckpt['model_state_dict'])
        model.to(device)
        model.eval()
        models.append(model)

    best_model = models[0]
    logger.info(f"\nUsing best model for XAI attribution")
    logger.info(f"Using all {len(models)} models for ensemble prediction")

    return models, best_model


class MultiPropertyXAIAnalyzer:
    """
    XAI analyzer for all TMC properties using substructure masking.

    Compute efficient:
      - ALL models for prediction
      - BEST model only for XAI
    """

    def __init__(self, models, best_model, config, device='cpu'):
        self.models = models
        self.best_model = best_model
        self.config = config
        self.device = device
        self.property_names = config.property_names

        # Property means for agreement check
        self.property_means = {
            prop: TMC_PROPERTY_STATS.get(prop, {}).get('mean', 0.0)
            for prop in config.property_names
        }

    def analyze_structure(self, data):
        """Analyze a single structure for all properties."""
        n_nodes = data.x.shape[0]

        # Step 1: Ensemble predictions for all properties (all models)
        ensemble_results = get_ensemble_prediction_all_properties(
            self.models, data, self.device, self.property_names
        )

        # Step 2: XAI attributions for all properties (best model only)
        signed_attrs, magnitude_attrs, _ = substructure_masking_all_properties(
            self.best_model, data, self.device, self.property_names
        )

        # Step 3: Check agreement and classify for each property
        results_per_property = {}

        for prop in self.property_names:
            mean_pred = ensemble_results[prop]['mean_pred']
            std_pred = ensemble_results[prop]['std_pred']
            cv = ensemble_results[prop]['cv']

            prop_mean = self.property_means.get(prop, 0.0)
            agreement_ratio, mean_attr, is_agreed, criterion_used = check_xai_agreement_regression(
                signed_attrs[prop], mean_pred, prop_mean
            )

            scenario, scenario_desc = classify_scenario_regression(cv, is_agreed)

            # Top-k nodes by magnitude
            top_k_indices = np.argsort(magnitude_attrs[prop])[-TOP_K_NODES:][::-1]

            results_per_property[prop] = {
                'prediction': float(mean_pred),
                'uncertainty': float(std_pred),
                'cv': float(cv),
                'agreement_ratio': float(agreement_ratio),
                'mean_attr': float(mean_attr),
                'is_agreed': is_agreed,
                'criterion_used': criterion_used,
                'scenario': scenario,
                'top_k_node_indices': top_k_indices.tolist(),
                'top_k_signed_attrs': signed_attrs[prop][top_k_indices].tolist(),
                'all_signed_attrs': signed_attrs[prop].tolist(),
            }

        return {
            'n_nodes': n_nodes,
            'properties': results_per_property,
        }

    def analyze_batch(self, graphs, meta_df, output_dir):
        """Analyze multiple structures for all properties."""
        logger.info(f"\n{'='*60}")
        logger.info("MULTI-PROPERTY SUBSTRUCTURE MASKING XAI")
        logger.info(f"{'='*60}")
        logger.info(f"Structures to analyze: {len(graphs)}")
        logger.info(f"Properties: {self.property_names}")
        logger.info(f"Using {len(self.models)} models for prediction")
        logger.info(f"Using BEST model only for XAI")
        logger.info(f"Scenario A: CV < {CV_THRESHOLD*100:.0f}% AND agreement >= {AGREEMENT_THRESHOLD*100:.0f}%")

        os.makedirs(output_dir, exist_ok=True)

        all_results = []
        errors = []
        scenario_counts = {prop: defaultdict(int) for prop in self.property_names}

        for i, data in enumerate(tqdm(graphs, desc="Multi-Property XAI")):
            try:
                result = self.analyze_structure(data)

                if meta_df is not None and i < len(meta_df):
                    result['CSD_code'] = meta_df.iloc[i].get('CSD_code', f'graph_{i}')
                else:
                    result['CSD_code'] = f'graph_{i}'

                for prop in self.property_names:
                    scenario_counts[prop][result['properties'][prop]['scenario']] += 1

                all_results.append(result)

            except Exception as e:
                errors.append((i, str(e)))

        logger.info(f"\nSuccessfully analyzed: {len(all_results)}")
        if errors:
            logger.info(f"Errors: {len(errors)}")

        # Save results
        self._save_results(all_results, scenario_counts, output_dir)

        return all_results

    def _save_results(self, results, scenario_counts, output_dir):
        """Save analysis results."""

        scenario_descriptions = {
            'A': 'Trustworthy',
            'B': 'Overconfident',
            'C': 'Underconfident',
            'D': 'Unreliable',
        }

        # Per-property CSVs (includes dual criteria fields)
        for prop in self.property_names:
            rows = []
            for r in results:
                prop_data = r['properties'][prop]
                rows.append({
                    'CSD_code': r['CSD_code'],
                    'n_nodes': r['n_nodes'],
                    'prediction': prop_data['prediction'],
                    'uncertainty': prop_data['uncertainty'],
                    'cv': prop_data['cv'],
                    'agreement_ratio': prop_data['agreement_ratio'],
                    'mean_attr': prop_data['mean_attr'],
                    'is_agreed': prop_data['is_agreed'],
                    'criterion_used': prop_data['criterion_used'],
                    'scenario': prop_data['scenario'],
                })

            df = pd.DataFrame(rows)
            df.to_csv(os.path.join(output_dir, f'xai_results_{prop}.csv'), index=False)

        # Attributions JSON (includes dual criteria fields)
        attr_data = []
        for r in results:
            entry = {'CSD_code': r['CSD_code']}
            for prop in self.property_names:
                entry[f'{prop}_scenario'] = r['properties'][prop]['scenario']
                entry[f'{prop}_agreement'] = r['properties'][prop]['agreement_ratio']
                entry[f'{prop}_mean_attr'] = r['properties'][prop]['mean_attr']
                entry[f'{prop}_criterion'] = r['properties'][prop]['criterion_used']
                entry[f'{prop}_top5'] = r['properties'][prop]['top_k_node_indices']
            attr_data.append(entry)

        with open(os.path.join(output_dir, 'xai_attributions.json'), 'w') as f:
            json.dump(attr_data, f, indent=2)

        # Summary JSON (includes dual criteria statistics)
        summary = {
            'total_structures': len(results),
            'cv_threshold': CV_THRESHOLD,
            'agreement_threshold': AGREEMENT_THRESHOLD,
            'top_k_for_display': TOP_K_NODES,
            'dual_criteria': {
                'criterion_1': '≥70% of ALL node attributions have expected direction',
                'criterion_2': 'Mean signed attribution has expected direction',
                'logic': 'EITHER criterion satisfies agreement',
            },
            'analysis_date': datetime.now().isoformat(),
            'per_property_summary': {},
        }

        for prop in self.property_names:
            prop_results = [r['properties'][prop] for r in results]
            total = len(results)

            # Count which criterion was used
            criterion_counts = {'both': 0, 'ratio': 0, 'mean': 0, 'none': 0}
            for p in prop_results:
                criterion_counts[p['criterion_used']] += 1

            summary['per_property_summary'][prop] = {
                'unit': PROPERTY_UNITS.get(prop, ''),
                'mean_cv': float(np.mean([p['cv'] for p in prop_results])),
                'mean_agreement_ratio': float(np.mean([p['agreement_ratio'] for p in prop_results])),
                'mean_attr': float(np.mean([p['mean_attr'] for p in prop_results])),
                'pct_agreed': 100 * sum(1 for p in prop_results if p['is_agreed']) / total if total > 0 else 0,
                'criterion_used_distribution': criterion_counts,
                'scenario_distribution': dict(scenario_counts[prop]),
                'scenario_A_percentage': 100 * scenario_counts[prop]['A'] / total if total > 0 else 0,
            }

        with open(os.path.join(output_dir, 'xai_summary.json'), 'w') as f:
            json.dump(summary, f, indent=2)

        # Print summary
        logger.info(f"\n{'='*60}")
        logger.info("SCENARIO DISTRIBUTION")
        logger.info(f"{'='*60}")

        for prop in self.property_names:
            counts = scenario_counts[prop]
            total = sum(counts.values())
            logger.info(f"\n{prop} ({PROPERTY_UNITS.get(prop, '')}):")
            for s in ['A', 'B', 'C', 'D']:
                pct = counts[s] / total * 100 if total > 0 else 0
                logger.info(f"  {s}: {counts[s]:4d} ({pct:5.1f}%) - {scenario_descriptions[s]}")

        logger.info(f"\nResults saved to: {output_dir}")


def main():
    parser = argparse.ArgumentParser(description='RGCN_Metal Multi-Property XAI')

    parser.add_argument('--output_dir', type=str, default=None)
    parser.add_argument('--mode', type=str, default='mtl', choices=['mtl', 'single'])
    parser.add_argument('--hp_file', type=str, default=None)
    parser.add_argument('--results_dir', type=str, default='xai_multiproperty_results')
    parser.add_argument('--top_k', type=int, default=5)
    parser.add_argument('--split', type=str, default='test',
                        choices=['train', 'val', 'test', 'all'])
    parser.add_argument('--max_samples', type=int, default=None)
    parser.add_argument('--cuda', action='store_true')

    args = parser.parse_args()

    if args.cuda and torch.cuda.is_available():
        device = torch.device('cuda')
        logger.info(f"Using CUDA: {torch.cuda.get_device_name(0)}")
    else:
        device = torch.device('cpu')
        logger.info("Using CPU")

    logger.info(f"\nStart time: {datetime.now()}")

    config = get_config(mode=args.mode)

    if args.output_dir:
        config.output_dir = args.output_dir

    logger.info(f"Output dir: {config.output_dir}")
    logger.info(f"Properties: {config.property_names}")

    hp_path = args.hp_file or os.path.join(config.output_dir, 'best_hyperparameters.json')
    hp = {}
    if os.path.exists(hp_path):
        with open(hp_path, 'r') as f:
            hp = json.load(f)

    checkpoints_dir = os.path.join(config.output_dir, 'cv_results', 'checkpoints')
    graphs_path = os.path.join(config.output_dir, f"{config.task_name}_graphs.pt")
    meta_path = os.path.join(config.output_dir, f"{config.task_name}_meta.csv")

    graphs, meta_df = load_dataset(graphs_path, meta_path, config.property_names)
    node_feature_dim = graphs[0].x.shape[1]

    models, best_model = load_ensemble_models(
        checkpoints_dir, config, hp, device, node_feature_dim, args.top_k
    )

    train_graphs, val_graphs, test_graphs = get_data_splits(graphs, meta_df)

    if args.split == 'train':
        analyze_graphs = train_graphs
        split_meta = meta_df[meta_df['group'] == 'training'].reset_index(drop=True)
    elif args.split == 'val':
        analyze_graphs = val_graphs
        split_meta = meta_df[meta_df['group'].isin(['valid', 'validation'])].reset_index(drop=True)
    elif args.split == 'test':
        analyze_graphs = test_graphs
        split_meta = meta_df[meta_df['group'] == 'test'].reset_index(drop=True)
    else:
        analyze_graphs = graphs
        split_meta = meta_df

    if args.max_samples:
        analyze_graphs = analyze_graphs[:args.max_samples]
        split_meta = split_meta.iloc[:args.max_samples]

    logger.info(f"Structures to analyze: {len(analyze_graphs)}")

    analyzer = MultiPropertyXAIAnalyzer(models, best_model, config, device)

    xai_output_dir = os.path.join(config.output_dir, args.results_dir)
    results = analyzer.analyze_batch(analyze_graphs, split_meta, xai_output_dir)

    logger.info(f"\nEnd time: {datetime.now()}")


if __name__ == '__main__':
    main()
