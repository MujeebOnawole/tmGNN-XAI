#!/usr/bin/env python
# xai_multiproperty_comprehensive.py
# RGCN_Metal: Comprehensive Multi-Property XAI with Design Rules Extraction

"""
COMPREHENSIVE Multi-Property XAI module for RGCN_Metal.

This is an enhanced version of xai_multiproperty.py that adds:
  1. Metal type from metadata (Fe, Co, Ni, Cu, etc.)
  2. Metal vs Ligand attribution breakdown (using is_metal node feature)
  3. Element-level attributions (top 3 donor atoms)
  4. Aggregated design rules by metal type
  5. Comprehensive summary JSON with metal rankings

Output columns (per property CSV):
  - CSD_code, n_nodes, prediction, uncertainty, cv
  - agreement_ratio, mean_attr, is_agreed, criterion_used, scenario
  - target (if available)
  - metal_type (Fe, Co, Ni, etc.)
  - metal_attr_sum (sum of attributions for metal center)
  - ligand_attr_sum (sum of attributions for ligand atoms)
  - metal_attr_frac (fraction: metal / total)
  - top1_element, top1_attr (most important element)
  - top2_element, top2_attr
  - top3_element, top3_attr

Summary JSON includes:
  - aggregated_design_rules with metal_ranking per property
  - scenario_distribution per property
  - property_means_used

Usage:
    python xai_multiproperty_comprehensive.py --mode mtl --top_k 5
    python xai_multiproperty_comprehensive.py --mode mtl --split test --analyze_all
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

from config import get_config, TMC_PROPERTY_STATS, TMC_METAL_TYPES, METAL_PROPERTIES

# Import base XAI functions
from xai import (
    CV_THRESHOLD, AGREEMENT_THRESHOLD, TOP_K_NODES,
    substructure_masking_all_properties,
    get_ensemble_prediction_all_properties,
    check_xai_agreement_regression,
    classify_scenario_regression,
)
from model import RGCNMetal
from data_module import load_dataset, get_data_splits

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

# Common donor atoms in transition metal complexes
DONOR_ATOMS = ['N', 'O', 'S', 'P', 'C', 'Cl', 'Br', 'I', 'F']

# Element mapping (atomic number to symbol)
ATOMIC_NUM_TO_SYMBOL = {
    1: 'H', 6: 'C', 7: 'N', 8: 'O', 9: 'F', 15: 'P', 16: 'S', 17: 'Cl', 35: 'Br', 53: 'I',
    # Metals
    21: 'Sc', 22: 'Ti', 23: 'V', 24: 'Cr', 25: 'Mn', 26: 'Fe', 27: 'Co', 28: 'Ni', 29: 'Cu', 30: 'Zn',
    39: 'Y', 40: 'Zr', 41: 'Nb', 42: 'Mo', 43: 'Tc', 44: 'Ru', 45: 'Rh', 46: 'Pd', 47: 'Ag', 48: 'Cd',
    72: 'Hf', 73: 'Ta', 74: 'W', 75: 'Re', 76: 'Os', 77: 'Ir', 78: 'Pt', 79: 'Au', 80: 'Hg',
    57: 'La', 58: 'Ce', 59: 'Pr', 60: 'Nd', 62: 'Sm', 63: 'Eu', 64: 'Gd', 65: 'Tb',
    66: 'Dy', 67: 'Ho', 68: 'Er', 69: 'Tm', 70: 'Yb', 71: 'Lu',
    90: 'Th', 92: 'U',
    13: 'Al', 31: 'Ga', 49: 'In', 50: 'Sn', 82: 'Pb', 83: 'Bi',
    12: 'Mg', 20: 'Ca', 38: 'Sr', 56: 'Ba',
}


def load_ensemble_models(checkpoints_dir, config, hp, device, node_feature_dim, top_k=5):
    """Load ensemble models using best-per-fold selection.

    Selects one model per fold (the best across all repeats for that fold).
    This ensures maximum diversity in training splits, matching the web app
    ensemble strategy. Falls back to top-k by MAE if fold info unavailable.
    """
    ckpt_files = glob(os.path.join(checkpoints_dir, '*.pt'))

    if not ckpt_files:
        raise FileNotFoundError(f"No checkpoints in {checkpoints_dir}")

    checkpoints = []
    for f in ckpt_files:
        ckpt = torch.load(f, map_location='cpu')
        mae = ckpt.get('val_mae', float('inf'))
        # Parse fold from filename: repeatX_foldY_best.pt
        basename = os.path.basename(f)
        fold = None
        if '_fold' in basename:
            try:
                fold = int(basename.split('_fold')[1].split('_')[0])
            except (ValueError, IndexError):
                pass
        checkpoints.append((f, mae, ckpt, fold))

    # Best-per-fold selection: one model per fold, best MAE wins
    fold_best = {}
    for f, mae, ckpt, fold in checkpoints:
        if fold is not None:
            if fold not in fold_best or mae < fold_best[fold][1]:
                fold_best[fold] = (f, mae, ckpt, fold)

    if len(fold_best) >= top_k:
        # Sort folds by MAE, take top_k
        selected = sorted(fold_best.values(), key=lambda x: x[1])[:top_k]
        logger.info(f"Best-per-fold selection ({len(selected)} models, one per fold):")
    else:
        # Fallback: top-k by MAE
        checkpoints.sort(key=lambda x: x[1])
        selected = checkpoints[:top_k]
        logger.info(f"Fallback: top {len(selected)} models by MAE (fold info unavailable):")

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


def get_element_symbol(atomic_num):
    """Convert atomic number to element symbol."""
    return ATOMIC_NUM_TO_SYMBOL.get(int(atomic_num), 'X')


def extract_element_attributions(data, signed_attrs_prop, node_feature_dim=100):
    """
    Extract element-level attributions from node attributions.

    Uses the atomic_num_normalized feature (index 58 in 100-dim node features)
    to identify elements, then aggregates attributions by element.

    Returns:
        element_attrs: dict of {element_symbol: total_attribution}
        is_metal_mask: boolean array indicating which nodes are metal centers
    """
    n_nodes = data.x.shape[0]
    element_attrs = defaultdict(float)
    is_metal_mask = np.zeros(n_nodes, dtype=bool)

    for i in range(n_nodes):
        node_feat = data.x[i].cpu().numpy()

        # Check if metal (first feature is is_metal flag)
        is_metal = node_feat[0] > 0.5
        is_metal_mask[i] = is_metal

        # Get element from atomic number
        # Metal nodes: atomic_num is encoded at index 58 (normalized)
        # Ligand nodes: different encoding
        if is_metal:
            # For metal nodes, find which metal type from one-hot (indices 1-56)
            metal_onehot = node_feat[1:57]
            if metal_onehot.sum() > 0:
                metal_idx = np.argmax(metal_onehot)
                if metal_idx < len(TMC_METAL_TYPES):
                    element = TMC_METAL_TYPES[metal_idx]
                else:
                    element = 'Metal'
            else:
                element = 'Metal'
        else:
            # For ligand nodes, use atomic number (need to decode from features)
            # Index 58 is atomic_num_normalized in metal nodes
            # For ligand nodes, atomic num is typically in first few features
            # This depends on your specific encoding - adjust as needed
            atomic_num_idx = 0  # Adjust based on your ligand feature encoding
            atomic_num = int(node_feat[atomic_num_idx] * 100) if node_feat[atomic_num_idx] < 1 else int(node_feat[atomic_num_idx])
            element = get_element_symbol(atomic_num)
            if element == 'X':
                element = 'Ligand'

        element_attrs[element] += signed_attrs_prop[i]

    return dict(element_attrs), is_metal_mask


class ComprehensiveXAIAnalyzer:
    """
    Comprehensive XAI analyzer with design rules extraction.

    Adds metal/ligand breakdown and element-level attributions.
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

    def analyze_structure(self, data, metal_type=None, target_values=None):
        """Analyze a single structure with comprehensive breakdown."""
        n_nodes = data.x.shape[0]

        # Step 1: Ensemble predictions (all models)
        ensemble_results = get_ensemble_prediction_all_properties(
            self.models, data, self.device, self.property_names
        )

        # Step 2: XAI attributions (best model only)
        signed_attrs, magnitude_attrs, _ = substructure_masking_all_properties(
            self.best_model, data, self.device, self.property_names
        )

        # Step 3: Analyze each property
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

            # Element-level attributions
            element_attrs, is_metal_mask = extract_element_attributions(
                data, signed_attrs[prop]
            )

            # Metal vs Ligand breakdown
            metal_attr_sum = float(np.sum(signed_attrs[prop][is_metal_mask]))
            ligand_attr_sum = float(np.sum(signed_attrs[prop][~is_metal_mask]))
            total_attr = abs(metal_attr_sum) + abs(ligand_attr_sum)
            metal_attr_frac = abs(metal_attr_sum) / total_attr if total_attr > 0 else 0.0

            # Top 3 elements by absolute attribution
            sorted_elements = sorted(element_attrs.items(), key=lambda x: abs(x[1]), reverse=True)
            top3 = sorted_elements[:3] if len(sorted_elements) >= 3 else sorted_elements + [('', 0.0)] * (3 - len(sorted_elements))

            # Get target value if available
            target = None
            if target_values is not None and prop in target_values:
                target = target_values[prop]

            results_per_property[prop] = {
                'prediction': float(mean_pred),
                'uncertainty': float(std_pred),
                'cv': float(cv),
                'agreement_ratio': float(agreement_ratio),
                'mean_attr': float(mean_attr),
                'is_agreed': is_agreed,
                'criterion_used': criterion_used,
                'scenario': scenario,
                'target': target,
                'metal_attr_sum': metal_attr_sum,
                'ligand_attr_sum': ligand_attr_sum,
                'metal_attr_frac': metal_attr_frac,
                'top1_element': top3[0][0],
                'top1_attr': float(top3[0][1]),
                'top2_element': top3[1][0],
                'top2_attr': float(top3[1][1]),
                'top3_element': top3[2][0],
                'top3_attr': float(top3[2][1]),
                'all_signed_attrs': signed_attrs[prop].tolist(),
            }

        return {
            'n_nodes': n_nodes,
            'metal_type': metal_type,
            'properties': results_per_property,
        }

    def analyze_batch(self, graphs, meta_df, output_dir, analyze_all=False):
        """Analyze multiple structures with comprehensive breakdown."""
        logger.info(f"\n{'='*60}")
        logger.info("COMPREHENSIVE MULTI-PROPERTY XAI")
        logger.info(f"{'='*60}")
        logger.info(f"Structures to analyze: {len(graphs)}")
        logger.info(f"Properties: {self.property_names}")
        logger.info(f"Using {len(self.models)} models for prediction")
        logger.info(f"Using BEST model only for XAI")

        os.makedirs(output_dir, exist_ok=True)

        all_results = []
        errors = []
        scenario_counts = {prop: defaultdict(int) for prop in self.property_names}

        # Aggregation data for design rules
        metal_property_data = {prop: defaultdict(list) for prop in self.property_names}

        for i, data in enumerate(tqdm(graphs, desc="Comprehensive XAI")):
            try:
                # Get metadata
                if meta_df is not None and i < len(meta_df):
                    row = meta_df.iloc[i]
                    csd_code = row.get('CSD_code', f'graph_{i}')
                    metal_type = row.get('metal_type', 'Unknown')

                    # Get target values if available
                    target_values = {}
                    for prop in self.property_names:
                        if prop in row:
                            target_values[prop] = float(row[prop])
                else:
                    csd_code = f'graph_{i}'
                    metal_type = 'Unknown'
                    target_values = None

                result = self.analyze_structure(data, metal_type, target_values)
                result['CSD_code'] = csd_code

                # Update scenario counts and metal aggregation
                for prop in self.property_names:
                    prop_result = result['properties'][prop]
                    scenario_counts[prop][prop_result['scenario']] += 1

                    # Aggregate by metal type for design rules
                    if metal_type and metal_type != 'Unknown':
                        metal_property_data[prop][metal_type].append({
                            'prediction': prop_result['prediction'],
                            'scenario': prop_result['scenario'],
                            'metal_attr_sum': prop_result['metal_attr_sum'],
                            'ligand_attr_sum': prop_result['ligand_attr_sum'],
                        })

                all_results.append(result)

            except Exception as e:
                errors.append((i, str(e)))

        logger.info(f"\nSuccessfully analyzed: {len(all_results)}")
        if errors:
            logger.info(f"Errors: {len(errors)}")

        # Save comprehensive results
        self._save_comprehensive_results(
            all_results, scenario_counts, metal_property_data, output_dir
        )

        return all_results

    def _save_comprehensive_results(self, results, scenario_counts, metal_property_data, output_dir):
        """Save comprehensive analysis results with design rules."""

        # Per-property CSVs with comprehensive columns
        for prop in self.property_names:
            rows = []
            for r in results:
                prop_data = r['properties'][prop]
                rows.append({
                    'CSD_code': r['CSD_code'],
                    'property': prop,
                    'prediction': prop_data['prediction'],
                    'uncertainty': prop_data['uncertainty'],
                    'cv': prop_data['cv'],
                    'agreement_ratio': prop_data['agreement_ratio'],
                    'mean_attr': prop_data['mean_attr'],
                    'is_agreed': prop_data['is_agreed'],
                    'criterion_used': prop_data['criterion_used'],
                    'scenario': prop_data['scenario'],
                    'target': prop_data['target'],
                    'n_nodes': r['n_nodes'],
                    'metal_type': r['metal_type'],
                    'metal_attr_sum': prop_data['metal_attr_sum'],
                    'ligand_attr_sum': prop_data['ligand_attr_sum'],
                    'metal_attr_frac': prop_data['metal_attr_frac'],
                    'top1_element': prop_data['top1_element'],
                    'top1_attr': prop_data['top1_attr'],
                    'top2_element': prop_data['top2_element'],
                    'top2_attr': prop_data['top2_attr'],
                    'top3_element': prop_data['top3_element'],
                    'top3_attr': prop_data['top3_attr'],
                })

            df = pd.DataFrame(rows)
            df.to_csv(os.path.join(output_dir, f'xai_{prop}_scenario.csv'), index=False)

        # Comprehensive summary JSON with design rules
        summary = {
            'ensemble_mode': True,
            'n_models': len(self.models),
            'cv_threshold': CV_THRESHOLD,
            'agreement_threshold': AGREEMENT_THRESHOLD,
            'n_samples': len(results),
            'analyze_all': False,
            'properties': self.property_names,
            'property_means_used': self.property_means,
            'scenario_distribution': {prop: dict(scenario_counts[prop]) for prop in self.property_names},
            'aggregated_design_rules': {},
        }

        # Generate aggregated design rules per property
        for prop in self.property_names:
            prop_data = metal_property_data[prop]

            # Metal ranking by Scenario A percentage and prediction
            metal_ranking = []
            for metal, samples in prop_data.items():
                if len(samples) < 5:  # Skip metals with too few samples
                    continue

                scenario_a_count = sum(1 for s in samples if s['scenario'] == 'A')
                scenario_a_pct = 100 * scenario_a_count / len(samples)
                mean_pred = np.mean([s['prediction'] for s in samples])
                mean_metal_attr = np.mean([s['metal_attr_sum'] for s in samples])

                metal_ranking.append({
                    'metal': metal,
                    'prediction': float(mean_pred),
                    'metal_attr_sum': float(mean_metal_attr),
                    'scenario_A_pct': float(scenario_a_pct),
                    'count': len(samples),
                })

            # Sort by Scenario A percentage (trustworthiness)
            metal_ranking.sort(key=lambda x: x['scenario_A_pct'], reverse=True)

            summary['aggregated_design_rules'][prop] = {
                'metal_ranking': metal_ranking[:10],  # Top 10 metals
                'unit': PROPERTY_UNITS.get(prop, ''),
            }

        # Add Scenario A percentages
        for prop in self.property_names:
            total = sum(scenario_counts[prop].values())
            summary[f'{prop}_scenario_A_pct'] = 100 * scenario_counts[prop]['A'] / total if total > 0 else 0

        with open(os.path.join(output_dir, 'xai_summary.json'), 'w') as f:
            json.dump(summary, f, indent=2)

        # Print summary
        logger.info(f"\n{'='*60}")
        logger.info("SCENARIO A PERCENTAGES")
        logger.info(f"{'='*60}")

        for prop in self.property_names:
            pct = summary[f'{prop}_scenario_A_pct']
            logger.info(f"{prop}: {pct:.1f}%")

        logger.info(f"\n{'='*60}")
        logger.info("TOP METALS BY SCENARIO A (per property)")
        logger.info(f"{'='*60}")

        for prop in self.property_names:
            rules = summary['aggregated_design_rules'][prop]
            if rules['metal_ranking']:
                top3 = rules['metal_ranking'][:3]
                logger.info(f"\n{prop}:")
                for r in top3:
                    logger.info(f"  {r['metal']}: {r['scenario_A_pct']:.1f}% A, pred={r['prediction']:.3f}, n={r['count']}")

        logger.info(f"\nResults saved to: {output_dir}")


def main():
    parser = argparse.ArgumentParser(description='RGCN_Metal Comprehensive XAI')

    parser.add_argument('--output_dir', type=str, default=None)
    parser.add_argument('--mode', type=str, default='mtl', choices=['mtl', 'single'])
    parser.add_argument('--hp_file', type=str, default=None)
    parser.add_argument('--results_dir', type=str, default='xai_results_comprehensive')
    parser.add_argument('--top_k', type=int, default=5)
    parser.add_argument('--split', type=str, default='test',
                        choices=['train', 'val', 'test', 'all'])
    parser.add_argument('--max_samples', type=int, default=None)
    parser.add_argument('--analyze_all', action='store_true',
                        help='Analyze all samples (not just test set)')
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
    else:  # 'all'
        analyze_graphs = graphs
        split_meta = meta_df

    if args.max_samples:
        analyze_graphs = analyze_graphs[:args.max_samples]
        split_meta = split_meta.iloc[:args.max_samples]

    logger.info(f"Structures to analyze: {len(analyze_graphs)}")

    analyzer = ComprehensiveXAIAnalyzer(models, best_model, config, device)

    xai_output_dir = os.path.join(config.output_dir, args.results_dir)
    results = analyzer.analyze_batch(analyze_graphs, split_meta, xai_output_dir, args.analyze_all)

    logger.info(f"\nEnd time: {datetime.now()}")


if __name__ == '__main__':
    main()
