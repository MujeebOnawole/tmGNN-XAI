#!/usr/bin/env python
# xai.py
# RGCN_Metal: Explainable AI for transition metal complex property predictions

"""
XAI module for RGCN_Metal using validated SUBSTRUCTURE MASKING (occlusion) approach.

This is the ONLY XAI method used - validated as best approach for RGCN in:
  Onawole et al. "A Framework for Evaluating Explainable AI in Antimicrobial Drug Discovery"

SCENARIO A DEFINITION FOR REGRESSION:
=====================================
For classification (original framework):
  - Consensus: All 5 models predict same class
  - XAI Agreement (DUAL CRITERIA - either satisfies):
    * Criterion 1: ≥70% of ALL fragments have attributions aligning with prediction
    * Criterion 2: Mean attribution has expected sign with magnitude ≥0.1

For regression (adapted for continuous properties):
  - Consensus: Low ensemble CV (models agree on value)
  - XAI Agreement (DUAL CRITERIA - either satisfies):
    * Criterion 1: ≥70% of ALL node attributions have expected direction
    * Criterion 2: Mean signed attribution has expected direction

  Direction logic:
    * If prediction > property_mean (high value): expect POSITIVE attributions
      (masking node DECREASES property → node contributes to HIGH value)
    * If prediction < property_mean (low value): expect NEGATIVE attributions
      (masking node INCREASES property → node contributes to LOW value)

COMPUTE EFFICIENCY:
  - Use ALL 5 models for ensemble PREDICTION (get consensus)
  - Use ONLY 1 model (best) for XAI ATTRIBUTION (save compute)

Usage:
    python xai.py --mode mtl --top_k 5
    python xai.py --mode mtl --top_k 5 --target_property HL_Gap
"""

from __future__ import print_function, division

import os
import sys
import json
import argparse
import glob
import warnings
from datetime import datetime
from collections import defaultdict
from typing import Dict, List, Tuple, Optional

import numpy as np
import pandas as pd
import torch
from torch_geometric.data import Data, Batch
from tqdm import tqdm
import logging

from config import get_config, TMC_PROPERTY_STATS, EDGE_TYPES
from model import RGCNMetal
from data_module import load_dataset, get_data_splits

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)


# =============================================================================
# SCENARIO A THRESHOLDS
# =============================================================================

# Consensus threshold: CV (coefficient of variation) for "high confidence"
CV_THRESHOLD = 0.10  # 10% relative std = high confidence

# XAI Agreement threshold: fraction of ALL attributions matching expected direction
AGREEMENT_THRESHOLD = 0.70  # 70% agreement required (Criterion 1)

# Top-k nodes to report (for interpretability, not for agreement check)
TOP_K_NODES = 5


# =============================================================================
# ENSEMBLE LOADING
# =============================================================================

def load_ensemble_models(checkpoints_dir, config, hp, device, node_feature_dim, top_k=5):
    """
    Load ensemble models using best-per-fold selection.

    Selects one model per fold (the best across all repeats for that fold).
    This ensures maximum diversity in training splits, matching the web app
    ensemble strategy. Falls back to top-k by MAE if fold info unavailable.

    Returns:
        models: List of models (all for prediction)
        best_model: Single best model (for XAI attribution)
    """
    ckpt_files = glob.glob(os.path.join(checkpoints_dir, '*.pt'))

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

    # Best model is first (lowest MAE) - used for XAI
    best_model = models[0]
    logger.info(f"\nUsing best model for XAI attribution (saves compute)")
    logger.info(f"Using all {len(models)} models for ensemble prediction")

    return models, best_model


# =============================================================================
# SUBSTRUCTURE MASKING (OCCLUSION) - THE ONLY XAI METHOD
# =============================================================================

def substructure_masking(model, data, device='cpu', target_idx=0):
    """
    Compute node attributions using substructure masking (occlusion).

    SIGNED attribution: base_pred - masked_pred
      - Positive: masking DECREASES prediction (node contributes positively)
      - Negative: masking INCREASES prediction (node contributes negatively)

    Args:
        model: Single RGCN model (best model for compute efficiency)
        data: PyG Data object (single graph)
        device: torch device
        target_idx: Which property to compute attribution for

    Returns:
        signed_attributions: np.array (n_nodes,) - SIGNED values
        magnitude_attributions: np.array (n_nodes,) - absolute values
        base_pred: float - baseline prediction
    """
    model.eval()
    n_nodes = data.x.shape[0]
    batch = Batch.from_data_list([data]).to(device)

    # Get baseline prediction
    with torch.no_grad():
        output = model(batch)
        if output.dim() > 1 and output.shape[-1] > 1:
            base_pred = output[0, target_idx].item()
        else:
            base_pred = output.item()

    signed_attributions = np.zeros(n_nodes)

    for i in range(n_nodes):
        # Mask node i by zeroing its features
        masked_data = data.clone()
        masked_x = data.x.clone()
        masked_x[i] = 0
        masked_data.x = masked_x

        masked_batch = Batch.from_data_list([masked_data]).to(device)

        with torch.no_grad():
            output = model(masked_batch)
            if output.dim() > 1 and output.shape[-1] > 1:
                masked_pred = output[0, target_idx].item()
            else:
                masked_pred = output.item()

        # SIGNED attribution: positive = node contributes to higher value
        signed_attributions[i] = base_pred - masked_pred

    magnitude_attributions = np.abs(signed_attributions)

    return signed_attributions, magnitude_attributions, base_pred


def substructure_masking_all_properties(model, data, device='cpu', property_names=None):
    """
    Compute attributions for ALL properties at once (efficient).

    Returns:
        signed_attrs: dict {prop_name: np.array of signed attributions}
        magnitude_attrs: dict {prop_name: np.array of magnitude attributions}
        base_preds: np.array of baseline predictions
    """
    model.eval()
    n_nodes = data.x.shape[0]
    batch = Batch.from_data_list([data]).to(device)

    # Get baseline predictions for all properties
    with torch.no_grad():
        output = model(batch)
        if output.dim() == 1:
            output = output.unsqueeze(0)
        base_preds = output[0].cpu().numpy()

    num_properties = len(base_preds)
    signed_attrs = {i: np.zeros(n_nodes) for i in range(num_properties)}

    # Compute attribution for each node
    for node_i in range(n_nodes):
        masked_data = data.clone()
        masked_x = data.x.clone()
        masked_x[node_i] = 0
        masked_data.x = masked_x

        masked_batch = Batch.from_data_list([masked_data]).to(device)

        with torch.no_grad():
            output = model(masked_batch)
            if output.dim() == 1:
                output = output.unsqueeze(0)
            masked_preds = output[0].cpu().numpy()

        for prop_i in range(num_properties):
            # SIGNED attribution
            signed_attrs[prop_i][node_i] = base_preds[prop_i] - masked_preds[prop_i]

    # Convert to property names
    if property_names:
        signed_attrs = {property_names[i]: signed_attrs[i]
                       for i in range(min(len(property_names), num_properties))}

    magnitude_attrs = {k: np.abs(v) for k, v in signed_attrs.items()}

    return signed_attrs, magnitude_attrs, base_preds


# =============================================================================
# ENSEMBLE PREDICTION
# =============================================================================

def get_ensemble_prediction(models, data, device, target_idx=0):
    """
    Get ensemble prediction from all models.

    Returns:
        mean_pred: Ensemble mean prediction
        std_pred: Ensemble std (uncertainty)
        cv: Coefficient of variation (for consensus check)
    """
    predictions = []

    for model in models:
        model.eval()
        batch = Batch.from_data_list([data]).to(device)

        with torch.no_grad():
            output = model(batch)
            if output.dim() > 1 and output.shape[-1] > 1:
                pred = output[0, target_idx].item()
            else:
                pred = output.item()
            predictions.append(pred)

    mean_pred = np.mean(predictions)
    std_pred = np.std(predictions)

    # Coefficient of variation (handle zero mean)
    cv = std_pred / abs(mean_pred) if abs(mean_pred) > 1e-8 else std_pred

    return mean_pred, std_pred, cv


def get_ensemble_prediction_all_properties(models, data, device, property_names):
    """Get ensemble predictions for all properties."""
    all_predictions = {prop: [] for prop in property_names}

    for model in models:
        model.eval()
        batch = Batch.from_data_list([data]).to(device)

        with torch.no_grad():
            output = model(batch)
            if output.dim() == 1:
                output = output.unsqueeze(0)
            preds = output[0].cpu().numpy()

            for i, prop in enumerate(property_names):
                if i < len(preds):
                    all_predictions[prop].append(preds[i])

    results = {}
    for prop in property_names:
        preds = all_predictions[prop]
        mean_pred = np.mean(preds) if preds else 0.0
        std_pred = np.std(preds) if preds else 0.0
        cv = std_pred / abs(mean_pred) if abs(mean_pred) > 1e-8 else std_pred

        results[prop] = {
            'mean_pred': mean_pred,
            'std_pred': std_pred,
            'cv': cv,
        }

    return results


# =============================================================================
# SCENARIO A CLASSIFICATION FOR REGRESSION
# =============================================================================

def check_xai_agreement_regression(signed_attrs, ensemble_mean_pred, property_mean):
    """
    Check XAI agreement for regression task using DUAL CRITERIA.

    Adapted from classification framework where agreement was checked via:
      - Criterion 1: ≥70% of ALL fragments align with prediction direction
      - Criterion 2: Mean attribution has expected sign (with magnitude ≥0.1 for classification)

    For regression:
      - Direction logic:
        * If prediction > property_mean (high value): expect POSITIVE attributions
        * If prediction < property_mean (low value): expect NEGATIVE attributions

      - DUAL CRITERIA (EITHER satisfies):
        * Criterion 1: ≥70% of ALL node attributions have expected direction
        * Criterion 2: Mean signed attribution has expected direction

    Args:
        signed_attrs: Signed attribution array (n_nodes,)
        ensemble_mean_pred: Ensemble mean prediction for this sample
        property_mean: Mean of this property across dataset

    Returns:
        agreement_ratio: Fraction of ALL nodes with expected direction (Criterion 1)
        mean_attr: Mean signed attribution (Criterion 2)
        is_agreed: True if EITHER criterion satisfied
        criterion_used: Which criterion was satisfied ('ratio', 'mean', 'both', or 'none')
    """
    n_nodes = len(signed_attrs)

    # Determine expected direction
    if ensemble_mean_pred > property_mean:
        # High prediction → expect positive attributions
        expected_positive = True
    else:
        # Low prediction → expect negative attributions
        expected_positive = False

    # Criterion 1: ≥70% of ALL nodes have expected direction
    if expected_positive:
        matching_count = np.sum(signed_attrs > 0)
    else:
        matching_count = np.sum(signed_attrs < 0)

    agreement_ratio = matching_count / n_nodes if n_nodes > 0 else 0.0
    criterion1_satisfied = agreement_ratio >= AGREEMENT_THRESHOLD

    # Criterion 2: Mean signed attribution has expected direction
    mean_attr = np.mean(signed_attrs)
    if expected_positive:
        criterion2_satisfied = mean_attr > 0
    else:
        criterion2_satisfied = mean_attr < 0

    # DUAL CRITERIA: Either satisfies
    is_agreed = criterion1_satisfied or criterion2_satisfied

    # Track which criterion was used
    if criterion1_satisfied and criterion2_satisfied:
        criterion_used = 'both'
    elif criterion1_satisfied:
        criterion_used = 'ratio'
    elif criterion2_satisfied:
        criterion_used = 'mean'
    else:
        criterion_used = 'none'

    return agreement_ratio, mean_attr, is_agreed, criterion_used


def classify_scenario_regression(cv, is_agreed):
    """
    Classify prediction into decision scenario for regression.

    Uses DUAL CRITERIA for XAI agreement (is_agreed is True if EITHER satisfied):
      - Criterion 1: ≥70% of ALL node attributions have expected direction
      - Criterion 2: Mean signed attribution has expected direction

    Scenarios:
        A: HIGH consensus + HIGH XAI agreement (TRUSTWORTHY)
           - CV < 10% (models agree on value)
           - Dual criteria satisfied (either criterion)

        B: HIGH consensus + LOW XAI agreement (OVERCONFIDENT)
           - Models agree, but explanation doesn't make sense
           - Trust prediction with caution, validate mechanism

        C: LOW consensus + HIGH XAI agreement (UNDERCONFIDENT)
           - Models disagree, but explanation is consistent
           - Investigate uncertainty, trust mechanism insights

        D: LOW consensus + LOW XAI agreement (UNRELIABLE)
           - Models disagree AND explanation is inconsistent
           - Full experimental validation required

    Args:
        cv: Coefficient of variation from ensemble
        is_agreed: Boolean from dual criteria check (True if either criterion satisfied)

    Returns:
        scenario: 'A', 'B', 'C', or 'D'
        description: Human-readable description
    """
    high_consensus = cv < CV_THRESHOLD

    if high_consensus and is_agreed:
        return 'A', 'HIGH consensus + HIGH XAI agreement (Trustworthy)'
    elif high_consensus and not is_agreed:
        return 'B', 'HIGH consensus + LOW XAI agreement (Overconfident)'
    elif not high_consensus and is_agreed:
        return 'C', 'LOW consensus + HIGH XAI agreement (Underconfident)'
    else:
        return 'D', 'LOW consensus + LOW XAI agreement (Unreliable)'


# =============================================================================
# XAI ANALYZER CLASS
# =============================================================================

class XAIAnalyzer:
    """
    XAI Analyzer using substructure masking with proper Scenario A for regression.

    Compute efficient:
      - Uses ALL models for ensemble prediction
      - Uses ONLY best model for XAI attribution
    """

    def __init__(self, models, best_model, config, device='cpu'):
        self.models = models  # All models for ensemble prediction
        self.best_model = best_model  # Best model for XAI
        self.config = config
        self.device = device

        # Property means for agreement check
        self.property_means = {
            prop: TMC_PROPERTY_STATS.get(prop, {}).get('mean', 0.0)
            for prop in config.property_names
        }

    def analyze_graph(self, data, target_idx=0, target_property=None):
        """
        Analyze a single graph with XAI.

        Returns:
            dict with prediction, uncertainty, attributions, scenario
        """
        if target_property is None:
            target_property = self.config.property_names[target_idx]

        # Step 1: Ensemble prediction (all models)
        mean_pred, std_pred, cv = get_ensemble_prediction(
            self.models, data, self.device, target_idx
        )

        # Step 2: XAI attribution (best model only - saves compute)
        signed_attrs, magnitude_attrs, _ = substructure_masking(
            self.best_model, data, self.device, target_idx
        )

        # Step 3: Check XAI agreement using DUAL CRITERIA
        property_mean = self.property_means.get(target_property, 0.0)
        agreement_ratio, mean_attr, is_agreed, criterion_used = check_xai_agreement_regression(
            signed_attrs, mean_pred, property_mean
        )

        # Step 4: Classify scenario using is_agreed from dual criteria
        scenario, scenario_desc = classify_scenario_regression(cv, is_agreed)

        # Get top-k nodes for interpretability
        top_k_indices = np.argsort(magnitude_attrs)[-TOP_K_NODES:][::-1]

        return {
            'prediction': float(mean_pred),
            'uncertainty': float(std_pred),
            'cv': float(cv),
            'agreement_ratio': float(agreement_ratio),
            'mean_attr': float(mean_attr),
            'is_agreed': is_agreed,
            'criterion_used': criterion_used,
            'scenario': scenario,
            'scenario_description': scenario_desc,
            'target_property': target_property,
            'n_nodes': len(signed_attrs),
            'top_k_node_indices': top_k_indices.tolist(),
            'top_k_signed_attrs': signed_attrs[top_k_indices].tolist(),
            'top_k_magnitudes': magnitude_attrs[top_k_indices].tolist(),
            'all_signed_attrs': signed_attrs.tolist(),
        }

    def analyze_graph_all_properties(self, data):
        """Analyze all properties for a single graph."""
        n_nodes = data.x.shape[0]

        # Step 1: Ensemble predictions for all properties (all models)
        ensemble_results = get_ensemble_prediction_all_properties(
            self.models, data, self.device, self.config.property_names
        )

        # Step 2: XAI attributions for all properties (best model only)
        signed_attrs, magnitude_attrs, _ = substructure_masking_all_properties(
            self.best_model, data, self.device, self.config.property_names
        )

        # Step 3: Check agreement and classify for each property using DUAL CRITERIA
        results = {}
        for prop in self.config.property_names:
            mean_pred = ensemble_results[prop]['mean_pred']
            std_pred = ensemble_results[prop]['std_pred']
            cv = ensemble_results[prop]['cv']

            prop_mean = self.property_means.get(prop, 0.0)
            agreement_ratio, mean_attr, is_agreed, criterion_used = check_xai_agreement_regression(
                signed_attrs[prop], mean_pred, prop_mean
            )

            scenario, scenario_desc = classify_scenario_regression(cv, is_agreed)

            top_k_indices = np.argsort(magnitude_attrs[prop])[-TOP_K_NODES:][::-1]

            results[prop] = {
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
            'properties': results,
        }

    def analyze_batch(self, graphs, meta_df=None, output_dir=None,
                     target_property=None, all_properties=False):
        """Analyze multiple graphs."""
        logger.info(f"\n{'='*60}")
        logger.info("SUBSTRUCTURE MASKING XAI ANALYSIS")
        logger.info(f"{'='*60}")
        logger.info(f"Structures to analyze: {len(graphs)}")
        logger.info(f"Using {len(self.models)} models for ensemble prediction")
        logger.info(f"Using BEST model only for XAI attribution (compute efficient)")
        logger.info(f"Scenario A threshold: CV < {CV_THRESHOLD*100:.0f}% AND agreement >= {AGREEMENT_THRESHOLD*100:.0f}%")

        results = []
        scenario_counts = defaultdict(lambda: defaultdict(int))
        errors = []

        for i, data in enumerate(tqdm(graphs, desc="XAI Analysis")):
            try:
                if all_properties:
                    result = self.analyze_graph_all_properties(data)

                    if meta_df is not None and i < len(meta_df):
                        result['CSD_code'] = meta_df.iloc[i].get('CSD_code', f'graph_{i}')
                    else:
                        result['CSD_code'] = f'graph_{i}'

                    for prop in self.config.property_names:
                        scenario_counts[prop][result['properties'][prop]['scenario']] += 1
                else:
                    target_idx = 0
                    prop_name = target_property or self.config.primary_property
                    if prop_name in self.config.property_names:
                        target_idx = self.config.property_names.index(prop_name)

                    result = self.analyze_graph(data, target_idx, prop_name)

                    if meta_df is not None and i < len(meta_df):
                        result['CSD_code'] = meta_df.iloc[i].get('CSD_code', f'graph_{i}')
                    else:
                        result['CSD_code'] = f'graph_{i}'

                    scenario_counts[prop_name][result['scenario']] += 1

                results.append(result)

            except Exception as e:
                errors.append((i, str(e)))

        logger.info(f"\nSuccessfully analyzed: {len(results)}")
        if errors:
            logger.info(f"Errors: {len(errors)}")
            for idx, err in errors[:5]:
                logger.info(f"  Graph {idx}: {err}")

        # Print summary
        self._print_summary(results, scenario_counts, all_properties, target_property)

        # Save results
        if output_dir:
            self._save_results(results, scenario_counts, output_dir, all_properties, target_property)

        return results

    def _print_summary(self, results, scenario_counts, all_properties, target_property):
        """Print analysis summary."""
        logger.info(f"\n{'='*60}")
        logger.info("SCENARIO DISTRIBUTION")
        logger.info(f"{'='*60}")

        scenario_descriptions = {
            'A': 'Trustworthy (HIGH consensus + HIGH XAI agreement)',
            'B': 'Overconfident (HIGH consensus + LOW XAI agreement)',
            'C': 'Underconfident (LOW consensus + HIGH XAI agreement)',
            'D': 'Unreliable (LOW consensus + LOW XAI agreement)',
        }

        if all_properties:
            for prop in self.config.property_names:
                counts = scenario_counts[prop]
                total = sum(counts.values())
                if total > 0:
                    logger.info(f"\n{prop}:")
                    for s in ['A', 'B', 'C', 'D']:
                        pct = counts[s] / total * 100
                        logger.info(f"  {s}: {counts[s]:4d} ({pct:5.1f}%) - {scenario_descriptions[s]}")
        else:
            prop = target_property or self.config.primary_property
            counts = scenario_counts[prop]
            total = sum(counts.values())
            logger.info(f"\n{prop}:")
            for s in ['A', 'B', 'C', 'D']:
                count = counts[s]
                pct = count / total * 100 if total > 0 else 0
                logger.info(f"  {s}: {count:4d} ({pct:5.1f}%) - {scenario_descriptions[s]}")

    def _save_results(self, results, scenario_counts, output_dir, all_properties, target_property):
        """Save analysis results to files."""
        os.makedirs(output_dir, exist_ok=True)

        if all_properties:
            for prop in self.config.property_names:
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

            # Save attributions (includes dual criteria fields)
            attr_data = []
            for r in results:
                entry = {'CSD_code': r['CSD_code']}
                for prop in self.config.property_names:
                    entry[f'{prop}_scenario'] = r['properties'][prop]['scenario']
                    entry[f'{prop}_agreement'] = r['properties'][prop]['agreement_ratio']
                    entry[f'{prop}_mean_attr'] = r['properties'][prop]['mean_attr']
                    entry[f'{prop}_criterion'] = r['properties'][prop]['criterion_used']
                    entry[f'{prop}_top5'] = r['properties'][prop]['top_k_node_indices']
                attr_data.append(entry)

            with open(os.path.join(output_dir, 'xai_attributions.json'), 'w') as f:
                json.dump(attr_data, f, indent=2)

            # Summary (includes dual criteria info)
            summary = {
                'n_samples': len(results),
                'cv_threshold': CV_THRESHOLD,
                'agreement_threshold': AGREEMENT_THRESHOLD,
                'top_k_for_display': TOP_K_NODES,
                'dual_criteria': {
                    'criterion_1': '≥70% of ALL node attributions have expected direction',
                    'criterion_2': 'Mean signed attribution has expected direction',
                    'logic': 'EITHER criterion satisfies agreement',
                },
                'scenario_distribution': {prop: dict(counts) for prop, counts in scenario_counts.items()},
            }
            with open(os.path.join(output_dir, 'xai_summary.json'), 'w') as f:
                json.dump(summary, f, indent=2)

        else:
            prop = target_property or self.config.primary_property

            df = pd.DataFrame([{
                'CSD_code': r['CSD_code'],
                'prediction': r['prediction'],
                'uncertainty': r['uncertainty'],
                'cv': r['cv'],
                'agreement_ratio': r['agreement_ratio'],
                'mean_attr': r['mean_attr'],
                'is_agreed': r['is_agreed'],
                'criterion_used': r['criterion_used'],
                'scenario': r['scenario'],
                'n_nodes': r['n_nodes'],
            } for r in results])

            df.to_csv(os.path.join(output_dir, f'xai_results_{prop}.csv'), index=False)

            with open(os.path.join(output_dir, f'xai_attributions_{prop}.json'), 'w') as f:
                json.dump([{
                    'CSD_code': r['CSD_code'],
                    'scenario': r['scenario'],
                    'agreement_ratio': r['agreement_ratio'],
                    'mean_attr': r['mean_attr'],
                    'criterion_used': r['criterion_used'],
                    'top_k_node_indices': r['top_k_node_indices'],
                    'top_k_signed_attrs': r['top_k_signed_attrs'],
                } for r in results], f, indent=2)

        logger.info(f"\nResults saved to: {output_dir}")


# =============================================================================
# MAIN FUNCTION
# =============================================================================

def run_xai_analysis(config, top_k=5, all_properties=True, target_property=None,
                     full_dataset=False):
    """
    Run XAI analysis with substructure masking.

    Args:
        config: Configuration object
        top_k: Number of models for ensemble
        all_properties: Analyze all 7 properties (vs single property)
        target_property: Specific property to analyze (if not all)
        full_dataset: If True, analyze ALL data (train+val+test) for fragment extraction
                      If False (default), analyze only test set
    """

    graphs_path = os.path.join(config.output_dir, f"{config.task_name}_graphs.pt")
    meta_path = os.path.join(config.output_dir, f"{config.task_name}_meta.csv")
    checkpoints_dir = os.path.join(config.output_dir, 'cv_results', 'checkpoints')

    graphs, meta_df = load_dataset(graphs_path, meta_path, config.property_names)
    train_graphs, val_graphs, test_graphs = get_data_splits(graphs, meta_df)

    node_feature_dim = graphs[0].x.shape[1]
    logger.info(f"Auto-detected node feature dimension: {node_feature_dim}")
    logger.info(f"Properties: {config.property_names}")

    if full_dataset:
        # Use ALL graphs for fragment library construction (Stage 2)
        analysis_graphs = graphs
        analysis_meta = meta_df.reset_index(drop=True)
        logger.info(f"FULL DATASET MODE: Analyzing ALL {len(analysis_graphs)} graphs (train+val+test)")
        logger.info(f"  - Train: {len(train_graphs)}, Val: {len(val_graphs)}, Test: {len(test_graphs)}")
    else:
        # Default: only test set
        analysis_graphs = test_graphs if len(test_graphs) > 0 else graphs[:500]
        test_mask = meta_df['group'] == 'test'
        analysis_meta = meta_df[test_mask].reset_index(drop=True) if len(test_graphs) > 0 else meta_df.iloc[:500]
        logger.info(f"TEST SET MODE: Analyzing {len(analysis_graphs)} test graphs")

    hp_path = os.path.join(config.output_dir, 'best_hyperparameters.json')
    hp = json.load(open(hp_path)) if os.path.exists(hp_path) else {}

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    # Load models: all for ensemble, best for XAI
    models, best_model = load_ensemble_models(
        checkpoints_dir, config, hp, device, node_feature_dim, top_k
    )

    # Create analyzer
    analyzer = XAIAnalyzer(models, best_model, config, device)

    # Output directory
    xai_dir = os.path.join(config.output_dir, 'xai_results')

    # Run analysis
    results = analyzer.analyze_batch(
        analysis_graphs,
        analysis_meta,
        output_dir=xai_dir,
        all_properties=all_properties,
        target_property=target_property,
    )

    return results


def main():
    parser = argparse.ArgumentParser(description='XAI analysis for RGCN_Metal (Substructure Masking)')
    parser.add_argument('--mode', type=str, default='mtl', choices=['mtl', 'single'],
                        help='mtl: 7 properties, single: HL_Gap only')
    parser.add_argument('--top_k', type=int, default=5,
                        help='Number of models for ensemble prediction')
    parser.add_argument('--target_property', type=str, default=None,
                        help='Analyze specific property (default: all)')
    parser.add_argument('--all_properties', action='store_true', default=True,
                        help='Analyze all properties')
    parser.add_argument('--full_dataset', action='store_true', default=False,
                        help='Analyze ALL data (train+val+test) for fragment extraction. '
                             'Default: test set only.')
    parser.add_argument('--output_dir', type=str, default=None)
    args = parser.parse_args()

    config = get_config(mode=args.mode)

    if args.output_dir:
        config.output_dir = args.output_dir

    logger.info(f"=" * 60)
    logger.info(f"RGCN_Metal XAI Analysis (Substructure Masking)")
    logger.info(f"=" * 60)
    logger.info(f"Mode: {args.mode.upper()}")
    logger.info(f"Properties: {config.property_names}")
    logger.info(f"Ensemble size: {args.top_k}")
    logger.info(f"Full dataset: {args.full_dataset}")
    logger.info(f"Start: {datetime.now()}")

    run_xai_analysis(
        config, args.top_k,
        all_properties=args.all_properties or args.target_property is None,
        target_property=args.target_property,
        full_dataset=args.full_dataset,
    )

    logger.info(f"End: {datetime.now()}")


if __name__ == '__main__':
    main()
