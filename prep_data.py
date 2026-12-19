"""
prep_data.py - Build Graphs from Preprocessed tmQM Data

Reads cleaned tmc_properties.csv or tmc_properties_with_geometry.csv
and builds metal-aware molecular graphs for RGCN_Metal training.

Supports both single-task (HL_Gap) and multi-task (7 properties) modes.

Usage:
    python prep_data.py --mode mtl --force_rebuild
    python prep_data.py --mode single --force_rebuild

Input:
    Single mode: data/tmc_properties.csv
    MTL mode: data/tmc_properties_with_geometry.csv

Output:
    output/tmqm_hl_gap_graphs.pt (single) or output/tmqm_mtl_graphs.pt (MTL)
    output/tmqm_hl_gap_meta.csv or output/tmqm_mtl_meta.csv

Reference: DOI: 10.1021/acs.jcim.0c01041
"""

import os
import argparse
import pandas as pd
import numpy as np
import torch
import logging
import json
from datetime import datetime
from collections import defaultdict

from config import Configuration, get_config
from build_data import construct_tmc_graph, extract_metal_from_smiles

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)


def convert_to_native(obj):
    """Convert numpy types to native Python types for JSON serialization."""
    if isinstance(obj, dict):
        return {convert_to_native(k): convert_to_native(v) for k, v in obj.items()}
    elif isinstance(obj, list):
        return [convert_to_native(i) for i in obj]
    elif isinstance(obj, (np.integer, np.int64, np.int32)):
        return int(obj)
    elif isinstance(obj, (np.floating, np.float64, np.float32)):
        return float(obj)
    elif isinstance(obj, np.ndarray):
        return obj.tolist()
    elif isinstance(obj, np.bool_):
        return bool(obj)
    return obj


def load_preprocessed_data(filepath: str, property_names: list = None) -> pd.DataFrame:
    """
    Load preprocessed tmc_properties.csv or tmc_properties_with_geometry.csv.

    Args:
        filepath: Path to preprocessed CSV
        property_names: List of required property columns

    Returns:
        DataFrame with clean TMC data
    """
    logger.info(f"Loading preprocessed data from {filepath}")

    df = pd.read_csv(filepath)

    logger.info(f"Loaded {len(df)} complexes")
    logger.info(f"Columns: {list(df.columns)}")

    # Verify required base columns
    required_cols = ['csd_code', 'smiles', 'metal_type', 'group']
    missing = [c for c in required_cols if c not in df.columns]
    if missing:
        raise ValueError(f"Missing required columns: {missing}")

    # Verify property columns
    if property_names:
        missing_props = [p for p in property_names if p not in df.columns]
        if missing_props:
            logger.warning(f"Missing property columns: {missing_props}")
            logger.warning("These properties will have NaN values in graphs")

        # Log property availability
        for prop in property_names:
            if prop in df.columns:
                valid_count = df[prop].notna().sum()
                logger.info(f"  {prop}: {valid_count}/{len(df)} ({valid_count/len(df)*100:.1f}%)")

    # Log split distribution
    logger.info(f"Split distribution:")
    for group, count in df['group'].value_counts().items():
        logger.info(f"  {group}: {count} ({count/len(df)*100:.1f}%)")

    # Log context feature coverage
    context_features = ['q', 'S', 'mnd']
    logger.info(f"Context features (for metal node):")
    for feat in context_features:
        if feat in df.columns:
            valid_count = df[feat].notna().sum()
            logger.info(f"  {feat}: {valid_count}/{len(df)} ({valid_count/len(df)*100:.1f}%)")
        else:
            logger.warning(f"  {feat}: NOT AVAILABLE - run preprocess_tmqm_full.py to extract")

    return df


def build_graphs(df: pd.DataFrame, config: Configuration) -> tuple:
    """
    Build molecular graphs for all complexes.

    Args:
        df: DataFrame with smiles and metal_type
        config: Configuration

    Returns:
        Tuple of (graphs list, metadata list, failed list, stats)
    """
    logger.info(f"Building graphs for {len(df)} complexes...")

    graphs = []
    meta_records = []
    failed_records = []

    metal_success = defaultdict(int)
    metal_failure = defaultdict(int)
    error_types = defaultdict(int)

    for i, (idx, row) in enumerate(df.iterrows()):
        csd_code = row['csd_code']
        smiles = row['smiles']
        metal_type = row['metal_type']
        group = row.get('group', 'training')

        # Extract context features (q, S, mnd) if available
        q = row.get('q', None)
        S = row.get('S', None)
        mnd = row.get('mnd', None)

        # Convert to int if not NaN
        if q is not None and pd.notna(q):
            q = int(q)
        else:
            q = None
        if S is not None and pd.notna(S):
            S = int(S)
        else:
            S = None
        if mnd is not None and pd.notna(mnd):
            mnd = int(mnd)
        else:
            mnd = None

        try:
            # Construct graph with context features
            graph = construct_tmc_graph(smiles, metal_type, q=q, S=S, mnd=mnd)

            # Add labels
            labels = []
            for prop in config.property_names:
                if prop in row and pd.notna(row[prop]):
                    labels.append(float(row[prop]))
                else:
                    labels.append(float('nan'))
            graph.y = torch.tensor(labels, dtype=torch.float32)

            graphs.append(graph)

            meta_record = {
                'csd_code': csd_code,
                'smiles': smiles,
                'metal_type': metal_type,
                'group': group,
                'num_atoms': graph.num_atoms,
                'num_coord_sites': graph.num_coordination_sites,
                # Context features
                'q': q if q is not None else np.nan,
                'S': S if S is not None else np.nan,
                'mnd': mnd if mnd is not None else np.nan,
            }

            # Add property values
            for prop in config.property_names:
                if prop in row and pd.notna(row[prop]):
                    meta_record[prop] = float(row[prop])

            meta_records.append(meta_record)
            metal_success[metal_type] += 1

            if (i + 1) % 5000 == 0:
                logger.info(f"Processed {i+1}/{len(df)}. Success: {len(graphs)}, Failed: {len(failed_records)}")

        except Exception as e:
            error_msg = str(e)
            error_type = type(e).__name__

            metal_failure[metal_type] += 1
            error_types[error_type] += 1

            failed_records.append({
                'index': idx,
                'csd_code': csd_code,
                'smiles': smiles[:100] + '...' if len(str(smiles)) > 100 else smiles,
                'metal_type': metal_type,
                'error_type': error_type,
                'error_msg': error_msg[:200] if len(error_msg) > 200 else error_msg,
            })

            if metal_failure[metal_type] <= 3:
                logger.warning(f"Failed {i} ({csd_code}): [{metal_type}] {error_type}: {error_msg[:80]}")

    logger.info(f"Graph construction complete: {len(graphs)} success, {len(failed_records)} failed")

    return graphs, meta_records, failed_records, metal_success, metal_failure, error_types


def prepare_data(config: Configuration, force_rebuild: bool = False) -> bool:
    """
    Main data preparation pipeline.

    Args:
        config: Configuration object
        force_rebuild: Force rebuild even if files exist

    Returns:
        True if successful
    """
    output_graphs = os.path.join(config.output_dir, f"{config.task_name}_graphs.pt")
    output_meta = os.path.join(config.output_dir, f"{config.task_name}_meta.csv")

    # Check if files exist
    if os.path.exists(output_graphs) and os.path.exists(output_meta) and not force_rebuild:
        logger.info(f"Dataset already exists at {output_graphs}")
        logger.info("Use --force_rebuild to rebuild")
        return True

    # Load preprocessed data
    df = load_preprocessed_data(config.origin_data_path, config.property_names)

    # Build graphs
    graphs, meta_records, failed_records, metal_success, metal_failure, error_types = build_graphs(df, config)

    # Save outputs
    os.makedirs(config.output_dir, exist_ok=True)

    torch.save(graphs, output_graphs)
    logger.info(f"Saved {len(graphs)} graphs to {output_graphs}")

    meta_df = pd.DataFrame(meta_records)
    meta_df.to_csv(output_meta, index=False)
    logger.info(f"Saved metadata to {output_meta}")

    # Save failed records
    if failed_records:
        failed_df = pd.DataFrame(failed_records)
        failed_path = os.path.join(config.output_dir, f"{config.task_name}_failed.csv")
        failed_df.to_csv(failed_path, index=False)
        logger.info(f"Saved {len(failed_records)} failed records to {failed_path}")

    # ==========================================================================
    # ANALYSIS REPORT
    # ==========================================================================
    logger.info("\n" + "=" * 60)
    logger.info("METAL SUCCESS/FAILURE ANALYSIS")
    logger.info("=" * 60)

    all_metals = set(metal_success.keys()) | set(metal_failure.keys())
    metal_analysis = []

    for metal in sorted(all_metals, key=lambda m: -(metal_success.get(m, 0) + metal_failure.get(m, 0))):
        success = metal_success.get(metal, 0)
        failure = metal_failure.get(metal, 0)
        total = success + failure
        rate = (success / total * 100) if total > 0 else 0

        metal_analysis.append({
            'metal': metal,
            'success': success,
            'failure': failure,
            'total': total,
            'success_rate': rate
        })

        if total >= 100:  # Only print significant metals
            logger.info(f"  {metal}: {success}/{total} ({rate:.1f}%)")

    # Save analysis
    analysis_path = os.path.join(config.output_dir, f"{config.task_name}_metal_analysis.csv")
    pd.DataFrame(metal_analysis).to_csv(analysis_path, index=False)

    logger.info("\n" + "=" * 60)
    logger.info("ERROR TYPES")
    logger.info("=" * 60)

    for error_type, count in sorted(error_types.items(), key=lambda x: -x[1]):
        logger.info(f"  {error_type}: {count}")

    # ==========================================================================
    # FINAL SUMMARY
    # ==========================================================================
    logger.info("\n" + "=" * 60)
    logger.info("DATASET SUMMARY")
    logger.info("=" * 60)
    logger.info(f"Total complexes processed: {len(df)}")
    logger.info(f"Successful graphs: {len(graphs)}")
    logger.info(f"Failed: {len(failed_records)}")
    logger.info(f"Success rate: {len(graphs)/len(df)*100:.1f}%")
    logger.info(f"Average atoms per graph: {meta_df['num_atoms'].mean():.1f}")
    logger.info(f"Average coord sites per graph: {meta_df['num_coord_sites'].mean():.1f}")
    logger.info(f"\nSplit distribution: {meta_df['group'].value_counts().to_dict()}")
    logger.info(f"Metal distribution (top 10): {meta_df['metal_type'].value_counts().head(10).to_dict()}")

    # Property statistics
    logger.info("\nProperty statistics:")
    for prop in config.property_names:
        if prop in meta_df.columns:
            logger.info(f"  {prop}: mean={meta_df[prop].mean():.4f} Ha, std={meta_df[prop].std():.4f} Ha")

    # Context feature statistics
    logger.info("\nContext feature coverage:")
    context_stats = {}
    for feat in ['q', 'S', 'mnd']:
        if feat in meta_df.columns:
            valid = meta_df[feat].notna().sum()
            logger.info(f"  {feat}: {valid}/{len(meta_df)} ({valid/len(meta_df)*100:.1f}%)")
            if valid > 0:
                context_stats[feat] = {
                    'coverage': valid,
                    'distribution': meta_df[feat].dropna().astype(int).value_counts().head(10).to_dict()
                }

    # Save comprehensive report
    report = {
        'timestamp': datetime.now().isoformat(),
        'input_file': config.origin_data_path,
        'total_complexes': len(df),
        'successful': len(graphs),
        'failed': len(failed_records),
        'success_rate': len(graphs) / len(df) * 100,
        'splits': meta_df['group'].value_counts().to_dict(),
        'metal_distribution': meta_df['metal_type'].value_counts().head(20).to_dict(),
        'error_types': dict(error_types),
        'context_features': context_stats,
    }

    report_path = os.path.join(config.output_dir, f"{config.task_name}_prep_report.json")
    with open(report_path, 'w') as f:
        json.dump(convert_to_native(report), f, indent=2)
    logger.info(f"\nSaved report to {report_path}")

    return True


def main():
    parser = argparse.ArgumentParser(description='Build graphs from preprocessed tmQM data')
    parser.add_argument('--mode', type=str, default='mtl', choices=['mtl', 'single'],
                        help='mtl: 7 properties, single: HL_Gap only')
    parser.add_argument('--dataset_path', type=str, default=None,
                        help='Path to preprocessed CSV (overrides mode default)')
    parser.add_argument('--output_dir', type=str, default=None,
                        help='Output directory')
    parser.add_argument('--force_rebuild', action='store_true',
                        help='Force rebuild even if files exist')
    args = parser.parse_args()

    config = get_config(mode=args.mode)

    # Override dataset path if specified
    if args.dataset_path:
        config.origin_data_path = args.dataset_path

    if args.output_dir:
        config.output_dir = args.output_dir

    logger.info(f"=" * 60)
    logger.info("tmQM GRAPH BUILDING")
    logger.info(f"=" * 60)
    logger.info(f"Mode: {args.mode.upper()}")
    logger.info(f"Start time: {datetime.now()}")
    logger.info(f"Input: {config.origin_data_path}")
    logger.info(f"Output: {config.output_dir}")
    logger.info(f"Properties ({len(config.property_names)}): {config.property_names}")

    success = prepare_data(config, args.force_rebuild)

    if success:
        logger.info("\n" + "=" * 60)
        logger.info("Graph building complete!")
        logger.info(f"Next step: python hyper.py --mode {args.mode}")
        logger.info("=" * 60)
    else:
        logger.error("Graph building failed!")

    logger.info(f"End time: {datetime.now()}")


if __name__ == '__main__':
    main()
