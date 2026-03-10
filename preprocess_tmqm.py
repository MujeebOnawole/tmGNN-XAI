#!/usr/bin/env python3
"""
preprocess_tmqm.py - Preprocess tmQM Dataset for RGCN_Metal

Creates clean input data for metal-augmented RGCN training on transition metal complexes.
Extracts metal types from SMILES, validates molecules, and creates stratified splits.

Reference: DOI: 10.1021/acs.jcim.0c01041 (tmQM dataset)

Usage:
    python preprocess_tmqm.py --input_path tmQM_y.csv
"""

import os
import re
import json
import argparse
import numpy as np
import pandas as pd
from collections import defaultdict
from typing import Dict, List, Tuple, Optional
from tqdm import tqdm
import logging

from rdkit import Chem
from rdkit.Chem import AllChem, Descriptors

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

# =============================================================================
# METAL DEFINITIONS
# =============================================================================

# All metals that can appear in tmQM
VALID_METALS = {
    # 3d transition metals
    'Sc', 'Ti', 'V', 'Cr', 'Mn', 'Fe', 'Co', 'Ni', 'Cu', 'Zn',
    # 4d transition metals
    'Y', 'Zr', 'Nb', 'Mo', 'Tc', 'Ru', 'Rh', 'Pd', 'Ag', 'Cd',
    # 5d transition metals
    'Hf', 'Ta', 'W', 'Re', 'Os', 'Ir', 'Pt', 'Au', 'Hg',
    # Lanthanides
    'La', 'Ce', 'Pr', 'Nd', 'Sm', 'Eu', 'Gd', 'Tb', 'Dy', 'Ho', 'Er', 'Tm', 'Yb', 'Lu',
    # Actinides
    'Th', 'U',
    # Main group metals (sometimes coordinated)
    'Al', 'Ga', 'In', 'Sn', 'Pb', 'Bi', 'Mg', 'Ca', 'Sr', 'Ba',
}

# Non-metals
NON_METALS = {'C', 'N', 'O', 'S', 'P', 'B', 'Si', 'F', 'Cl', 'Br', 'I', 'H'}


# =============================================================================
# METAL EXTRACTION FROM SMILES
# =============================================================================

def extract_metal_from_smiles(smiles: str) -> Optional[str]:
    """
    Extract metal type from tmQM SMILES string.

    tmQM SMILES contain metals in brackets like [Fe+2], [Ru], [Pt+4], etc.

    Args:
        smiles: SMILES string containing metal

    Returns:
        Metal symbol or None if not found
    """
    if not smiles or not isinstance(smiles, str):
        return None

    # Pattern to match metals in brackets: [Fe], [Fe+2], [Ru-], etc.
    # Captures the element symbol (1-2 letters, first uppercase)
    metal_pattern = r'\[([A-Z][a-z]?)(?:[\+\-]?\d*)?\]'

    matches = re.findall(metal_pattern, smiles)

    for match in matches:
        if match in VALID_METALS:
            return match

    # Try parsing with RDKit as fallback
    try:
        mol = Chem.MolFromSmiles(smiles)
        if mol is not None:
            for atom in mol.GetAtoms():
                symbol = atom.GetSymbol()
                if symbol in VALID_METALS:
                    return symbol
    except:
        pass

    return None


def validate_smiles(smiles: str) -> Tuple[bool, str]:
    """
    Validate that a SMILES string is parseable and contains a metal.

    Args:
        smiles: SMILES string to validate

    Returns:
        Tuple of (is_valid, reason)
    """
    if not smiles or not isinstance(smiles, str):
        return False, "empty_smiles"

    smiles = smiles.strip()

    if len(smiles) == 0:
        return False, "empty_smiles"

    # Try to parse with RDKit
    try:
        mol = Chem.MolFromSmiles(smiles)
        if mol is None:
            return False, "rdkit_parse_failed"
    except:
        return False, "rdkit_exception"

    # Check for metal
    metal = extract_metal_from_smiles(smiles)
    if metal is None:
        return False, "no_metal_found"

    # Check atom count
    num_atoms = mol.GetNumAtoms()
    if num_atoms < 2:
        return False, "too_few_atoms"

    return True, "valid"


def get_molecular_stats(smiles: str) -> Dict:
    """Get basic molecular statistics from SMILES."""
    try:
        mol = Chem.MolFromSmiles(smiles)
        if mol is None:
            return {}

        return {
            'num_atoms': mol.GetNumAtoms(),
            'num_bonds': mol.GetNumBonds(),
            'num_heavy_atoms': mol.GetNumHeavyAtoms(),
        }
    except:
        return {}


# =============================================================================
# DATA PROCESSING
# =============================================================================

def process_tmqm_csv(csv_path: str) -> pd.DataFrame:
    """
    Process tmQM_y.csv into clean DataFrame for RGCN_Metal.

    Args:
        csv_path: Path to tmQM_y.csv

    Returns:
        DataFrame with validated TMC data
    """
    logger.info(f"Loading tmQM data from: {csv_path}")

    # tmQM uses semicolon separator
    df = pd.read_csv(csv_path, sep=';')

    logger.info(f"Loaded {len(df)} total entries")
    logger.info(f"Columns: {list(df.columns)}")

    records = []
    stats = defaultdict(int)

    for idx, row in tqdm(df.iterrows(), total=len(df), desc="Processing complexes"):
        stats['total'] += 1

        csd_code = row.get('CSD_code', f'TMC_{idx}')
        smiles = row.get('SMILES', '')

        # Validate SMILES
        is_valid, reason = validate_smiles(smiles)

        if not is_valid:
            stats[f'invalid_{reason}'] += 1
            continue

        # Extract metal
        metal_type = extract_metal_from_smiles(smiles)

        if metal_type is None:
            stats['no_metal_extracted'] += 1
            continue

        # Get HL_Gap (primary target)
        hl_gap = row.get('HL_Gap', None)

        if hl_gap is None or pd.isna(hl_gap):
            stats['no_hl_gap'] += 1
            continue

        try:
            hl_gap = float(hl_gap)
        except (ValueError, TypeError):
            stats['invalid_hl_gap'] += 1
            continue

        # Get molecular stats
        mol_stats = get_molecular_stats(smiles)

        # Build record with all available properties
        record = {
            'csd_code': csd_code,
            'smiles': smiles,
            'metal_type': metal_type,
            'HL_Gap': hl_gap,
            'num_atoms': mol_stats.get('num_atoms', 0),
            'num_bonds': mol_stats.get('num_bonds', 0),
        }

        # Add other properties if available
        for prop in ['Electronic_E', 'Dispersion_E', 'Dipole_M', 'Metal_q',
                     'HOMO_Energy', 'LUMO_Energy', 'Polarizability']:
            if prop in row and pd.notna(row[prop]):
                try:
                    record[prop] = float(row[prop])
                except:
                    pass

        records.append(record)
        stats['valid'] += 1

    df_clean = pd.DataFrame(records)

    # Log statistics
    logger.info("\n" + "="*60)
    logger.info("DATA EXTRACTION STATISTICS")
    logger.info("="*60)
    for key, count in sorted(stats.items(), key=lambda x: -x[1]):
        pct = count / stats['total'] * 100 if stats['total'] > 0 else 0
        logger.info(f"  {key}: {count} ({pct:.1f}%)")

    logger.info(f"\nSuccessfully processed {len(df_clean)} complexes")

    return df_clean


def stratified_metal_split(df: pd.DataFrame,
                           train_ratio: float = 0.8,
                           val_ratio: float = 0.1,
                           test_ratio: float = 0.1,
                           seed: int = 42) -> pd.DataFrame:
    """
    Split data with metal-type stratification.

    Ensures metal type distribution is balanced across splits.
    Groups rare metals together for stratification.

    Args:
        df: DataFrame with metal_type column
        train_ratio: Training set ratio
        val_ratio: Validation set ratio
        test_ratio: Test set ratio
        seed: Random seed

    Returns:
        DataFrame with 'group' column added
    """
    np.random.seed(seed)
    df = df.copy()

    # Group rare metals for stratification
    metal_counts = df['metal_type'].value_counts()
    rare_threshold = 10
    rare_metals = metal_counts[metal_counts < rare_threshold].index.tolist()

    df['stratify_key'] = df['metal_type'].apply(
        lambda x: 'rare' if x in rare_metals else x
    )

    # Get unique stratification keys
    unique_keys = df['stratify_key'].unique().tolist()
    np.random.shuffle(unique_keys)

    # Assign groups
    df['group'] = 'training'

    for key in unique_keys:
        mask = df['stratify_key'] == key
        indices = df[mask].index.tolist()
        np.random.shuffle(indices)

        n = len(indices)
        n_train = int(n * train_ratio)
        n_val = int(n * val_ratio)

        val_indices = indices[n_train:n_train + n_val]
        test_indices = indices[n_train + n_val:]

        df.loc[val_indices, 'group'] = 'validation'
        df.loc[test_indices, 'group'] = 'test'

    df = df.drop(columns=['stratify_key'])

    return df


def main():
    parser = argparse.ArgumentParser(
        description='Preprocess tmQM data for RGCN_Metal'
    )
    parser.add_argument(
        '--input_path',
        type=str,
        default=None,
        help='Path to tmQM_y.csv'
    )
    parser.add_argument(
        '--output_dir',
        type=str,
        default=None,
        help='Output directory (default: Inorganic/data)'
    )
    parser.add_argument(
        '--train_ratio', type=float, default=0.8,
        help='Training set ratio'
    )
    parser.add_argument(
        '--val_ratio', type=float, default=0.1,
        help='Validation set ratio'
    )
    parser.add_argument(
        '--test_ratio', type=float, default=0.1,
        help='Test set ratio'
    )
    parser.add_argument(
        '--seed', type=int, default=42,
        help='Random seed'
    )

    args = parser.parse_args()

    # Set default paths
    script_dir = os.path.dirname(os.path.abspath(__file__))

    if args.input_path is None:
        args.input_path = os.path.join(script_dir, 'tmQM_y.csv')

    if args.output_dir is None:
        args.output_dir = os.path.join(script_dir, 'data')

    os.makedirs(args.output_dir, exist_ok=True)

    # Check input file exists
    if not os.path.exists(args.input_path):
        raise FileNotFoundError(f"Input file not found: {args.input_path}")

    # Process data
    logger.info("="*60)
    logger.info("tmQM DATASET PREPROCESSING")
    logger.info("="*60)
    logger.info(f"Input:  {args.input_path}")
    logger.info(f"Output: {args.output_dir}")

    df = process_tmqm_csv(args.input_path)

    # Split data
    logger.info("\nCreating train/val/test splits...")
    df = stratified_metal_split(
        df,
        train_ratio=args.train_ratio,
        val_ratio=args.val_ratio,
        test_ratio=args.test_ratio,
        seed=args.seed
    )

    # Log split statistics
    logger.info("\n" + "="*60)
    logger.info("SPLIT STATISTICS")
    logger.info("="*60)

    split_counts = df['group'].value_counts()
    for split, count in split_counts.items():
        pct = count / len(df) * 100
        logger.info(f"  {split}: {count} ({pct:.1f}%)")

    # Metal distribution
    logger.info(f"\nMetal distribution (top 15):")
    metal_counts = df['metal_type'].value_counts().head(15)
    for metal, count in metal_counts.items():
        logger.info(f"  {metal}: {count}")

    # HL_Gap statistics
    logger.info(f"\nHOMO-LUMO Gap statistics:")
    logger.info(f"  Mean: {df['HL_Gap'].mean():.3f} eV")
    logger.info(f"  Std:  {df['HL_Gap'].std():.3f} eV")
    logger.info(f"  Range: [{df['HL_Gap'].min():.3f}, {df['HL_Gap'].max():.3f}] eV")

    # Save to CSV
    output_path = os.path.join(args.output_dir, 'tmc_properties.csv')
    df.to_csv(output_path, index=False)
    logger.info(f"\nSaved clean data to: {output_path}")

    # Save summary
    summary = {
        'total_complexes': len(df),
        'train_count': int(split_counts.get('training', 0)),
        'val_count': int(split_counts.get('validation', 0)),
        'test_count': int(split_counts.get('test', 0)),
        'unique_metals': int(df['metal_type'].nunique()),
        'hl_gap_mean': float(df['HL_Gap'].mean()),
        'hl_gap_std': float(df['HL_Gap'].std()),
        'metal_distribution': df['metal_type'].value_counts().head(20).to_dict(),
    }

    summary_path = os.path.join(args.output_dir, 'preprocessing_summary.json')
    with open(summary_path, 'w') as f:
        json.dump(summary, f, indent=2)

    logger.info(f"Saved summary to: {summary_path}")

    logger.info("\n" + "="*60)
    logger.info("PREPROCESSING COMPLETE!")
    logger.info("="*60)
    logger.info(f"Output: {output_path}")
    logger.info(f"Total valid complexes: {len(df)}")
    logger.info(f"\nNext step: python prep_data.py --force_rebuild")

    return df


if __name__ == '__main__':
    main()
