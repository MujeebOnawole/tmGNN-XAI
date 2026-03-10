#!/usr/bin/env python3
"""
preprocess_tmqm_full.py - Complete Preprocessing for RGCN_Metal on tmQM Dataset

This script performs all preprocessing steps in one place:
1. Load and validate SMILES from tmQM_y.csv
2. Extract metal types from SMILES
3. Extract metal-ligand distances from XYZ files
4. Create stratified train/val/test splits
5. Output complete dataset with all 7 properties

Input files (from https://github.com/uiocompcat/tmQM):
  - raw_data/tmQM_y.csv     : Properties + SMILES
  - raw_data/tmQM_X1.xyz    : XYZ coordinates
  - raw_data/tmQM_X2.xyz    : XYZ coordinates
  - raw_data/tmQM_X3.xyz    : XYZ coordinates

Output files:
  - data/tmc_properties_with_geometry.csv : All 7 properties + context features (q, S, mnd) with splits
  - data/property_statistics.json        : Mean/std for normalization
  - data/preprocessing_summary.json      : Processing statistics

Usage:
    python preprocess_tmqm_full.py
    python preprocess_tmqm_full.py --raw_data_dir ./raw_data --output_dir ./data

Reference: DOI: 10.1021/acs.jcim.0c01041 (tmQM dataset)
"""

import os
import re
import json
import argparse
import numpy as np
import pandas as pd
from collections import defaultdict, Counter
from typing import Dict, List, Tuple, Optional
from tqdm import tqdm
import logging

from rdkit import Chem
from rdkit.Chem import AllChem, Descriptors

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)


# =============================================================================
# CONSTANTS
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

# Donor atoms for M-L distance calculation
DONOR_ATOMS = {'N', 'O', 'S', 'P', 'C', 'Cl', 'Br', 'I', 'F', 'Se', 'As', 'B', 'Si'}

# M-L bond distance cutoffs (Angstroms)
MIN_BOND_DIST = 1.5
MAX_BOND_DIST = 3.5

# Properties to extract from tmQM_y.csv
PROPERTY_COLUMNS = [
    'Electronic_E', 'Dispersion_E', 'Dipole_M', 'Metal_q',
    'HL_Gap', 'HOMO_Energy', 'LUMO_Energy', 'Polarizability'
]

# Final 7 properties for MTL (prediction targets)
FINAL_PROPERTIES = [
    'HL_Gap', 'HOMO_Energy', 'LUMO_Energy', 'Metal_q',
    'Dipole_M', 'Polarizability', 'avg_ml_dist'
]

# Context features for metal node (from XYZ headers)
CONTEXT_FEATURES = ['q', 'S', 'mnd']


# =============================================================================
# SMILES PROCESSING
# =============================================================================

def extract_metal_from_smiles(smiles: str) -> Optional[str]:
    """Extract metal type from tmQM SMILES string."""
    if not smiles or not isinstance(smiles, str):
        return None

    # Pattern to match metals in brackets: [Fe], [Fe+2], [Ru-], etc.
    metal_pattern = r'\[([A-Z][a-z]?)(?:[\+\-]?\d*)?\]'
    matches = re.findall(metal_pattern, smiles)

    for match in matches:
        if match in VALID_METALS:
            return match

    # Fallback: parse with RDKit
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
    """Validate that a SMILES string is parseable and contains a metal."""
    if not smiles or not isinstance(smiles, str):
        return False, "empty_smiles"

    smiles = smiles.strip()
    if len(smiles) == 0:
        return False, "empty_smiles"

    try:
        mol = Chem.MolFromSmiles(smiles)
        if mol is None:
            return False, "rdkit_parse_failed"
    except:
        return False, "rdkit_exception"

    metal = extract_metal_from_smiles(smiles)
    if metal is None:
        return False, "no_metal_found"

    if mol.GetNumAtoms() < 2:
        return False, "too_few_atoms"

    return True, "valid"


# =============================================================================
# XYZ PROCESSING
# =============================================================================

def parse_xyz_entry(lines: List[str]) -> Optional[Dict]:
    """
    Parse a single XYZ entry from tmQM.

    XYZ header format:
    CSD_code = WELROW | q = 0 | S = 0 | Stoichiometry = C40H36LaN2P3Se6 | MND = 8 | 2020-2024 CSD

    Extracts:
    - csd_code: CSD identifier
    - q: Total molecular charge (integer)
    - S: Spin multiplicity (integer, 2S+1 where S is total spin)
    - MND: Metal coordination number (integer)
    """
    if len(lines) < 3:
        return None

    try:
        n_atoms = int(lines[0].strip())
    except ValueError:
        return None

    # Parse metadata line
    metadata_line = lines[1].strip()
    metadata = {}

    if 'CSD_code' in metadata_line:
        parts = metadata_line.split('|')
        for part in parts:
            part = part.strip()
            if part.startswith('CSD_code'):
                metadata['csd_code'] = part.split('=')[1].strip()
            elif part.startswith('q =') or part == 'q' or ' q ' in f' {part} ':
                # Handle: "q = 0" or "q = -1" or "q = +2"
                try:
                    val = part.split('=')[1].strip()
                    metadata['q'] = int(val)
                except:
                    pass
            elif part.startswith('S =') or (part.startswith('S') and '=' in part and 'Stoichio' not in part):
                # Handle: "S = 0" or "S = 1" (but not "Stoichiometry")
                try:
                    val = part.split('=')[1].strip()
                    metadata['S'] = int(val)
                except:
                    pass
            elif part.startswith('MND'):
                try:
                    metadata['mnd'] = int(part.split('=')[1].strip())
                except:
                    pass

    if 'csd_code' not in metadata:
        return None

    # Parse coordinates
    atoms = []
    coords = []
    metal_idx = None
    metal_type = None

    for i in range(2, min(2 + n_atoms, len(lines))):
        line = lines[i].strip()
        if not line:
            continue
        parts = line.split()
        if len(parts) >= 4:
            atom = parts[0]
            try:
                x, y, z = float(parts[1]), float(parts[2]), float(parts[3])
                atoms.append(atom)
                coords.append([x, y, z])

                if atom in VALID_METALS and metal_idx is None:
                    metal_idx = len(atoms) - 1
                    metal_type = atom
            except ValueError:
                continue

    if metal_idx is None or len(coords) < 2:
        return None

    metadata['atoms'] = atoms
    metadata['coords'] = np.array(coords)
    metadata['metal_idx'] = metal_idx
    metadata['metal_type'] = metal_type

    return metadata


def compute_ml_distances(entry: Dict) -> Optional[Dict]:
    """
    Compute metal-ligand distances and extract q, S, MND for a parsed XYZ entry.

    Returns dict with:
    - csd_code: CSD identifier
    - q: Total molecular charge
    - S: Spin multiplicity (2S+1)
    - mnd: Metal coordination number from XYZ header
    - avg_ml_dist: Average M-L distance (computed)
    - min_ml_dist: Minimum M-L distance
    - max_ml_dist: Maximum M-L distance
    - coord_number: Computed coordination number
    """
    coords = entry['coords']
    metal_idx = entry['metal_idx']
    atoms = entry['atoms']
    metal_coord = coords[metal_idx]

    distances = []
    donor_distances = []

    for i, (atom, coord) in enumerate(zip(atoms, coords)):
        if i == metal_idx:
            continue

        dist = np.linalg.norm(coord - metal_coord)

        if MIN_BOND_DIST <= dist <= MAX_BOND_DIST:
            distances.append(dist)
            if atom in DONOR_ATOMS:
                donor_distances.append(dist)

    if not distances:
        return None

    bond_dists = donor_distances if donor_distances else distances

    result = {
        'csd_code': entry['csd_code'],
        'avg_ml_dist': np.mean(bond_dists),
        'min_ml_dist': np.min(bond_dists),
        'max_ml_dist': np.max(bond_dists),
        'coord_number': len(bond_dists),
    }

    # Add q, S, MND if available
    if 'q' in entry:
        result['q'] = entry['q']
    if 'S' in entry:
        result['S'] = entry['S']
    if 'mnd' in entry:
        result['mnd'] = entry['mnd']

    return result


def parse_xyz_file(filepath: str) -> List[Dict]:
    """Parse all entries from a tmQM XYZ file."""
    logger.info(f"Parsing {os.path.basename(filepath)}...")

    results = []

    with open(filepath, 'r') as f:
        lines = f.readlines()

    i = 0
    pbar = tqdm(total=len(lines), desc=f"  {os.path.basename(filepath)}", leave=False)

    while i < len(lines):
        try:
            n_atoms = int(lines[i].strip())
        except (ValueError, IndexError):
            i += 1
            pbar.update(1)
            continue

        entry_lines = lines[i:i + n_atoms + 2]
        entry = parse_xyz_entry(entry_lines)

        if entry:
            ml_data = compute_ml_distances(entry)
            if ml_data:
                results.append(ml_data)

        i += n_atoms + 2
        pbar.update(n_atoms + 2)

    pbar.close()

    return results


def extract_all_ml_distances(raw_data_dir: str) -> pd.DataFrame:
    """Extract M-L distances from all XYZ files."""
    xyz_files = [
        os.path.join(raw_data_dir, 'tmQM_X1.xyz'),
        os.path.join(raw_data_dir, 'tmQM_X2.xyz'),
        os.path.join(raw_data_dir, 'tmQM_X3.xyz'),
    ]

    all_results = []
    for xyz_file in xyz_files:
        if os.path.exists(xyz_file):
            results = parse_xyz_file(xyz_file)
            all_results.extend(results)
            logger.info(f"    Extracted {len(results)} entries")
        else:
            logger.warning(f"  File not found: {xyz_file}")

    return pd.DataFrame(all_results)


# =============================================================================
# DATA SPLITTING
# =============================================================================

def stratified_metal_split(df: pd.DataFrame,
                           train_ratio: float = 0.8,
                           val_ratio: float = 0.1,
                           test_ratio: float = 0.1,
                           seed: int = 42) -> pd.DataFrame:
    """Split data with metal-type stratification."""
    np.random.seed(seed)
    df = df.copy()

    # Group rare metals
    metal_counts = df['metal_type'].value_counts()
    rare_threshold = 10
    rare_metals = metal_counts[metal_counts < rare_threshold].index.tolist()

    df['stratify_key'] = df['metal_type'].apply(
        lambda x: 'rare' if x in rare_metals else x
    )

    df['group'] = 'training'

    for key in df['stratify_key'].unique():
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


# =============================================================================
# MAIN PROCESSING
# =============================================================================

def process_tmqm_csv(csv_path: str) -> pd.DataFrame:
    """Process tmQM_y.csv into clean DataFrame."""
    logger.info(f"Loading tmQM data from: {csv_path}")

    df = pd.read_csv(csv_path, sep=';')
    logger.info(f"  Loaded {len(df)} total entries")

    records = []
    stats = defaultdict(int)

    for idx, row in tqdm(df.iterrows(), total=len(df), desc="  Validating SMILES"):
        stats['total'] += 1

        csd_code = row.get('CSD_code', f'TMC_{idx}')
        smiles = row.get('SMILES', '')

        is_valid, reason = validate_smiles(smiles)

        if not is_valid:
            stats[f'invalid_{reason}'] += 1
            continue

        metal_type = extract_metal_from_smiles(smiles)
        if metal_type is None:
            stats['no_metal_extracted'] += 1
            continue

        hl_gap = row.get('HL_Gap', None)
        if hl_gap is None or pd.isna(hl_gap):
            stats['no_hl_gap'] += 1
            continue

        try:
            hl_gap = float(hl_gap)
        except (ValueError, TypeError):
            stats['invalid_hl_gap'] += 1
            continue

        # Build record
        record = {
            'csd_code': csd_code,
            'smiles': smiles,
            'metal_type': metal_type,
        }

        # Add all properties
        for prop in PROPERTY_COLUMNS:
            if prop in row and pd.notna(row[prop]):
                try:
                    record[prop] = float(row[prop])
                except:
                    pass

        records.append(record)
        stats['valid'] += 1

    df_clean = pd.DataFrame(records)

    # Log statistics
    logger.info(f"  Valid complexes: {stats['valid']} / {stats['total']} ({100*stats['valid']/stats['total']:.1f}%)")

    return df_clean, dict(stats)


def main():
    parser = argparse.ArgumentParser(
        description='Complete preprocessing for RGCN_Metal on tmQM'
    )
    parser.add_argument('--raw_data_dir', type=str, default=None,
                        help='Directory containing raw tmQM files')
    parser.add_argument('--output_dir', type=str, default=None,
                        help='Output directory for processed data')
    parser.add_argument('--train_ratio', type=float, default=0.8)
    parser.add_argument('--val_ratio', type=float, default=0.1)
    parser.add_argument('--test_ratio', type=float, default=0.1)
    parser.add_argument('--seed', type=int, default=42)

    args = parser.parse_args()

    # Set default paths
    script_dir = os.path.dirname(os.path.abspath(__file__))

    if args.raw_data_dir is None:
        args.raw_data_dir = os.path.join(script_dir, 'raw_data')

    if args.output_dir is None:
        args.output_dir = os.path.join(script_dir, 'data')

    os.makedirs(args.output_dir, exist_ok=True)

    csv_path = os.path.join(args.raw_data_dir, 'tmQM_y.csv')

    # Check input files
    if not os.path.exists(csv_path):
        raise FileNotFoundError(f"tmQM_y.csv not found at: {csv_path}")

    logger.info("=" * 70)
    logger.info("RGCN_METAL - COMPLETE tmQM PREPROCESSING")
    logger.info("=" * 70)
    logger.info(f"Raw data: {args.raw_data_dir}")
    logger.info(f"Output:   {args.output_dir}")
    logger.info("")

    # ==========================================================================
    # STEP 1: Process CSV (SMILES + DFT properties)
    # ==========================================================================
    logger.info("STEP 1: Processing tmQM_y.csv...")
    df, csv_stats = process_tmqm_csv(csv_path)
    logger.info("")

    # ==========================================================================
    # STEP 2: Extract M-L distances from XYZ files
    # ==========================================================================
    logger.info("STEP 2: Extracting M-L distances from XYZ files...")
    df_ml = extract_all_ml_distances(args.raw_data_dir)
    logger.info(f"  Total M-L entries: {len(df_ml)}")
    logger.info("")

    # ==========================================================================
    # STEP 3: Merge datasets
    # ==========================================================================
    logger.info("STEP 3: Merging datasets...")

    # Include q, S, mnd from XYZ parsing
    merge_cols = ['csd_code', 'avg_ml_dist', 'min_ml_dist', 'max_ml_dist', 'coord_number']
    if 'q' in df_ml.columns:
        merge_cols.append('q')
    if 'S' in df_ml.columns:
        merge_cols.append('S')
    if 'mnd' in df_ml.columns:
        merge_cols.append('mnd')

    df_merged = df.merge(
        df_ml[merge_cols],
        on='csd_code',
        how='left'
    )

    n_matched = df_merged['avg_ml_dist'].notna().sum()
    logger.info(f"  Matched: {n_matched}/{len(df)} ({100*n_matched/len(df):.1f}%)")

    # Report q, S, mnd coverage
    if 'q' in df_merged.columns:
        n_q = df_merged['q'].notna().sum()
        logger.info(f"  Molecular charge (q) available: {n_q} ({100*n_q/len(df):.1f}%)")
    if 'S' in df_merged.columns:
        n_s = df_merged['S'].notna().sum()
        logger.info(f"  Spin multiplicity (S) available: {n_s} ({100*n_s/len(df):.1f}%)")
    if 'mnd' in df_merged.columns:
        n_mnd = df_merged['mnd'].notna().sum()
        logger.info(f"  Coordination number (MND) available: {n_mnd} ({100*n_mnd/len(df):.1f}%)")
    logger.info("")

    # ==========================================================================
    # STEP 4: Create splits
    # ==========================================================================
    logger.info("STEP 4: Creating train/val/test splits...")
    df_final = stratified_metal_split(
        df_merged,
        train_ratio=args.train_ratio,
        val_ratio=args.val_ratio,
        test_ratio=args.test_ratio,
        seed=args.seed
    )

    split_counts = df_final['group'].value_counts()
    for split, count in split_counts.items():
        logger.info(f"  {split}: {count} ({100*count/len(df_final):.1f}%)")
    logger.info("")

    # ==========================================================================
    # STEP 5: Calculate statistics
    # ==========================================================================
    logger.info("STEP 5: Computing property statistics...")
    stats_dict = {}

    # Target properties (for prediction)
    logger.info("  Target properties:")
    for prop in FINAL_PROPERTIES:
        if prop in df_final.columns:
            data = df_final[prop].dropna()
            stats_dict[prop] = {
                'mean': float(data.mean()),
                'std': float(data.std()),
                'min': float(data.min()),
                'max': float(data.max()),
                'count': int(len(data)),
                'type': 'target'
            }
            logger.info(f"    {prop:16}: mean={data.mean():10.4f}, std={data.std():10.4f}")

    # Context features (for metal node)
    logger.info("  Context features:")
    for feat in CONTEXT_FEATURES:
        if feat in df_final.columns:
            data = df_final[feat].dropna()
            if len(data) > 0:
                stats_dict[feat] = {
                    'mean': float(data.mean()),
                    'std': float(data.std()),
                    'min': int(data.min()),
                    'max': int(data.max()),
                    'count': int(len(data)),
                    'type': 'context',
                    'unique_values': sorted(data.unique().tolist())
                }
                logger.info(f"    {feat:16}: range=[{int(data.min())}, {int(data.max())}], unique={len(data.unique())}")
    logger.info("")

    # ==========================================================================
    # STEP 6: Save outputs
    # ==========================================================================
    logger.info("STEP 6: Saving outputs...")

    # Main output file
    output_path = os.path.join(args.output_dir, 'tmc_properties_with_geometry.csv')
    df_final.to_csv(output_path, index=False)
    logger.info(f"  Saved: {output_path}")

    # Property statistics
    stats_path = os.path.join(args.output_dir, 'property_statistics.json')
    with open(stats_path, 'w') as f:
        json.dump(stats_dict, f, indent=2)
    logger.info(f"  Saved: {stats_path}")

    # Preprocessing summary
    summary = {
        'total_raw': csv_stats['total'],
        'total_valid': len(df_final),
        'ml_distance_matched': int(n_matched),
        'train_count': int(split_counts.get('training', 0)),
        'val_count': int(split_counts.get('validation', 0)),
        'test_count': int(split_counts.get('test', 0)),
        'unique_metals': int(df_final['metal_type'].nunique()),
        'target_properties': FINAL_PROPERTIES,
        'context_features': CONTEXT_FEATURES,
        'filtering_stats': csv_stats,
        'metal_distribution': df_final['metal_type'].value_counts().head(20).to_dict(),
    }

    # Add context feature distributions
    for feat in CONTEXT_FEATURES:
        if feat in df_final.columns:
            data = df_final[feat].dropna()
            if len(data) > 0:
                summary[f'{feat}_distribution'] = data.value_counts().head(10).to_dict()
                summary[f'{feat}_coverage'] = int(len(data))

    summary_path = os.path.join(args.output_dir, 'preprocessing_summary.json')
    with open(summary_path, 'w') as f:
        json.dump(summary, f, indent=2)
    logger.info(f"  Saved: {summary_path}")

    # ==========================================================================
    # COMPLETE
    # ==========================================================================
    logger.info("")
    logger.info("=" * 70)
    logger.info("PREPROCESSING COMPLETE!")
    logger.info("=" * 70)
    logger.info(f"Total complexes: {len(df_final)}")
    logger.info(f"Properties: {len(FINAL_PROPERTIES)}")
    logger.info(f"Output: {output_path}")
    logger.info("")
    logger.info("Next step: python prep_data.py --force_rebuild")

    return df_final


if __name__ == '__main__':
    main()
