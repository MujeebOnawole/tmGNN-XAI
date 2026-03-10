#!/usr/bin/env python3
"""
extract_ml_distances.py - Extract Metal-Ligand Distances from tmQM XYZ Files

Parses tmQM XYZ files to extract average metal-ligand bond distances
for use as a geometry-related property in multi-task learning.

Usage:
    python extract_ml_distances.py
"""

import os
import numpy as np
import pandas as pd
from collections import defaultdict
from tqdm import tqdm
import logging
import json

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

# Transition metals
METALS = {
    'Sc', 'Ti', 'V', 'Cr', 'Mn', 'Fe', 'Co', 'Ni', 'Cu', 'Zn',
    'Y', 'Zr', 'Nb', 'Mo', 'Tc', 'Ru', 'Rh', 'Pd', 'Ag', 'Cd',
    'Hf', 'Ta', 'W', 'Re', 'Os', 'Ir', 'Pt', 'Au', 'Hg',
    'La', 'Ce', 'Pr', 'Nd', 'Sm', 'Eu', 'Gd', 'Tb', 'Dy', 'Ho', 'Er', 'Tm', 'Yb', 'Lu',
    'Th', 'U'
}

# Typical coordination bond length cutoffs (Angstroms)
# Most M-L bonds are between 1.8 and 3.0 Å
MIN_BOND_DIST = 1.5
MAX_BOND_DIST = 3.5

# Donor atoms (atoms that typically coordinate to metals)
DONOR_ATOMS = {'N', 'O', 'S', 'P', 'C', 'Cl', 'Br', 'I', 'F', 'Se', 'As', 'B', 'Si'}


def parse_xyz_entry(lines):
    """
    Parse a single XYZ entry from tmQM.

    Returns:
        dict with csd_code, metal_type, coords, atoms, mnd, etc.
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

    # Extract CSD_code
    if 'CSD_code' in metadata_line:
        parts = metadata_line.split('|')
        for part in parts:
            part = part.strip()
            if part.startswith('CSD_code'):
                metadata['csd_code'] = part.split('=')[1].strip()
            elif part.startswith('MND'):
                try:
                    metadata['mnd'] = int(part.split('=')[1].strip())
                except:
                    pass
            elif part.startswith('q ='):
                try:
                    metadata['charge'] = int(part.split('=')[1].strip())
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

                if atom in METALS and metal_idx is None:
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


def compute_ml_distances(entry):
    """
    Compute metal-ligand distances for a parsed XYZ entry.

    Returns:
        dict with avg_ml_dist, min_ml_dist, max_ml_dist, coord_number
    """
    coords = entry['coords']
    metal_idx = entry['metal_idx']
    atoms = entry['atoms']

    metal_coord = coords[metal_idx]

    # Compute distances to all other atoms
    distances = []
    donor_distances = []

    for i, (atom, coord) in enumerate(zip(atoms, coords)):
        if i == metal_idx:
            continue

        dist = np.linalg.norm(coord - metal_coord)

        # Only consider atoms within bonding distance
        if MIN_BOND_DIST <= dist <= MAX_BOND_DIST:
            distances.append(dist)
            if atom in DONOR_ATOMS:
                donor_distances.append(dist)

    if not distances:
        return None

    # Use donor distances if available, otherwise all nearby atoms
    bond_dists = donor_distances if donor_distances else distances

    return {
        'csd_code': entry['csd_code'],
        'metal_type': entry['metal_type'],
        'avg_ml_dist': np.mean(bond_dists),
        'min_ml_dist': np.min(bond_dists),
        'max_ml_dist': np.max(bond_dists),
        'coord_number': len(bond_dists),
        'mnd_from_xyz': entry.get('mnd', None)
    }


def parse_xyz_file(filepath):
    """
    Parse all entries from a tmQM XYZ file.
    """
    logger.info(f"Parsing {filepath}...")

    results = []

    with open(filepath, 'r') as f:
        lines = f.readlines()

    i = 0
    pbar = tqdm(total=len(lines), desc=f"Parsing {os.path.basename(filepath)}")

    while i < len(lines):
        # Find start of entry (line with just a number)
        try:
            n_atoms = int(lines[i].strip())
        except (ValueError, IndexError):
            i += 1
            pbar.update(1)
            continue

        # Extract this entry
        entry_lines = lines[i:i + n_atoms + 2]
        entry = parse_xyz_entry(entry_lines)

        if entry:
            ml_data = compute_ml_distances(entry)
            if ml_data:
                results.append(ml_data)

        i += n_atoms + 2
        pbar.update(n_atoms + 2)

    pbar.close()
    logger.info(f"  Extracted {len(results)} entries")

    return results


def main():
    script_dir = os.path.dirname(os.path.abspath(__file__))
    raw_data_dir = os.path.join(script_dir, 'raw_data')
    output_dir = os.path.join(script_dir, 'data')

    os.makedirs(output_dir, exist_ok=True)

    # Parse all XYZ files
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
        else:
            logger.warning(f"File not found: {xyz_file}")

    logger.info(f"\nTotal entries extracted: {len(all_results)}")

    # Create DataFrame
    df_ml = pd.DataFrame(all_results)

    # Statistics
    logger.info("\n" + "="*60)
    logger.info("METAL-LIGAND DISTANCE STATISTICS")
    logger.info("="*60)
    logger.info(f"  avg_ml_dist: mean={df_ml['avg_ml_dist'].mean():.3f} Å, std={df_ml['avg_ml_dist'].std():.3f} Å")
    logger.info(f"  min_ml_dist: mean={df_ml['min_ml_dist'].mean():.3f} Å, std={df_ml['min_ml_dist'].std():.3f} Å")
    logger.info(f"  max_ml_dist: mean={df_ml['max_ml_dist'].mean():.3f} Å, std={df_ml['max_ml_dist'].std():.3f} Å")
    logger.info(f"  coord_number: mean={df_ml['coord_number'].mean():.2f}, std={df_ml['coord_number'].std():.2f}")

    # Save M-L distances
    ml_output_path = os.path.join(output_dir, 'ml_distances.csv')
    df_ml.to_csv(ml_output_path, index=False)
    logger.info(f"\nSaved M-L distances to: {ml_output_path}")

    # Merge with existing properties
    props_path = os.path.join(output_dir, 'tmc_properties.csv')
    if os.path.exists(props_path):
        logger.info(f"\nMerging with existing properties from {props_path}...")
        df_props = pd.read_csv(props_path)

        # Merge on csd_code
        df_merged = df_props.merge(
            df_ml[['csd_code', 'avg_ml_dist', 'min_ml_dist', 'max_ml_dist', 'coord_number']],
            on='csd_code',
            how='left'
        )

        # Check merge success
        n_matched = df_merged['avg_ml_dist'].notna().sum()
        logger.info(f"  Matched {n_matched}/{len(df_props)} complexes ({100*n_matched/len(df_props):.1f}%)")

        # Save merged file
        merged_output_path = os.path.join(output_dir, 'tmc_properties_with_geometry.csv')
        df_merged.to_csv(merged_output_path, index=False)
        logger.info(f"  Saved merged data to: {merged_output_path}")

        # Print final statistics for all 7 properties
        logger.info("\n" + "="*60)
        logger.info("FINAL 7-PROPERTY STATISTICS")
        logger.info("="*60)

        props_to_report = [
            'HL_Gap', 'HOMO_Energy', 'LUMO_Energy', 'Metal_q',
            'Dipole_M', 'Polarizability', 'avg_ml_dist'
        ]

        stats_dict = {}
        for prop in props_to_report:
            if prop in df_merged.columns:
                data = df_merged[prop].dropna()
                mean_val = data.mean()
                std_val = data.std()
                logger.info(f"  {prop:16}: mean={mean_val:12.4f}, std={std_val:12.4f}, n={len(data)}")
                stats_dict[prop] = {'mean': float(mean_val), 'std': float(std_val), 'count': int(len(data))}

        # Save statistics
        stats_path = os.path.join(output_dir, 'property_statistics.json')
        with open(stats_path, 'w') as f:
            json.dump(stats_dict, f, indent=2)
        logger.info(f"\nSaved statistics to: {stats_path}")

    logger.info("\n" + "="*60)
    logger.info("EXTRACTION COMPLETE!")
    logger.info("="*60)

    return df_ml


if __name__ == '__main__':
    main()
