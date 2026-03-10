"""
build_data.py - Graph Construction for tmQM Transition Metal Complexes

Key difference from RGCN_Metal (MOFs):
- tmQM SMILES already contain the metal with dative bonds (->)
- We parse the metal from SMILES rather than adding it separately
- Dative bonds (->) map to METAL_COORD edge type

Reference: DOI: 10.1021/acs.jcim.0c01041
"""

import torch
import numpy as np
import pandas as pd  # MOVED TO TOP - needed for pd.isna() in get_metal_node_features
import re
from rdkit import Chem
from rdkit.Chem import AllChem, Descriptors
from torch_geometric.data import Data
from typing import List, Tuple, Optional, Dict
import logging

from config import (
    TMC_METAL_TYPES, METAL_PROPERTIES, EDGE_TYPES,
    LINKER_ATOM_FEATURE_DIM, METAL_NODE_FEATURE_DIM, NUM_METAL_TYPES
)

logger = logging.getLogger(__name__)

# =============================================================================
# METAL EXTRACTION FROM SMILES
# =============================================================================

# All transition metals that can appear in tmQM
TRANSITION_METALS = {
    'Sc', 'Ti', 'V', 'Cr', 'Mn', 'Fe', 'Co', 'Ni', 'Cu', 'Zn',
    'Y', 'Zr', 'Nb', 'Mo', 'Tc', 'Ru', 'Rh', 'Pd', 'Ag', 'Cd',
    'Hf', 'Ta', 'W', 'Re', 'Os', 'Ir', 'Pt', 'Au', 'Hg',
    'La', 'Ce', 'Pr', 'Nd', 'Sm', 'Eu', 'Gd', 'Tb', 'Dy', 'Ho', 'Er', 'Tm', 'Yb', 'Lu',
    'Th', 'U', 'Al', 'Ga', 'In', 'Sn', 'Pb', 'Bi', 'Mg', 'Ca', 'Sr', 'Ba'
}


def extract_metal_from_smiles(smiles: str) -> Optional[str]:
    """
    Extract metal element from tmQM SMILES.

    tmQM SMILES contain metals like [Y+3], [Sc+3], [Fe+2], etc.

    Args:
        smiles: tmQM SMILES string

    Returns:
        Metal element symbol or None if not found
    """
    if not smiles or pd.isna(smiles):
        return None

    # Pattern to match metal in brackets with optional charge
    # Examples: [Y+3], [Sc+3], [Fe+2], [Co], [Zn+2]
    pattern = r'\[([A-Z][a-z]?)[\+\-]?\d*\]'

    matches = re.findall(pattern, smiles)

    for match in matches:
        if match in TRANSITION_METALS:
            return match

    return None


def find_metal_atom_index(mol) -> Optional[int]:
    """
    Find the index of the metal atom in a molecule.

    Args:
        mol: RDKit molecule object

    Returns:
        Index of metal atom or None
    """
    for idx, atom in enumerate(mol.GetAtoms()):
        symbol = atom.GetSymbol()
        if symbol in TRANSITION_METALS:
            return idx
    return None


# =============================================================================
# ATOM FEATURE COMPUTATION
# =============================================================================

def one_hot(value, choices: List) -> List[float]:
    """Create one-hot encoding."""
    encoding = [0.0] * len(choices)
    if value in choices:
        encoding[choices.index(value)] = 1.0
    return encoding


def get_metal_node_features(
    metal_type: str,
    q: int = None,
    S: int = None,
    mnd: int = None
) -> np.ndarray:
    """
    Compute features for metal node with context features.

    Features (100 dims total):
    - is_metal: 1 dim (always 1.0)
    - metal_type_onehot: 56 dims
    - atomic_num_normalized: 1 dim
    - electronegativity: 1 dim
    - common_coordination: 1 dim
    - ionic_radius: 1 dim
    - is_transition_metal: 1 dim
    - is_lanthanide: 1 dim
    - is_3d_metal: 1 dim
    - is_4d_metal: 1 dim
    - is_5d_metal: 1 dim
    - period_features: 5 dims (one-hot for periods 3-7)
    - molecular_charge_q: 7 dims (one-hot for q = -3,-2,-1,0,+1,+2,+3+)
    - spin_multiplicity_S: 7 dims (one-hot for S = 1,2,3,4,5,6,7+)
    - coordination_number_mnd: 9 dims (one-hot for MND = 2,3,4,5,6,7,8,9+,unknown)
    - padding: remaining dims to 100

    Args:
        metal_type: Metal element symbol
        q: Total molecular charge (integer, can be negative)
        S: Spin multiplicity (integer, 2S+1)
        mnd: Metal coordination number (integer)

    Returns:
        numpy array of shape (100,)
    """
    if metal_type not in METAL_PROPERTIES:
        metal_type = 'other'

    props = METAL_PROPERTIES.get(metal_type, METAL_PROPERTIES['other'])

    features = []

    # is_metal indicator (1 dim)
    features.append(1.0)

    # metal_type one-hot (56 dims)
    features.extend(one_hot(metal_type, TMC_METAL_TYPES))

    # atomic number normalized (1 dim)
    features.append(props['atomic_num'] / 100.0)

    # electronegativity normalized (1 dim)
    features.append(props['electronegativity'] / 4.0)

    # common coordination number normalized (1 dim)
    features.append(props['common_coord'] / 8.0)

    # ionic radius normalized (1 dim)
    features.append(props['ionic_radius'] / 2.0)

    # is_transition_metal (1 dim)
    d_metals = {
        'Sc', 'Ti', 'V', 'Cr', 'Mn', 'Fe', 'Co', 'Ni', 'Cu', 'Zn',
        'Y', 'Zr', 'Nb', 'Mo', 'Tc', 'Ru', 'Rh', 'Pd', 'Ag', 'Cd',
        'Hf', 'Ta', 'W', 'Re', 'Os', 'Ir', 'Pt', 'Au', 'Hg'
    }
    features.append(1.0 if metal_type in d_metals else 0.0)

    # is_lanthanide (1 dim)
    lanthanides = {'La', 'Ce', 'Pr', 'Nd', 'Sm', 'Eu', 'Gd', 'Tb', 'Dy', 'Ho', 'Er', 'Tm', 'Yb', 'Lu'}
    features.append(1.0 if metal_type in lanthanides else 0.0)

    # is_3d_metal (1 dim)
    metals_3d = {'Sc', 'Ti', 'V', 'Cr', 'Mn', 'Fe', 'Co', 'Ni', 'Cu', 'Zn'}
    features.append(1.0 if metal_type in metals_3d else 0.0)

    # is_4d_metal (1 dim)
    metals_4d = {'Y', 'Zr', 'Nb', 'Mo', 'Tc', 'Ru', 'Rh', 'Pd', 'Ag', 'Cd'}
    features.append(1.0 if metal_type in metals_4d else 0.0)

    # is_5d_metal (1 dim)
    metals_5d = {'Hf', 'Ta', 'W', 'Re', 'Os', 'Ir', 'Pt', 'Au', 'Hg'}
    features.append(1.0 if metal_type in metals_5d else 0.0)

    # Period features (5 dims)
    period_map = {
        'Sc': 4, 'Ti': 4, 'V': 4, 'Cr': 4, 'Mn': 4, 'Fe': 4, 'Co': 4, 'Ni': 4, 'Cu': 4, 'Zn': 4,
        'Y': 5, 'Zr': 5, 'Nb': 5, 'Mo': 5, 'Tc': 5, 'Ru': 5, 'Rh': 5, 'Pd': 5, 'Ag': 5, 'Cd': 5,
        'La': 6, 'Hf': 6, 'Ta': 6, 'W': 6, 'Re': 6, 'Os': 6, 'Ir': 6, 'Pt': 6, 'Au': 6, 'Hg': 6,
        'Th': 7, 'U': 7,
        'other': 5
    }
    period = period_map.get(metal_type, 5)
    features.extend(one_hot(period, [3, 4, 5, 6, 7]))

    # =========================================================================
    # CONTEXT FEATURES (from XYZ headers)
    # =========================================================================

    # Molecular charge q (7 dims: -3, -2, -1, 0, +1, +2, +3+)
    q_choices = [-3, -2, -1, 0, 1, 2, 3]  # 3 means 3 or higher
    if q is not None and not pd.isna(q):
        q_val = int(q)
        if q_val <= -3:
            q_val = -3
        elif q_val >= 3:
            q_val = 3
        features.extend(one_hot(q_val, q_choices))
    else:
        # Unknown charge - all zeros (model will learn to handle)
        features.extend([0.0] * len(q_choices))

    # Spin multiplicity S (7 dims: 1, 2, 3, 4, 5, 6, 7+)
    # Note: S = 2*spin + 1, so singlet=1, doublet=2, triplet=3, quartet=4, etc.
    s_choices = [1, 2, 3, 4, 5, 6, 7]  # 7 means 7 or higher
    if S is not None and not pd.isna(S):
        s_val = int(S)
        if s_val <= 0:
            s_val = 1  # Minimum is singlet
        elif s_val >= 7:
            s_val = 7
        features.extend(one_hot(s_val, s_choices))
    else:
        # Unknown spin - all zeros
        features.extend([0.0] * len(s_choices))

    # Coordination number MND (9 dims: 2, 3, 4, 5, 6, 7, 8, 9+, unknown)
    mnd_choices = [2, 3, 4, 5, 6, 7, 8, 9]  # 9 means 9 or higher
    if mnd is not None and not pd.isna(mnd):
        mnd_val = int(mnd)
        if mnd_val <= 2:
            mnd_val = 2
        elif mnd_val >= 9:
            mnd_val = 9
        features.extend(one_hot(mnd_val, mnd_choices))
        features.append(0.0)  # Not unknown
    else:
        # Unknown coordination - one-hot for "unknown"
        features.extend([0.0] * len(mnd_choices))
        features.append(1.0)  # Unknown flag

    # Pad to 100 dims
    current_dim = len(features)
    padding_needed = METAL_NODE_FEATURE_DIM - current_dim
    if padding_needed > 0:
        features.extend([0.0] * padding_needed)
    elif padding_needed < 0:
        logger.warning(f"Metal node features exceed {METAL_NODE_FEATURE_DIM} dims: {current_dim}")

    return np.array(features[:METAL_NODE_FEATURE_DIM], dtype=np.float32)


def get_ligand_atom_features(atom, metal_type: str = None) -> np.ndarray:
    """
    Compute features for ligand atoms (non-metal atoms).

    Features (100 dims):
    - Standard atom features (~40 dims)
    - MOF-specific features (~60 dims)

    Args:
        atom: RDKit atom object
        metal_type: Metal type for context

    Returns:
        numpy array of shape (100,)
    """
    features = []

    # Atom type one-hot (10 dims)
    atom_types = ['C', 'N', 'O', 'S', 'F', 'Cl', 'Br', 'I', 'P', 'other']
    symbol = atom.GetSymbol()
    if symbol not in atom_types[:-1]:
        symbol = 'other'
    features.extend(one_hot(symbol, atom_types))

    # Degree one-hot (6 dims)
    degrees = [0, 1, 2, 3, 4, 5]
    degree = min(atom.GetDegree(), 5)
    features.extend(one_hot(degree, degrees))

    # Formal charge one-hot (5 dims)
    charges = [-2, -1, 0, 1, 2]
    charge = max(-2, min(2, atom.GetFormalCharge()))
    features.extend(one_hot(charge, charges))

    # Hybridization one-hot (5 dims)
    hybridizations = [
        Chem.rdchem.HybridizationType.SP,
        Chem.rdchem.HybridizationType.SP2,
        Chem.rdchem.HybridizationType.SP3,
        Chem.rdchem.HybridizationType.SP3D,
        Chem.rdchem.HybridizationType.SP3D2
    ]
    hyb = atom.GetHybridization()
    hyb_encoding = [0.0] * 5
    if hyb in hybridizations:
        hyb_encoding[hybridizations.index(hyb)] = 1.0
    features.extend(hyb_encoding)

    # Aromaticity (1 dim)
    features.append(1.0 if atom.GetIsAromatic() else 0.0)

    # Ring membership (1 dim)
    features.append(1.0 if atom.IsInRing() else 0.0)

    # Total Hs one-hot (5 dims)
    total_hs = [0, 1, 2, 3, 4]
    num_hs = min(atom.GetTotalNumHs(), 4)
    features.extend(one_hot(num_hs, total_hs))

    # Chirality (3 dims)
    chirality_types = [
        Chem.rdchem.ChiralType.CHI_UNSPECIFIED,
        Chem.rdchem.ChiralType.CHI_TETRAHEDRAL_CW,
        Chem.rdchem.ChiralType.CHI_TETRAHEDRAL_CCW
    ]
    chiral = atom.GetChiralTag()
    chiral_encoding = [0.0] * 3
    if chiral in chirality_types:
        chiral_encoding[chirality_types.index(chiral)] = 1.0
    features.extend(chiral_encoding)

    # Implicit valence (4 dims)
    valences = [0, 1, 2, 3]
    valence = min(atom.GetImplicitValence(), 3)
    features.extend(one_hot(valence, valences))

    # --- Context features ---

    # is_metal (1 dim) - always 0 for ligand atoms
    features.append(0.0)

    # metal_type context one-hot (56 dims)
    if metal_type:
        features.extend(one_hot(metal_type, TMC_METAL_TYPES))
    else:
        features.extend([0.0] * len(TMC_METAL_TYPES))

    # is_coordination_site (1 dim)
    is_coord = is_coordination_site(atom)
    features.append(1.0 if is_coord else 0.0)

    # donor_type one-hot (5 dims)
    donor_types = ['N', 'O', 'S', 'P', 'other']
    if is_coord:
        donor = atom.GetSymbol() if atom.GetSymbol() in donor_types[:-1] else 'other'
    else:
        donor = 'other'
    features.extend(one_hot(donor, donor_types))

    # Pad to 100 dims
    current_dim = len(features)
    padding_needed = LINKER_ATOM_FEATURE_DIM - current_dim
    if padding_needed > 0:
        features.extend([0.0] * padding_needed)

    return np.array(features[:LINKER_ATOM_FEATURE_DIM], dtype=np.float32)


def is_coordination_site(atom) -> bool:
    """
    Determine if an atom can coordinate to a metal center.

    Args:
        atom: RDKit atom object

    Returns:
        True if atom can coordinate to metal
    """
    symbol = atom.GetSymbol()

    if symbol == 'N':
        formal_charge = atom.GetFormalCharge()
        if formal_charge >= 1:
            return False
        return True

    elif symbol == 'O':
        return True

    elif symbol == 'S':
        return True

    elif symbol == 'P':
        return atom.GetFormalCharge() <= 0

    elif symbol in ['Cl', 'Br', 'I']:
        # Halides can coordinate
        return True

    return False


# =============================================================================
# GRAPH CONSTRUCTION FOR tmQM
# =============================================================================

def construct_tmc_graph(
    smiles: str,
    metal_type: str = None,
    q: int = None,
    S: int = None,
    mnd: int = None
) -> Data:
    """
    Construct graph from tmQM SMILES (metal complex with dative bonds).

    The tmQM SMILES already contain the metal with -> notation for dative bonds.
    Example: "CN(C)C=O->[Y+3](<-O)(<-O)..."

    Edge types:
    - SINGLE (0): Single covalent bonds
    - DOUBLE (1): Double covalent bonds
    - TRIPLE (2): Triple covalent bonds
    - METAL_COORD (3): Dative bonds (->)

    Args:
        smiles: tmQM SMILES string with metal and dative bonds
        metal_type: Optional metal type (extracted if not provided)
        q: Total molecular charge (from XYZ header)
        S: Spin multiplicity (from XYZ header)
        mnd: Metal coordination number (from XYZ header)

    Returns:
        PyTorch Geometric Data object
    """
    if not smiles or pd.isna(smiles) or smiles.strip() == '':
        raise ValueError("Empty SMILES")

    # Extract metal if not provided
    if metal_type is None:
        metal_type = extract_metal_from_smiles(smiles)
        if metal_type is None:
            metal_type = 'other'

    # Parse SMILES with RDKit
    # RDKit handles dative bonds (->) as DATIVE bond type
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        raise ValueError(f"Invalid SMILES: {smiles[:100]}...")

    num_atoms = mol.GetNumAtoms()
    if num_atoms == 0:
        raise ValueError(f"Empty molecule from SMILES")

    # Find metal atom index
    metal_idx = find_metal_atom_index(mol)

    # Build node features
    node_features = []
    coordination_sites = []

    for idx, atom in enumerate(mol.GetAtoms()):
        symbol = atom.GetSymbol()

        if symbol in TRANSITION_METALS:
            # Metal node - include q, S, mnd context features
            features = get_metal_node_features(symbol, q=q, S=S, mnd=mnd)
        else:
            # Ligand atom
            features = get_ligand_atom_features(atom, metal_type)

            # Track coordination sites
            if is_coordination_site(atom):
                coordination_sites.append(idx)

        node_features.append(features)

    # Build edges
    edge_index = []
    edge_type = []

    # Map RDKit bond types to our edge types
    bond_type_map = {
        Chem.rdchem.BondType.SINGLE: EDGE_TYPES['SINGLE'],
        Chem.rdchem.BondType.DOUBLE: EDGE_TYPES['DOUBLE'],
        Chem.rdchem.BondType.TRIPLE: EDGE_TYPES['TRIPLE'],
        Chem.rdchem.BondType.AROMATIC: EDGE_TYPES['SINGLE'],  # Aromaticity in nodes
        Chem.rdchem.BondType.DATIVE: EDGE_TYPES['METAL_COORD'],  # Dative bond
    }

    for bond in mol.GetBonds():
        i = bond.GetBeginAtomIdx()
        j = bond.GetEndAtomIdx()

        bond_t = bond.GetBondType()
        edge_t = bond_type_map.get(bond_t, EDGE_TYPES['SINGLE'])

        # Bidirectional edges
        edge_index.append([i, j])
        edge_index.append([j, i])
        edge_type.append(edge_t)
        edge_type.append(edge_t)

    if len(edge_index) == 0:
        raise ValueError(f"No edges in molecule")

    # Convert to tensors
    x = torch.tensor(np.stack(node_features), dtype=torch.float32)
    edge_index = torch.tensor(edge_index, dtype=torch.long).t().contiguous()
    edge_type = torch.tensor(edge_type, dtype=torch.long)

    # Create edge_attr as one-hot (4 edge types)
    num_edge_types = 4
    num_edges = edge_type.shape[0]
    edge_attr = torch.zeros(num_edges, num_edge_types)
    for i, et in enumerate(edge_type):
        if 0 <= et < num_edge_types:
            edge_attr[i, et] = 1.0

    # Create Data object
    data = Data(
        x=x,
        edge_index=edge_index,
        edge_attr=edge_attr,
        edge_type=edge_type
    )

    # Store metadata
    data.metal_type = metal_type
    data.metal_idx = metal_idx
    data.num_atoms = num_atoms
    data.num_coordination_sites = len(coordination_sites)
    data.coordination_site_indices = coordination_sites

    # Store context features (for XAI and fragment library)
    data.molecular_charge = q if q is not None else -999  # -999 = unknown
    data.spin_multiplicity = S if S is not None else -999
    data.coordination_number = mnd if mnd is not None else -999

    return data


def save_dataset(graphs: List[Data], output_path: str, meta_df=None, meta_path: str = None):
    """Save dataset to disk."""
    torch.save(graphs, output_path)
    logger.info(f"Saved {len(graphs)} graphs to {output_path}")

    if meta_df is not None and meta_path is not None:
        meta_df.to_csv(meta_path, index=False)
        logger.info(f"Saved metadata to {meta_path}")


# pandas imported at top of file
