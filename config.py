"""
config.py - Configuration for RGCN_Metal on tmQM Dataset

Transition metal complexes from Cambridge Structural Database.
108k mononuclear complexes with HOMO-LUMO gap, dipole, etc.

Reference: DOI: 10.1021/acs.jcim.0c01041 (tmQM dataset)
"""

import os
import torch
import pandas as pd
from dataclasses import dataclass, field
from typing import List, Dict, Optional

# Get the directory where this config file is located
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))

# =============================================================================
# METAL TYPES - Extended for tmQM (30 transition metals from 3d, 4d, 5d)
# =============================================================================

TMC_METAL_TYPES = [
    # 3d transition metals
    'Sc', 'Ti', 'V', 'Cr', 'Mn', 'Fe', 'Co', 'Ni', 'Cu', 'Zn',
    # 4d transition metals
    'Y', 'Zr', 'Nb', 'Mo', 'Tc', 'Ru', 'Rh', 'Pd', 'Ag', 'Cd',
    # 5d transition metals
    'Hf', 'Ta', 'W', 'Re', 'Os', 'Ir', 'Pt', 'Au', 'Hg',
    # Lanthanides (occasionally in CSD)
    'La', 'Ce', 'Pr', 'Nd', 'Sm', 'Eu', 'Gd', 'Tb', 'Dy', 'Ho', 'Er', 'Tm', 'Yb', 'Lu',
    # Actinides
    'Th', 'U',
    # Main group metals (sometimes coordinated)
    'Al', 'Ga', 'In', 'Sn', 'Pb', 'Bi', 'Mg', 'Ca', 'Sr', 'Ba',
    # Catch-all
    'other'
]

# Metal properties for node features
METAL_PROPERTIES = {
    # 3d transition metals
    'Sc': {'atomic_num': 21, 'electronegativity': 1.36, 'common_coord': 6, 'ionic_radius': 0.75},
    'Ti': {'atomic_num': 22, 'electronegativity': 1.54, 'common_coord': 6, 'ionic_radius': 0.61},
    'V':  {'atomic_num': 23, 'electronegativity': 1.63, 'common_coord': 6, 'ionic_radius': 0.64},
    'Cr': {'atomic_num': 24, 'electronegativity': 1.66, 'common_coord': 6, 'ionic_radius': 0.62},
    'Mn': {'atomic_num': 25, 'electronegativity': 1.55, 'common_coord': 6, 'ionic_radius': 0.83},
    'Fe': {'atomic_num': 26, 'electronegativity': 1.83, 'common_coord': 6, 'ionic_radius': 0.78},
    'Co': {'atomic_num': 27, 'electronegativity': 1.88, 'common_coord': 6, 'ionic_radius': 0.75},
    'Ni': {'atomic_num': 28, 'electronegativity': 1.91, 'common_coord': 6, 'ionic_radius': 0.69},
    'Cu': {'atomic_num': 29, 'electronegativity': 1.90, 'common_coord': 4, 'ionic_radius': 0.73},
    'Zn': {'atomic_num': 30, 'electronegativity': 1.65, 'common_coord': 4, 'ionic_radius': 0.74},
    # 4d transition metals
    'Y':  {'atomic_num': 39, 'electronegativity': 1.22, 'common_coord': 8, 'ionic_radius': 0.90},
    'Zr': {'atomic_num': 40, 'electronegativity': 1.33, 'common_coord': 8, 'ionic_radius': 0.84},
    'Nb': {'atomic_num': 41, 'electronegativity': 1.60, 'common_coord': 6, 'ionic_radius': 0.72},
    'Mo': {'atomic_num': 42, 'electronegativity': 2.16, 'common_coord': 6, 'ionic_radius': 0.69},
    'Tc': {'atomic_num': 43, 'electronegativity': 1.90, 'common_coord': 6, 'ionic_radius': 0.65},
    'Ru': {'atomic_num': 44, 'electronegativity': 2.20, 'common_coord': 6, 'ionic_radius': 0.68},
    'Rh': {'atomic_num': 45, 'electronegativity': 2.28, 'common_coord': 6, 'ionic_radius': 0.67},
    'Pd': {'atomic_num': 46, 'electronegativity': 2.20, 'common_coord': 4, 'ionic_radius': 0.86},
    'Ag': {'atomic_num': 47, 'electronegativity': 1.93, 'common_coord': 2, 'ionic_radius': 1.15},
    'Cd': {'atomic_num': 48, 'electronegativity': 1.69, 'common_coord': 6, 'ionic_radius': 0.95},
    # 5d transition metals
    'Hf': {'atomic_num': 72, 'electronegativity': 1.30, 'common_coord': 8, 'ionic_radius': 0.83},
    'Ta': {'atomic_num': 73, 'electronegativity': 1.50, 'common_coord': 6, 'ionic_radius': 0.64},
    'W':  {'atomic_num': 74, 'electronegativity': 2.36, 'common_coord': 6, 'ionic_radius': 0.66},
    'Re': {'atomic_num': 75, 'electronegativity': 1.90, 'common_coord': 6, 'ionic_radius': 0.63},
    'Os': {'atomic_num': 76, 'electronegativity': 2.20, 'common_coord': 6, 'ionic_radius': 0.63},
    'Ir': {'atomic_num': 77, 'electronegativity': 2.20, 'common_coord': 6, 'ionic_radius': 0.68},
    'Pt': {'atomic_num': 78, 'electronegativity': 2.28, 'common_coord': 4, 'ionic_radius': 0.80},
    'Au': {'atomic_num': 79, 'electronegativity': 2.54, 'common_coord': 4, 'ionic_radius': 1.37},
    'Hg': {'atomic_num': 80, 'electronegativity': 2.00, 'common_coord': 4, 'ionic_radius': 1.02},
    # Lanthanides
    'La': {'atomic_num': 57, 'electronegativity': 1.10, 'common_coord': 9, 'ionic_radius': 1.03},
    'Ce': {'atomic_num': 58, 'electronegativity': 1.12, 'common_coord': 8, 'ionic_radius': 1.01},
    'Pr': {'atomic_num': 59, 'electronegativity': 1.13, 'common_coord': 8, 'ionic_radius': 0.99},
    'Nd': {'atomic_num': 60, 'electronegativity': 1.14, 'common_coord': 8, 'ionic_radius': 0.98},
    'Sm': {'atomic_num': 62, 'electronegativity': 1.17, 'common_coord': 8, 'ionic_radius': 0.96},
    'Eu': {'atomic_num': 63, 'electronegativity': 1.20, 'common_coord': 8, 'ionic_radius': 0.95},
    'Gd': {'atomic_num': 64, 'electronegativity': 1.20, 'common_coord': 8, 'ionic_radius': 0.94},
    'Tb': {'atomic_num': 65, 'electronegativity': 1.20, 'common_coord': 8, 'ionic_radius': 0.92},
    'Dy': {'atomic_num': 66, 'electronegativity': 1.22, 'common_coord': 8, 'ionic_radius': 0.91},
    'Ho': {'atomic_num': 67, 'electronegativity': 1.23, 'common_coord': 8, 'ionic_radius': 0.90},
    'Er': {'atomic_num': 68, 'electronegativity': 1.24, 'common_coord': 8, 'ionic_radius': 0.89},
    'Tm': {'atomic_num': 69, 'electronegativity': 1.25, 'common_coord': 8, 'ionic_radius': 0.88},
    'Yb': {'atomic_num': 70, 'electronegativity': 1.10, 'common_coord': 8, 'ionic_radius': 0.87},
    'Lu': {'atomic_num': 71, 'electronegativity': 1.27, 'common_coord': 8, 'ionic_radius': 0.86},
    # Actinides
    'Th': {'atomic_num': 90, 'electronegativity': 1.30, 'common_coord': 8, 'ionic_radius': 0.94},
    'U':  {'atomic_num': 92, 'electronegativity': 1.38, 'common_coord': 8, 'ionic_radius': 0.89},
    # Main group
    'Al': {'atomic_num': 13, 'electronegativity': 1.61, 'common_coord': 6, 'ionic_radius': 0.54},
    'Ga': {'atomic_num': 31, 'electronegativity': 1.81, 'common_coord': 4, 'ionic_radius': 0.62},
    'In': {'atomic_num': 49, 'electronegativity': 1.78, 'common_coord': 6, 'ionic_radius': 0.80},
    'Sn': {'atomic_num': 50, 'electronegativity': 1.96, 'common_coord': 6, 'ionic_radius': 0.69},
    'Pb': {'atomic_num': 82, 'electronegativity': 2.33, 'common_coord': 6, 'ionic_radius': 1.19},
    'Bi': {'atomic_num': 83, 'electronegativity': 2.02, 'common_coord': 6, 'ionic_radius': 1.03},
    'Mg': {'atomic_num': 12, 'electronegativity': 1.31, 'common_coord': 6, 'ionic_radius': 0.72},
    'Ca': {'atomic_num': 20, 'electronegativity': 1.00, 'common_coord': 8, 'ionic_radius': 1.00},
    'Sr': {'atomic_num': 38, 'electronegativity': 0.95, 'common_coord': 8, 'ionic_radius': 1.18},
    'Ba': {'atomic_num': 56, 'electronegativity': 0.89, 'common_coord': 8, 'ionic_radius': 1.35},
    # Catch-all
    'other': {'atomic_num': 0, 'electronegativity': 1.50, 'common_coord': 6, 'ionic_radius': 0.80},
}

# =============================================================================
# EDGE TYPES (4 real bond types - parsimonious design)
# =============================================================================

EDGE_TYPES = {
    'SINGLE': 0,      # Single covalent bond
    'DOUBLE': 1,      # Double covalent bond
    'TRIPLE': 2,      # Triple covalent bond
    'METAL_COORD': 3, # Metal coordination (dative) bond
}

NUM_EDGE_TYPES = 4

# =============================================================================
# tmQM PROPERTY CONFIGURATION
# =============================================================================

# Available properties in tmQM_y.csv:
# - Electronic_E: Electronic energy (eV)
# - Dispersion_E: Dispersion energy (eV)
# - Dipole_M: Dipole moment (Debye)
# - Metal_q: Metal natural charge
# - HL_Gap: HOMO-LUMO gap (eV) - PRIMARY TARGET for benchmarking
# - HOMO_Energy: HOMO energy (eV)
# - LUMO_Energy: LUMO energy (eV)
# - Polarizability: Molecular polarizability
# - avg_ml_dist: Average metal-ligand distance (Å) - from XYZ files

# =============================================================================
# MULTI-TASK LEARNING: 7-PROPERTY TMC-FINGERPRINT MODEL
# =============================================================================

# Property order is FIXED - must match training order
# Order: [HL_Gap, HOMO_Energy, LUMO_Energy, Metal_q, Dipole_M, Polarizability, avg_ml_dist]
TMC_PROPERTY_NAMES_MTL = [
    'HL_Gap',         # 0: HOMO-LUMO gap (eV) - PRIMARY
    'HOMO_Energy',    # 1: HOMO energy (eV)
    'LUMO_Energy',    # 2: LUMO energy (eV)
    'Metal_q',        # 3: Metal natural charge (e)
    'Dipole_M',       # 4: Dipole moment (Debye)
    'Polarizability', # 5: Molecular polarizability (a.u.)
    'avg_ml_dist',    # 6: Average M-L distance (Å)
]

# Single-task mode (Phase 1 baseline)
TMC_PROPERTY_NAMES_SINGLE = ['HL_Gap']

# Default: Use MTL mode
TMC_PROPERTY_NAMES = TMC_PROPERTY_NAMES_MTL

# Property weights for multi-task loss
# INVERSE-VARIANCE WEIGHTING: weight = 1 / std²
# This ensures each property contributes equally to the loss in standardized units
# Without this, Polarizability (std=146) would dominate HL_Gap (std=0.033) by ~20,000x
TMC_PROPERTY_WEIGHTS_INVERSE_VARIANCE = {
    'HL_Gap': 1.0 / (0.0333 ** 2),          # ~902.7
    'HOMO_Energy': 1.0 / (0.0537 ** 2),     # ~346.7
    'LUMO_Energy': 1.0 / (0.0544 ** 2),     # ~337.8
    'Metal_q': 1.0 / (0.7828 ** 2),         # ~1.63
    'Dipole_M': 1.0 / (3.8775 ** 2),        # ~0.067
    'Polarizability': 1.0 / (145.7640 ** 2), # ~0.000047
    'avg_ml_dist': 1.0 / (0.1569 ** 2),     # ~40.6
}

# Normalize so weights sum to num_properties (preserves loss scale)
_weight_sum = sum(TMC_PROPERTY_WEIGHTS_INVERSE_VARIANCE.values())
_num_props = len(TMC_PROPERTY_WEIGHTS_INVERSE_VARIANCE)
TMC_PROPERTY_WEIGHTS = {
    k: v / _weight_sum * _num_props
    for k, v in TMC_PROPERTY_WEIGHTS_INVERSE_VARIANCE.items()
}

# For reference: unnormalized weights (useful for debugging)
# HL_Gap: 902.7, HOMO: 346.7, LUMO: 337.8, Metal_q: 1.63, Dipole: 0.067, Polar: 0.000047, ML_dist: 40.6

# Z-score normalization statistics (from tmQM dataset)
# These are used to normalize targets during training
TMC_PROPERTY_STATS = {
    'HL_Gap': {'mean': 0.1090, 'std': 0.0333, 'unit': 'eV'},
    'HOMO_Energy': {'mean': -0.1978, 'std': 0.0537, 'unit': 'eV'},
    'LUMO_Energy': {'mean': -0.0888, 'std': 0.0544, 'unit': 'eV'},
    'Metal_q': {'mean': 0.1522, 'std': 0.7828, 'unit': 'e'},
    'Dipole_M': {'mean': 5.8104, 'std': 3.8775, 'unit': 'Debye'},
    'Polarizability': {'mean': 390.9919, 'std': 145.7640, 'unit': 'a.u.'},
    'avg_ml_dist': {'mean': 2.6902, 'std': 0.1569, 'unit': 'Å'},
}

# Physics constraint: HL_Gap = LUMO_Energy - HOMO_Energy
# Index mapping for physics constraint
PHYSICS_CONSTRAINT = {
    'gap_idx': 0,   # HL_Gap
    'homo_idx': 1,  # HOMO_Energy
    'lumo_idx': 2,  # LUMO_Energy
    'alpha': 0.1,   # Weight for physics constraint loss
}

# =============================================================================
# NODE FEATURE DIMENSIONS
# =============================================================================

# 56 metal types + standard atom features
NUM_METAL_TYPES = len(TMC_METAL_TYPES)  # 56

LINKER_ATOM_FEATURE_DIM = 100
METAL_NODE_FEATURE_DIM = 100

# =============================================================================
# CONTEXT FEATURES (from XYZ headers - encoded in metal node)
# =============================================================================
# These features are extracted from tmQM XYZ file headers and encoded as
# one-hot vectors in the metal node features.
#
# FEATURE BREAKDOWN (100 dims total):
# ├── is_metal: 1 dim
# ├── metal_type_onehot: 56 dims
# ├── atomic_num_normalized: 1 dim
# ├── electronegativity: 1 dim
# ├── common_coordination: 1 dim
# ├── ionic_radius: 1 dim
# ├── is_transition_metal: 1 dim
# ├── is_lanthanide: 1 dim
# ├── is_3d_metal: 1 dim
# ├── is_4d_metal: 1 dim
# ├── is_5d_metal: 1 dim
# ├── period_features: 5 dims (one-hot for periods 3-7)
# ├── molecular_charge_q: 7 dims (one-hot for q = -3,-2,-1,0,+1,+2,+3+)
# ├── spin_multiplicity_S: 7 dims (one-hot for S = 1,2,3,4,5,6,7+)
# ├── coordination_number_mnd: 9 dims (one-hot for MND = 2,3,4,5,6,7,8,9+,unknown)
# └── padding: 6 dims
#
# TOTAL: 1+56+1+1+1+1+1+1+1+1+1+5+7+7+9 = 94 + 6 padding = 100

CONTEXT_FEATURE_NAMES = ['q', 'S', 'mnd']

# Context feature encoding dimensions
CONTEXT_FEATURE_DIMS = {
    'q': 7,      # -3, -2, -1, 0, +1, +2, +3+
    'S': 7,      # 1 (singlet), 2 (doublet), 3 (triplet), 4, 5, 6, 7+
    'mnd': 9,    # 2, 3, 4, 5, 6, 7, 8, 9+, unknown
}

# =============================================================================
# CONFIGURATION CLASS
# =============================================================================

@dataclass
class Configuration:
    """Configuration for RGCN_Metal on tmQM dataset."""

    # Task settings
    task_name: str = "tmqm_mtl"  # Changed for MTL mode
    classification: bool = False
    mtl_mode: bool = True  # Multi-task learning mode

    # Data paths
    origin_data_path: str = field(default_factory=lambda: os.path.join(SCRIPT_DIR, "data", "tmc_properties_with_geometry.csv"))
    output_dir: str = field(default_factory=lambda: os.path.join(SCRIPT_DIR, "output"))
    data_dir: str = field(default_factory=lambda: os.path.join(SCRIPT_DIR, "data"))

    # Column names (tmQM format)
    id_col: str = "CSD_code"
    smiles_col: str = "SMILES"
    group_col: str = "group"  # Will be created during preprocessing

    # Property settings
    property_names: List[str] = field(default_factory=lambda: TMC_PROPERTY_NAMES.copy())
    property_weights: Dict[str, float] = field(default_factory=lambda: TMC_PROPERTY_WEIGHTS.copy())
    property_stats: Dict[str, Dict] = field(default_factory=lambda: TMC_PROPERTY_STATS.copy())
    primary_property: str = "HL_Gap"

    # Physics constraint settings
    use_physics_constraint: bool = True
    physics_alpha: float = 0.1  # Weight for physics constraint loss

    # Model architecture
    node_feature_dim: int = METAL_NODE_FEATURE_DIM
    hidden_dim: int = 128
    num_conv_layers: int = 3
    num_edge_types: int = NUM_EDGE_TYPES
    dropout: float = 0.2

    # Training settings
    batch_size: int = 32
    learning_rate: float = 1e-3
    weight_decay: float = 1e-5
    max_epochs: int = 100
    patience: int = 15

    # Normalization
    normalize_targets: bool = True  # Z-score normalization

    # Train/Val/Test split ratios
    train_ratio: float = 0.8
    val_ratio: float = 0.1
    test_ratio: float = 0.1

    # Substructure types for XAI
    substructure_types: List[str] = field(default_factory=lambda: ['primary', 'murcko'])

    # Device
    device: str = "cuda" if torch.cuda.is_available() else "cpu"

    def __post_init__(self):
        """Create directories if needed."""
        os.makedirs(self.output_dir, exist_ok=True)
        os.makedirs(self.data_dir, exist_ok=True)

    @property
    def num_properties(self) -> int:
        """Number of target properties."""
        return len(self.property_names)

    def inspect_dataset(self):
        """Inspect the tmQM dataset."""
        if os.path.exists(self.origin_data_path):
            df = pd.read_csv(self.origin_data_path, sep=';')
            print(f"Dataset: {len(df)} samples")
            print(f"Columns: {list(df.columns)}")

            # Count SMILES availability
            smiles_available = df[self.smiles_col].notna().sum()
            print(f"SMILES available: {smiles_available} / {len(df)} ({smiles_available/len(df)*100:.1f}%)")

            # Property statistics
            for prop in ['HL_Gap', 'Metal_q', 'Dipole_M']:
                if prop in df.columns:
                    print(f"{prop}: mean={df[prop].mean():.3f}, std={df[prop].std():.3f}")


def get_config(mode: str = 'mtl') -> Configuration:
    """
    Get configuration for RGCN_Metal.

    Args:
        mode: 'mtl' for multi-task learning (7 properties)
              'single' for single-task (HL_Gap only, Phase 1 baseline)

    Returns:
        Configuration object
    """
    if mode == 'single':
        return Configuration(
            task_name="tmqm_hl_gap",
            mtl_mode=False,
            property_names=TMC_PROPERTY_NAMES_SINGLE.copy(),
            use_physics_constraint=False,
            origin_data_path=os.path.join(SCRIPT_DIR, "data", "tmc_properties.csv"),
        )
    else:
        return Configuration(
            task_name="tmqm_mtl",
            mtl_mode=True,
            property_names=TMC_PROPERTY_NAMES_MTL.copy(),
            use_physics_constraint=True,
        )


def get_config_mtl() -> Configuration:
    """Get MTL configuration (7 properties)."""
    return get_config(mode='mtl')


def get_config_single() -> Configuration:
    """Get single-task configuration (HL_Gap only - Phase 1 baseline)."""
    return get_config(mode='single')
