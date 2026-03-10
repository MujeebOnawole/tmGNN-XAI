"""
hyper.py - Hyperparameter Tuning for tmQM RGCN_Metal using Optuna (Pure PyTorch)

Supports both single-task (HL_Gap) and multi-task (7 properties) modes.
MTL mode includes physics constraint: HL_Gap = LUMO - HOMO

Usage:
    python hyper.py --mode mtl --n_trials 25
    python hyper.py --mode single --n_trials 25
"""

import os
import json
import argparse
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from torch_geometric.nn import RGCNConv, global_mean_pool
from torch_geometric.loader import DataLoader
from sklearn.model_selection import KFold
from datetime import datetime
import logging
import pandas as pd

try:
    import optuna
    from optuna.trial import Trial
except ImportError:
    raise ImportError("optuna is required. Install with: pip install optuna")

from config import Configuration, get_config, TMC_PROPERTY_NAMES, TMC_PROPERTY_STATS, TMC_PROPERTY_WEIGHTS
from loss import mtl_loss, masked_mse_loss, compute_per_property_mae

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)


# ==============================================================================
# Pure PyTorch Model (no pytorch_lightning)
# ==============================================================================

class RGCNMetalPure(nn.Module):
    """
    Pure PyTorch RGCN model for Transition Metal Complexes.

    4 edge types: SINGLE, DOUBLE, TRIPLE, METAL_COORD
    """

    def __init__(
        self,
        node_feature_dim: int = 100,
        hidden_dim: int = 128,
        num_conv_layers: int = 3,
        num_edge_types: int = 4,
        dropout: float = 0.2,
        num_properties: int = 1,
    ):
        super().__init__()

        # Input projection
        self.input_proj = nn.Sequential(
            nn.Linear(node_feature_dim, hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout)
        )

        # RGCN convolution layers
        self.convs = nn.ModuleList()
        self.norms = nn.ModuleList()

        for _ in range(num_conv_layers):
            self.convs.append(
                RGCNConv(hidden_dim, hidden_dim, num_relations=num_edge_types, aggr='mean')
            )
            self.norms.append(nn.LayerNorm(hidden_dim))

        self.dropout = nn.Dropout(dropout)

        # Output head
        self.output_head = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim // 2, num_properties)
        )

    def forward(self, data):
        """Forward pass."""
        x = data.x
        edge_index = data.edge_index
        # Use edge_type (1D indices), not edge_attr (2D one-hot)
        edge_type = data.edge_type if hasattr(data, 'edge_type') and data.edge_type is not None else None
        batch = data.batch

        # Input projection
        x = self.input_proj(x)

        # Graph convolutions with residual connections
        for conv, norm in zip(self.convs, self.norms):
            x_res = x
            x = conv(x, edge_index, edge_type)
            x = norm(x)
            x = F.relu(x)
            x = self.dropout(x)
            x = x + x_res  # Residual connection

        # Global pooling
        x = global_mean_pool(x, batch)

        # Output
        out = self.output_head(x)
        return out


# ==============================================================================
# Training Functions
# ==============================================================================

class EarlyStopping:
    """Early stopping handler."""

    def __init__(self, patience: int = 10, min_delta: float = 1e-4):
        self.patience = patience
        self.min_delta = min_delta
        self.counter = 0
        self.best_score = None
        self.early_stop = False

    def __call__(self, val_loss: float) -> bool:
        score = -val_loss

        if self.best_score is None:
            self.best_score = score
        elif score < self.best_score + self.min_delta:
            self.counter += 1
            if self.counter >= self.patience:
                self.early_stop = True
        else:
            self.best_score = score
            self.counter = 0

        return self.early_stop


def train_epoch(model, train_loader, optimizer, device, config=None, property_weights=None):
    """
    Train for one epoch with optional MTL loss.

    Args:
        model: RGCN model
        train_loader: Training data loader
        optimizer: Optimizer
        device: torch device
        config: Configuration object (for MTL settings)
        property_weights: Tensor of inverse-variance weights for each property

    Returns:
        Average training loss
    """
    model.train()
    total_loss = 0
    n_batches = 0

    # MTL settings
    use_mtl = config is not None and config.mtl_mode
    use_physics = use_mtl and config.use_physics_constraint
    physics_alpha = config.physics_alpha if config and hasattr(config, 'physics_alpha') else 0.1

    num_properties = len(config.property_names) if config else 1

    for batch in train_loader:
        batch = batch.to(device)
        targets = batch.y

        optimizer.zero_grad()
        outputs = model(batch)

        # Reshape targets from [batch_size * num_props] to [batch_size, num_props]
        # PyG concatenates y tensors when batching
        if targets.dim() == 1 and num_properties > 1:
            targets = targets.view(-1, num_properties)
        elif targets.dim() == 1:
            targets = targets.unsqueeze(1)

        # Handle model output shape
        if outputs.dim() == 1:
            outputs = outputs.unsqueeze(1)

        # Use MTL loss if enabled
        if use_mtl:
            loss, _ = mtl_loss(
                outputs, targets,
                property_weights=property_weights,
                use_physics_constraint=use_physics,
                physics_alpha=physics_alpha,
            )
        else:
            loss = masked_mse_loss(outputs, targets, weights=property_weights)

        if loss.requires_grad:
            loss.backward()
            optimizer.step()

        total_loss += loss.item()
        n_batches += 1

    return total_loss / n_batches if n_batches > 0 else float('inf')


def validate(model, val_loader, device, config=None):
    """
    Validate model and return MAE.

    Args:
        model: RGCN model
        val_loader: Validation data loader
        device: torch device
        config: Configuration object (for property names)

    Returns:
        Primary property MAE (for Optuna optimization)
    """
    model.eval()
    all_preds = []
    all_targets = []
    num_properties = len(config.property_names) if config else 1

    with torch.no_grad():
        for batch in val_loader:
            batch = batch.to(device)
            targets = batch.y
            outputs = model(batch)

            # Reshape targets from [batch_size * num_props] to [batch_size, num_props]
            if targets.dim() == 1 and num_properties > 1:
                targets = targets.view(-1, num_properties)
            elif targets.dim() == 1:
                targets = targets.unsqueeze(1)

            # Handle model output shape
            if outputs.dim() == 1:
                outputs = outputs.unsqueeze(1)

            all_preds.append(outputs.cpu().numpy())
            all_targets.append(targets.cpu().numpy())

    if len(all_preds) == 0:
        return float('inf')

    all_preds = np.concatenate(all_preds, axis=0)
    all_targets = np.concatenate(all_targets, axis=0)

    # Compute per-property MAE if config provided
    if config is not None and hasattr(config, 'property_names'):
        mae_dict = compute_per_property_mae(all_preds, all_targets, config.property_names)
        # Return NORMALIZED average MAE across all properties for true MTL optimization
        # Normalize by property std so all properties contribute equally regardless of scale
        # (HL_Gap ~0.03 std vs Polarizability ~89 std)
        normalized_maes = []
        for prop_name, mae_val in mae_dict.items():
            if hasattr(config, 'property_stats') and prop_name in config.property_stats:
                prop_std = config.property_stats[prop_name].get('std', 1.0)
                normalized_maes.append(mae_val / prop_std)
            else:
                normalized_maes.append(mae_val)  # Fallback to raw MAE
        avg_normalized_mae = np.mean(normalized_maes)
        return avg_normalized_mae
    else:
        # Fallback: compute MAE for first property only
        mask = ~np.isnan(all_targets[:, 0])
        if mask.sum() == 0:
            return float('inf')
        mae = np.mean(np.abs(all_preds[mask, 0] - all_targets[mask, 0]))
        return mae


# ==============================================================================
# Optuna Objective
# ==============================================================================

def objective(trial: Trial, config: Configuration, graphs, meta_df, device, node_feature_dim: int,
              property_weights: torch.Tensor = None) -> float:
    """Optuna objective function."""

    # Sample hyperparameters
    hidden_dim = trial.suggest_categorical('hidden_dim', [64, 128, 256])
    num_conv_layers = trial.suggest_int('num_conv_layers', 2, 5)
    dropout = trial.suggest_float('dropout', 0.1, 0.4)
    learning_rate = trial.suggest_float('learning_rate', 1e-4, 1e-2, log=True)
    weight_decay = trial.suggest_float('weight_decay', 1e-6, 1e-3, log=True)
    batch_size = trial.suggest_categorical('batch_size', [16, 32, 64])

    # Get train+val indices (exclude test)
    train_val_mask = meta_df['group'].isin(['training', 'validation'])
    train_val_indices = meta_df[train_val_mask].index.tolist()
    train_val_indices = [i for i in train_val_indices if i < len(graphs)]

    # Debug: Check labels in train+val set
    if trial.number == 0:
        labels_check = [graphs[i].y.tolist() for i in train_val_indices[:10]]
        valid_count = sum(1 for i in train_val_indices if not torch.isnan(graphs[i].y).all())
        logger.info(f"Train+val indices: {len(train_val_indices)}, with valid labels: {valid_count}")
        logger.info(f"Sample train+val labels: {labels_check}")

    # K-Fold cross-validation
    n_splits = 3
    kfold = KFold(n_splits=n_splits, shuffle=True, random_state=42)

    fold_maes = []

    for fold, (train_fold_idx, val_fold_idx) in enumerate(kfold.split(train_val_indices)):
        train_idx = [train_val_indices[i] for i in train_fold_idx]
        val_idx = [train_val_indices[i] for i in val_fold_idx]

        train_graphs = [graphs[i] for i in train_idx]
        val_graphs = [graphs[i] for i in val_idx]

        train_loader = DataLoader(train_graphs, batch_size=batch_size, shuffle=True)
        val_loader = DataLoader(val_graphs, batch_size=batch_size, shuffle=False)

        # Create model (use auto-detected node_feature_dim, not config)
        model = RGCNMetalPure(
            node_feature_dim=node_feature_dim,
            hidden_dim=hidden_dim,
            num_conv_layers=num_conv_layers,
            num_edge_types=config.num_edge_types,
            dropout=dropout,
            num_properties=len(config.property_names),
        ).to(device)

        optimizer = optim.Adam(model.parameters(), lr=learning_rate, weight_decay=weight_decay)
        early_stopping = EarlyStopping(patience=10)

        # Training loop
        max_epochs = 50
        best_mae = float('inf')

        for epoch in range(max_epochs):
            train_loss = train_epoch(model, train_loader, optimizer, device, config=config,
                                    property_weights=property_weights)
            val_mae = validate(model, val_loader, device, config=config)

            if val_mae < best_mae:
                best_mae = val_mae

            if early_stopping(val_mae):
                break

            # Optuna pruning
            trial.report(val_mae, epoch)
            if trial.should_prune():
                raise optuna.TrialPruned()

        fold_maes.append(best_mae)

    return np.mean(fold_maes)


# ==============================================================================
# Main
# ==============================================================================

def run_hyperparameter_search(config: Configuration, n_trials: int = 25):
    """Run hyperparameter search."""

    graphs_path = os.path.join(config.output_dir, f"{config.task_name}_graphs.pt")
    meta_path = os.path.join(config.output_dir, f"{config.task_name}_meta.csv")

    if not os.path.exists(graphs_path):
        raise FileNotFoundError(f"Graphs not found: {graphs_path}. Run prep_data.py first.")

    # Load data
    logger.info(f"Loading graphs from {graphs_path}")
    graphs = torch.load(graphs_path)

    # Auto-detect node feature dimension from actual data
    node_feature_dim = graphs[0].x.shape[1]

    # Diagnostic output to confirm correct graphs
    logger.info("="*60)
    logger.info("GRAPH DATA DIAGNOSTICS")
    logger.info("="*60)
    logger.info(f"Graphs file: {graphs_path}")
    logger.info(f"Number of graphs: {len(graphs)}")
    logger.info(f"Node feature dimension: {node_feature_dim}")

    # Sample graph statistics
    sample_graph = graphs[0]
    logger.info(f"Sample graph - nodes: {sample_graph.x.shape[0]}, edges: {sample_graph.edge_index.shape[1]}")
    if hasattr(sample_graph, 'edge_type'):
        logger.info(f"Sample graph - edge_type shape: {sample_graph.edge_type.shape}")
        logger.info(f"Sample graph - unique edge types: {torch.unique(sample_graph.edge_type).tolist()}")

    # Check a few graphs for consistency
    dims = [g.x.shape[1] for g in graphs[:10]]
    logger.info(f"Feature dims (first 10 graphs): {dims}")
    logger.info("="*60)

    logger.info(f"Loading metadata from {meta_path}")
    meta_df = pd.read_csv(meta_path)

    # Check if graphs already have labels (from prep_data.py)
    logger.info(f"Property names: {config.property_names}")
    logger.info(f"Metadata columns: {list(meta_df.columns)}")

    # Check if labels exist in graphs
    if hasattr(graphs[0], 'y') and graphs[0].y is not None and not torch.isnan(graphs[0].y).all():
        logger.info("Labels already present in graph objects - using existing labels")
        valid_labels = sum(1 for g in graphs if hasattr(g, 'y') and g.y is not None and not torch.isnan(g.y).all())
        logger.info(f"Graphs with valid labels: {valid_labels}/{len(graphs)}")
    else:
        # Load from metadata if not in graphs
        logger.info("Loading labels from metadata CSV...")
        valid_labels = 0
        nan_labels = 0
        for i, graph in enumerate(graphs):
            if i < len(meta_df):
                labels = []
                for prop in config.property_names:
                    if prop in meta_df.columns:
                        val = meta_df.iloc[i][prop]
                        labels.append(float(val) if pd.notna(val) else float('nan'))
                        if pd.notna(val):
                            valid_labels += 1
                        else:
                            nan_labels += 1
                    else:
                        labels.append(float('nan'))
                        nan_labels += 1
                graph.y = torch.tensor(labels, dtype=torch.float32)
        logger.info(f"Labels assigned: {valid_labels} valid, {nan_labels} NaN")

    # Check sample labels
    sample_labels = [graphs[i].y.tolist() for i in range(min(5, len(graphs)))]
    logger.info(f"Sample labels (first 5): {sample_labels}")

    # Device
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    logger.info(f"Using device: {device}")

    # Create inverse-variance property weights tensor
    # This ensures each property contributes equally to the loss regardless of scale
    if config.mtl_mode:
        weights_list = [TMC_PROPERTY_WEIGHTS.get(prop, 1.0) for prop in config.property_names]
        property_weights = torch.tensor(weights_list, dtype=torch.float32, device=device)
        logger.info(f"\nInverse-variance property weights (normalized):")
        for prop, w in zip(config.property_names, weights_list):
            logger.info(f"  {prop}: {w:.4f}")
    else:
        property_weights = None

    # Create study
    study = optuna.create_study(
        direction='minimize',
        study_name='rgcn_tmc_hp',
        pruner=optuna.pruners.MedianPruner(n_startup_trials=5, n_warmup_steps=10)
    )

    # Optimize
    logger.info(f"\nStarting hyperparameter search with {n_trials} trials...")
    logger.info(f"Dataset: {len(graphs)} graphs")

    study.optimize(
        lambda trial: objective(trial, config, graphs, meta_df, device, node_feature_dim, property_weights),
        n_trials=n_trials,
        show_progress_bar=True
    )

    # Results
    logger.info("\n" + "="*60)
    logger.info("HYPERPARAMETER SEARCH RESULTS")
    logger.info("="*60)
    logger.info(f"Best trial: {study.best_trial.number}")
    logger.info(f"Best val MAE: {study.best_value:.4f} eV")
    logger.info(f"Best hyperparameters:")
    for key, value in study.best_params.items():
        logger.info(f"  {key}: {value}")

    # Save results
    results_dir = os.path.join(config.output_dir, 'hyper_results')
    os.makedirs(results_dir, exist_ok=True)

    # Save best hyperparameters (include auto-detected node_feature_dim)
    best_params = study.best_params.copy()
    best_params['best_mae'] = study.best_value
    best_params['node_feature_dim'] = node_feature_dim

    best_hp_path = os.path.join(results_dir, 'best_hyperparameters.json')
    with open(best_hp_path, 'w') as f:
        json.dump(best_params, f, indent=2)
    logger.info(f"Best hyperparameters saved to {best_hp_path}")

    # Also save to main output dir
    with open(os.path.join(config.output_dir, 'best_hyperparameters.json'), 'w') as f:
        json.dump(best_params, f, indent=2)

    # Save all trials
    trials_path = os.path.join(results_dir, 'all_trials.json')
    trials_data = []
    for trial in study.trials:
        if trial.state.name == 'COMPLETE':
            trials_data.append({
                'number': trial.number,
                'value': trial.value,
                'params': trial.params,
            })
    with open(trials_path, 'w') as f:
        json.dump(trials_data, f, indent=2)

    return study.best_params


def main():
    parser = argparse.ArgumentParser(description='Hyperparameter tuning for tmQM RGCN_Metal')
    parser.add_argument('--mode', type=str, default='mtl', choices=['mtl', 'single'],
                        help='mtl: 7 properties with physics constraint, single: HL_Gap only')
    parser.add_argument('--n_trials', type=int, default=25, help='Number of trials')
    parser.add_argument('--output_dir', type=str, default=None)
    parser.add_argument('--no_physics', action='store_true',
                        help='Disable physics constraint (MTL mode only)')
    args = parser.parse_args()

    config = get_config(mode=args.mode)

    if args.output_dir:
        config.output_dir = args.output_dir

    if args.no_physics:
        config.use_physics_constraint = False

    logger.info(f"=" * 60)
    logger.info(f"RGCN_Metal Hyperparameter Tuning")
    logger.info(f"=" * 60)
    logger.info(f"Mode: {args.mode.upper()}")
    logger.info(f"Properties: {config.property_names}")
    logger.info(f"Physics constraint: {config.use_physics_constraint}")
    logger.info(f"Output dir: {config.output_dir}")
    logger.info(f"Start time: {datetime.now()}")

    best_params = run_hyperparameter_search(config, args.n_trials)

    logger.info(f"\nBest hyperparameters: {best_params}")
    logger.info(f"End time: {datetime.now()}")


if __name__ == '__main__':
    main()
