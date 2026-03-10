"""
loss.py - Physics-Informed Multi-Task Loss Functions for RGCN_Metal

Implements:
1. Z-score normalization/denormalization
2. Masked MSE loss (handles NaN values)
3. Physics constraint loss: HL_Gap = LUMO_Energy - HOMO_Energy
4. Combined MTL loss with optional physics constraint

Reference: MTL_APPROACH.md for design rationale
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
from typing import Dict, List, Optional, Tuple

from config import (
    TMC_PROPERTY_NAMES_MTL,
    TMC_PROPERTY_STATS,
    PHYSICS_CONSTRAINT,
)


# =============================================================================
# NORMALIZATION UTILITIES
# =============================================================================

def normalize_targets(
    targets: torch.Tensor,
    property_names: List[str],
    property_stats: Dict[str, Dict],
) -> torch.Tensor:
    """
    Z-score normalize targets: (x - mean) / std

    Args:
        targets: Tensor of shape (batch, num_properties)
        property_names: List of property names in order
        property_stats: Dict with mean/std for each property

    Returns:
        Normalized targets tensor
    """
    normalized = targets.clone()

    for i, prop in enumerate(property_names):
        if prop in property_stats:
            mean = property_stats[prop]['mean']
            std = property_stats[prop]['std']
            # Handle NaN values
            mask = ~torch.isnan(normalized[:, i])
            normalized[mask, i] = (normalized[mask, i] - mean) / std

    return normalized


def denormalize_predictions(
    predictions: torch.Tensor,
    property_names: List[str],
    property_stats: Dict[str, Dict],
) -> torch.Tensor:
    """
    Reverse Z-score normalization: x * std + mean

    Args:
        predictions: Tensor of shape (batch, num_properties)
        property_names: List of property names in order
        property_stats: Dict with mean/std for each property

    Returns:
        Denormalized predictions tensor
    """
    denormalized = predictions.clone()

    for i, prop in enumerate(property_names):
        if prop in property_stats:
            mean = property_stats[prop]['mean']
            std = property_stats[prop]['std']
            denormalized[:, i] = denormalized[:, i] * std + mean

    return denormalized


def get_normalization_tensors(
    property_names: List[str],
    property_stats: Dict[str, Dict],
    device: torch.device = None,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    Get mean and std tensors for vectorized normalization.

    Args:
        property_names: List of property names
        property_stats: Dict with mean/std for each property
        device: Target device

    Returns:
        Tuple of (means tensor, stds tensor)
    """
    means = []
    stds = []

    for prop in property_names:
        if prop in property_stats:
            means.append(property_stats[prop]['mean'])
            stds.append(property_stats[prop]['std'])
        else:
            means.append(0.0)
            stds.append(1.0)

    means = torch.tensor(means, dtype=torch.float32)
    stds = torch.tensor(stds, dtype=torch.float32)

    if device is not None:
        means = means.to(device)
        stds = stds.to(device)

    return means, stds


# =============================================================================
# LOSS FUNCTIONS
# =============================================================================

def masked_mse_loss(
    outputs: torch.Tensor,
    targets: torch.Tensor,
    weights: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """
    Compute MSE loss with NaN masking and optional property weights.

    Args:
        outputs: Model predictions (batch, num_properties)
        targets: Ground truth values (batch, num_properties)
        weights: Optional property weights (num_properties,)

    Returns:
        Scalar loss tensor
    """
    # Ensure 2D tensors
    if outputs.dim() == 1:
        outputs = outputs.unsqueeze(1)
    if targets.dim() == 1:
        targets = targets.unsqueeze(1)

    # Create valid mask (not NaN)
    valid_mask = ~torch.isnan(targets)

    if valid_mask.sum() == 0:
        return torch.tensor(0.0, device=outputs.device, requires_grad=True)

    # Compute squared errors
    diff = outputs - targets
    squared_errors = diff ** 2

    # Apply mask
    masked_errors = torch.where(valid_mask, squared_errors, torch.zeros_like(squared_errors))

    if weights is not None:
        # Broadcast weights to match shape
        weights = weights.view(1, -1).expand_as(masked_errors)
        masked_errors = masked_errors * weights

    # Mean over valid elements
    loss = masked_errors.sum() / valid_mask.sum()

    if torch.isnan(loss) or torch.isinf(loss):
        return torch.tensor(0.0, device=outputs.device, requires_grad=True)

    return loss


def physics_constraint_loss(
    outputs: torch.Tensor,
    gap_idx: int = 0,
    homo_idx: int = 1,
    lumo_idx: int = 2,
) -> torch.Tensor:
    """
    Compute physics constraint loss: HL_Gap should equal (LUMO - HOMO).

    The constraint enforces internal consistency:
        |HL_Gap_pred - (LUMO_pred - HOMO_pred)| should be 0

    Uses L1 loss for stability with outliers.

    Args:
        outputs: Model predictions (batch, num_properties)
        gap_idx: Index of HL_Gap in output
        homo_idx: Index of HOMO_Energy in output
        lumo_idx: Index of LUMO_Energy in output

    Returns:
        Physics constraint loss (scalar)
    """
    if outputs.dim() == 1:
        outputs = outputs.unsqueeze(0)

    gap_pred = outputs[:, gap_idx]
    homo_pred = outputs[:, homo_idx]
    lumo_pred = outputs[:, lumo_idx]

    # The constraint: Gap - (LUMO - HOMO) should be 0
    consistency_error = torch.abs(gap_pred - (lumo_pred - homo_pred))

    return consistency_error.mean()


def mtl_loss(
    outputs: torch.Tensor,
    targets: torch.Tensor,
    property_weights: Optional[torch.Tensor] = None,
    use_physics_constraint: bool = True,
    physics_alpha: float = 0.1,
    gap_idx: int = 0,
    homo_idx: int = 1,
    lumo_idx: int = 2,
) -> Tuple[torch.Tensor, Dict[str, float]]:
    """
    Combined multi-task loss with optional physics constraint.

    Total Loss = MSE_loss + alpha * Physics_Constraint_loss

    Args:
        outputs: Model predictions (batch, num_properties)
        targets: Ground truth values (batch, num_properties)
        property_weights: Optional weights for each property
        use_physics_constraint: Whether to add physics constraint
        physics_alpha: Weight for physics constraint term
        gap_idx, homo_idx, lumo_idx: Property indices for constraint

    Returns:
        Tuple of (total_loss, loss_components_dict)
    """
    # Compute base MSE loss
    mse = masked_mse_loss(outputs, targets, property_weights)

    loss_components = {'mse_loss': mse.item()}

    total_loss = mse

    # Add physics constraint if enabled
    if use_physics_constraint and outputs.shape[1] >= 3:
        physics_loss = physics_constraint_loss(
            outputs, gap_idx, homo_idx, lumo_idx
        )
        total_loss = total_loss + physics_alpha * physics_loss
        loss_components['physics_loss'] = physics_loss.item()
        loss_components['physics_alpha'] = physics_alpha

    loss_components['total_loss'] = total_loss.item()

    return total_loss, loss_components


# =============================================================================
# METRICS
# =============================================================================

def compute_per_property_mae(
    predictions: np.ndarray,
    targets: np.ndarray,
    property_names: List[str],
) -> Dict[str, float]:
    """
    Compute MAE for each property.

    Args:
        predictions: Predictions array (N, num_properties)
        targets: Targets array (N, num_properties)
        property_names: List of property names

    Returns:
        Dict mapping property name to MAE
    """
    mae_dict = {}

    for i, prop in enumerate(property_names):
        mask = ~np.isnan(targets[:, i])
        if mask.sum() > 0:
            mae = np.mean(np.abs(predictions[mask, i] - targets[mask, i]))
            mae_dict[prop] = float(mae)
        else:
            mae_dict[prop] = float('nan')

    return mae_dict


def compute_physics_constraint_satisfaction(
    predictions: np.ndarray,
    gap_idx: int = 0,
    homo_idx: int = 1,
    lumo_idx: int = 2,
    tolerance: float = 0.01,
) -> Dict[str, float]:
    """
    Compute physics constraint satisfaction metrics.

    Args:
        predictions: Predictions array (N, num_properties)
        gap_idx, homo_idx, lumo_idx: Property indices
        tolerance: Tolerance for "satisfied" (default 0.01 eV)

    Returns:
        Dict with constraint metrics
    """
    gap_pred = predictions[:, gap_idx]
    homo_pred = predictions[:, homo_idx]
    lumo_pred = predictions[:, lumo_idx]

    # Compute constraint error: |Gap - (LUMO - HOMO)|
    constraint_error = np.abs(gap_pred - (lumo_pred - homo_pred))

    # Satisfaction rate
    satisfied = constraint_error < tolerance
    satisfaction_rate = satisfied.mean()

    return {
        'constraint_mae': float(np.mean(constraint_error)),
        'constraint_max': float(np.max(constraint_error)),
        'satisfaction_rate': float(satisfaction_rate),
        'tolerance_used': tolerance,
    }


# =============================================================================
# MTL LOSS MODULE (nn.Module wrapper)
# =============================================================================

class MTLLoss(nn.Module):
    """
    PyTorch Module wrapper for multi-task loss.

    Usage:
        loss_fn = MTLLoss(property_names, property_stats, use_physics=True)
        loss, components = loss_fn(predictions, targets)
    """

    def __init__(
        self,
        property_names: List[str] = None,
        property_stats: Dict[str, Dict] = None,
        property_weights: Dict[str, float] = None,
        use_physics_constraint: bool = True,
        physics_alpha: float = 0.1,
        normalize: bool = True,
    ):
        super().__init__()

        self.property_names = property_names or TMC_PROPERTY_NAMES_MTL
        self.property_stats = property_stats or TMC_PROPERTY_STATS
        self.use_physics_constraint = use_physics_constraint
        self.physics_alpha = physics_alpha
        self.normalize = normalize

        # Physics constraint indices
        self.gap_idx = PHYSICS_CONSTRAINT['gap_idx']
        self.homo_idx = PHYSICS_CONSTRAINT['homo_idx']
        self.lumo_idx = PHYSICS_CONSTRAINT['lumo_idx']

        # Property weights
        if property_weights:
            weights = [property_weights.get(p, 1.0) for p in self.property_names]
            self.register_buffer('weights', torch.tensor(weights, dtype=torch.float32))
        else:
            self.weights = None

    def forward(
        self,
        outputs: torch.Tensor,
        targets: torch.Tensor,
    ) -> Tuple[torch.Tensor, Dict[str, float]]:
        """
        Compute MTL loss.

        Args:
            outputs: Model predictions (batch, num_properties)
            targets: Ground truth values (batch, num_properties)

        Returns:
            Tuple of (loss, loss_components_dict)
        """
        return mtl_loss(
            outputs=outputs,
            targets=targets,
            property_weights=self.weights,
            use_physics_constraint=self.use_physics_constraint,
            physics_alpha=self.physics_alpha,
            gap_idx=self.gap_idx,
            homo_idx=self.homo_idx,
            lumo_idx=self.lumo_idx,
        )
