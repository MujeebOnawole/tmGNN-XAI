"""
Inference-time ablation: replace METAL_COORD edges with SINGLE edges.

Tests whether the METAL_COORD-specific learned weights contribute to accuracy
by swapping edge type 3->0 at inference time and comparing MAE.

No retraining required -- uses existing trained ensemble.
Rebuilds test graphs from CSV (no .pt file dependency).
Outputs: ablation_results.json with per-property MAE comparison.
"""

import sys
import os
import json
import copy
import torch
import numpy as np
import pandas as pd
from pathlib import Path
from torch_geometric.loader import DataLoader
from sklearn.metrics import mean_absolute_error, r2_score

# Add project root to path
PROJECT_ROOT = Path(r"C:\Users\uqaonawo\OneDrive - The University of Queensland"
                    r"\Documents\Codes_Repo\RGCN_MOF\Transiton_metal_complex")
sys.path.insert(0, str(PROJECT_ROOT))

from config import get_config, EDGE_TYPES
from model import RGCNMetal
from build_data import construct_tmc_graph
from final_eval import load_ensemble

PROPERTIES = ['HL_Gap', 'HOMO_Energy', 'LUMO_Energy', 'Metal_q',
              'Dipole_M', 'Polarizability', 'avg_ml_dist']
UNITS = ['Ha', 'Ha', 'Ha', 'e', 'Debye', 'a.u.', 'A']


def build_test_graphs(csv_path, property_names):
    """Build PyG graphs for test set from raw CSV."""
    df = pd.read_csv(csv_path)
    test_df = df[df['group'] == 'test'].reset_index(drop=True)
    print(f"Building graphs for {len(test_df)} test complexes...")

    graphs = []
    failed = 0
    for idx, row in test_df.iterrows():
        try:
            g = construct_tmc_graph(
                smiles=row['smiles'],
                metal_type=row['metal_type'],
                q=row.get('q', None),
                S=row.get('S', None),
                mnd=row.get('mnd', None),
            )
            # Assign labels
            y_vals = [float(row[p]) for p in property_names]
            g.y = torch.tensor(y_vals, dtype=torch.float32)
            graphs.append(g)
        except Exception as e:
            failed += 1
            if failed <= 5:
                print(f"  Failed {row.get('csd_code', idx)}: {e}")

    print(f"Built {len(graphs)} graphs ({failed} failed)")
    return graphs


def predict_with_edge_swap(models, test_graphs, device, swap_to=0):
    """
    Run ensemble inference, optionally swapping METAL_COORD (3) -> swap_to.

    Returns:
        preds: (n_samples, n_properties) numpy array
        targets: (n_samples, n_properties) numpy array
        n_edges_swapped: total count of edges swapped
    """
    if swap_to is not None:
        graphs = []
        total_swapped = 0
        for g in test_graphs:
            g_new = copy.copy(g)
            et = g.edge_type.clone()
            mask = et == EDGE_TYPES['METAL_COORD']  # type 3
            total_swapped += mask.sum().item()
            et[mask] = swap_to
            g_new.edge_type = et
            graphs.append(g_new)
    else:
        graphs = test_graphs
        total_swapped = 0

    loader = DataLoader(graphs, batch_size=32, shuffle=False)
    num_props = len(PROPERTIES)

    all_preds = []
    all_targets = []

    with torch.no_grad():
        for batch in loader:
            batch = batch.to(device)
            model_preds = []
            for model in models:
                preds = model(batch)
                if preds.dim() == 1:
                    preds = preds.unsqueeze(1)
                model_preds.append(preds.cpu().numpy())
            ensemble_pred = np.mean(model_preds, axis=0)
            all_preds.append(ensemble_pred)

            targets = batch.y
            if targets.dim() == 1 and num_props > 1:
                targets = targets.view(-1, num_props)
            elif targets.dim() == 1:
                targets = targets.unsqueeze(1)
            all_targets.append(targets.cpu().numpy())

    return (np.concatenate(all_preds, axis=0),
            np.concatenate(all_targets, axis=0),
            total_swapped)


def main():
    print("=" * 60)
    print("INFERENCE-TIME ABLATION: METAL_COORD -> SINGLE")
    print("=" * 60)

    config = get_config(mode='mtl')
    device = torch.device('cpu')  # CPU is fine for inference

    # Build test graphs from CSV
    csv_path = PROJECT_ROOT / "data" / "tmc_properties_with_geometry.csv"
    test_graphs = build_test_graphs(csv_path, config.property_names)
    print(f"Test set: {len(test_graphs)} complexes")

    # Count METAL_COORD edges in test set
    n_metal_coord = sum((g.edge_type == 3).sum().item() for g in test_graphs)
    n_total_edges = sum(g.edge_type.shape[0] for g in test_graphs)
    print(f"METAL_COORD edges: {n_metal_coord:,} / {n_total_edges:,} "
          f"({100*n_metal_coord/n_total_edges:.1f}%)")

    # Load ensemble (results are in Result_MTL/, not output/)
    result_dir = PROJECT_ROOT / "Result_MTL"
    node_feature_dim = test_graphs[0].x.shape[1]
    hp_path = result_dir / 'best_hyperparameters.json'
    hp = json.load(open(hp_path)) if hp_path.exists() else {}
    checkpoints_dir = result_dir / 'cv_results' / 'checkpoints'
    models = load_ensemble(str(checkpoints_dir), config, hp, device, node_feature_dim, top_k=5)

    # === Baseline: original edges ===
    print("\nRunning baseline (original edges)...")
    preds_base, targets, _ = predict_with_edge_swap(models, test_graphs, device, swap_to=None)

    # === Ablation: METAL_COORD -> SINGLE ===
    print("Running ablation (METAL_COORD -> SINGLE)...")
    preds_ablated, _, n_swapped = predict_with_edge_swap(models, test_graphs, device, swap_to=0)

    # === Compute metrics ===
    results = {
        'description': 'Inference-time ablation: METAL_COORD edges replaced with SINGLE edges',
        'n_test': len(test_graphs),
        'n_metal_coord_edges': n_metal_coord,
        'n_total_edges': n_total_edges,
        'pct_metal_coord': round(100 * n_metal_coord / n_total_edges, 1),
        'per_property': {},
    }

    print(f"\n{'Property':<16} {'Baseline MAE':>14} {'Ablated MAE':>14} {'Delta MAE':>10} {'% Increase':>12} {'Delta R2':>10}")
    print("-" * 80)

    for i, (prop, unit) in enumerate(zip(PROPERTIES, UNITS)):
        y_true = targets[:, i]
        y_base = preds_base[:, i]
        y_abl = preds_ablated[:, i]

        mae_base = mean_absolute_error(y_true, y_base)
        mae_abl = mean_absolute_error(y_true, y_abl)
        r2_base = r2_score(y_true, y_base)
        r2_abl = r2_score(y_true, y_abl)

        delta_mae = mae_abl - mae_base
        pct_increase = 100 * delta_mae / mae_base if mae_base > 0 else 0
        delta_r2 = r2_abl - r2_base

        results['per_property'][prop] = {
            'unit': unit,
            'mae_baseline': round(float(mae_base), 6),
            'mae_ablated': round(float(mae_abl), 6),
            'delta_mae': round(float(delta_mae), 6),
            'pct_increase': round(float(pct_increase), 2),
            'r2_baseline': round(float(r2_base), 4),
            'r2_ablated': round(float(r2_abl), 4),
            'delta_r2': round(float(delta_r2), 4),
        }

        print(f"{prop:<16} {mae_base:>10.4f} {unit:<3} {mae_abl:>10.4f} {unit:<3} "
              f"{delta_mae:>+9.4f} {pct_increase:>+10.1f}% {delta_r2:>+9.4f}")

    # Save
    out_path = PROJECT_ROOT / "manuscript" / "ablation_results.json"
    with open(out_path, 'w') as f:
        json.dump(results, f, indent=2)
    print(f"\nResults saved to: {out_path}")


if __name__ == '__main__':
    main()
