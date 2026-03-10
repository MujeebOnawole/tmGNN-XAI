# tmGNN-XAI: Explainable Graph Neural Network for Transition Metal Complexes

A Relational Graph Convolutional Network (RGCN) with perturbation-based explainability for predicting electronic, chemical, and structural properties of transition metal complexes (TMCs) directly from SMILES strings.

## Highlights

- **SMILES-only input**: No 3D coordinates or DFT calculations required
- **Coordination-aware**: Dedicated `METAL_COORD` edge type encodes dative M-L bonds as an inductive bias
- **Multi-task learning**: Predicts 7 DFT-computed properties simultaneously
- **Physics-constrained**: Enforces HL_Gap = LUMO - HOMO via auxiliary loss (100% satisfaction)
- **Perturbation-based XAI**: Signed atom occlusion reveals which atoms drive each prediction, with Scenario A/B/C/D trustworthiness framework
- **Substructure decomposition**: Attributions grouped into Metal, Donor, Ring, Linker, and Substituent roles

## Architecture

```
SMILES --> Graph Construction --> RGCN (4 edge types) --> Shared layers --> 7 Task heads
               |                        |
               |  Node features:        |  Edge types:
               |  - Element one-hot     |  - SINGLE (0)
               |  - Atomic properties   |  - DOUBLE (1)
               |  - Metal features      |  - TRIPLE (2)
               |    (group, period,     |  - METAL_COORD (3)
               |     q, S, MND)         |
               |  Total: 100 dims       |
```

The RGCN uses relation-specific weight matrices for each edge type, allowing the model to learn distinct message-passing functions for covalent bonds versus coordination bonds.

## Target Properties

| Property | Description | Unit | Test MAE | Test R² |
|----------|-------------|------|----------|---------|
| HL_Gap | HOMO-LUMO gap | eV | 0.0093 | 0.838 |
| HOMO_Energy | Highest occupied MO | eV | 0.0074 | 0.964 |
| LUMO_Energy | Lowest unoccupied MO | eV | 0.0084 | 0.949 |
| Metal_q | Metal partial charge | e | 0.0774 | 0.979 |
| Dipole_M | Dipole moment | Debye | 1.6209 | 0.606 |
| Polarizability | Electronic polarizability | a.u. | 19.96 | 0.957 |
| avg_ml_dist | Average M-L distance | Angstrom | 0.0455 | 0.835 |

## Dataset

Trained on the **tmQM dataset** — 86,665 transition metal complexes spanning 30 metals from the Cambridge Structural Database, with DFT-computed properties at the TPSSh/def2-SVP level.

**Reference**: Balcells, D. & Skjelstad, B.B. (2020). *J. Chem. Inf. Model.*, 60, 6135-6146. [DOI: 10.1021/acs.jcim.0c01041](https://doi.org/10.1021/acs.jcim.0c01041)

The clean training dataset (`data/tmc_properties_with_geometry.csv`) is included in this repository.

## Installation

```bash
git clone https://github.com/MujeebOnawole/tmGNN-XAI.git
cd tmGNN-XAI

# Create environment
conda create -n tmgnn python=3.10
conda activate tmgnn

# Install PyTorch (adjust CUDA version as needed)
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu118

# Install PyTorch Geometric
pip install torch-geometric

# Install remaining dependencies
pip install rdkit pandas numpy scikit-learn optuna tqdm
```

## Pipeline

```bash
# 1. Preprocess tmQM data
python preprocess_tmqm_full.py

# 2. Build molecular graphs
python prep_data.py --mode mtl --force_rebuild

# 3. Hyperparameter optimization (Optuna, 25 trials)
python hyper.py --mode mtl --n_trials 25

# 4. Statistical validation (3 repeats x 5 folds)
python stat_val.py --mode mtl --n_repeats 3 --n_folds 5

# 5. Final ensemble evaluation (top 5 models)
python final_eval.py --mode mtl --top_k 5

# 6. XAI analysis on test set
python xai_multiproperty_comprehensive.py --mode mtl --top_k 5 --split test --cuda
```

## Scripts

| Script | Purpose |
|--------|---------|
| `config.py` | Configuration: metal types, properties, hyperparameter search space |
| `preprocess_tmqm.py` | Basic tmQM preprocessing |
| `preprocess_tmqm_full.py` | Full preprocessing with SMILES validation, M-L distances, splits |
| `prep_data.py` | Build PyTorch Geometric graphs from preprocessed CSV |
| `build_data.py` | Graph construction: node features, edge types, metal encoding |
| `model.py` | RGCN architecture with relation-specific convolutions |
| `loss.py` | Multi-task loss with inverse-variance weighting + physics constraint |
| `data_module.py` | DataLoader and train/val/test split utilities |
| `train.py` | Single model training loop |
| `hyper.py` | Optuna hyperparameter optimization |
| `stat_val.py` | Stratified k-fold cross-validation |
| `final_eval.py` | Ensemble evaluation on held-out test set |
| `predict.py` | Batch inference on new SMILES |
| `extract_ml_distances.py` | Metal-ligand distance extraction from XYZ files |
| `xai.py` | Base perturbation-based explainability |
| `xai_multiproperty.py` | Multi-property XAI analysis |
| `xai_multiproperty_comprehensive.py` | Comprehensive XAI with scenario framework and design rules |

## Results

Results from training are stored in `Result_MTL/`:

| File | Contents |
|------|----------|
| `best_hyperparameters.json` | Optuna-optimized hyperparameters |
| `cv_summary.json` | Cross-validation statistics (3x5 CV) |
| `ensemble_summary.json` | Final test set ensemble metrics |
| `xai_results_comp_test_set/` | XAI scenario analysis on held-out test set |
| `xai_results/` | XAI analysis on full dataset |

## Explainability (XAI)

tmGNN-XAI uses **signed perturbation-based occlusion** — each atom is masked and the change in prediction is measured. This provides causal (not correlational) attribution.

Attributions are classified into trustworthiness scenarios:
- **Scenario A (Trustworthy)**: Low ensemble uncertainty (CV < 10%) AND high XAI agreement (>= 70%)
- **Scenario B**: Low uncertainty but low agreement
- **Scenario C**: High uncertainty but high agreement
- **Scenario D**: High uncertainty and low agreement

## Citation

```bibtex
@article{onawole2026tmgnn,
  title={tmGNN-XAI: An Explainable Graph Neural Network Tool for Predicting
         Properties of Transition Metal Complexes from SMILES},
  author={Onawole, Abdulmujeeb T.},
  year={2026}
}
```

## License

MIT License
