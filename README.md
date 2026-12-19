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

## Ensemble Strategy

The production ensemble uses **best-per-fold selection** from a 3-repeat x 5-fold cross-validation (15 models total). One model is selected per fold — the best across all repeats for that fold — yielding 5 models that each saw a different 80% of the training data. This maximizes diversity in training splits, ensuring the ensemble captures different regions of chemical space rather than converging on the same patterns.

| Model | Repeat | Fold | Val MAE |
|-------|--------|------|---------|
| repeat0_fold0_best.pt | 0 | 0 | 0.009617 |
| repeat1_fold1_best.pt | 1 | 1 | 0.009733 |
| repeat1_fold2_best.pt | 1 | 2 | 0.009732 |
| repeat1_fold4_best.pt | 1 | 4 | 0.009381 |
| repeat2_fold3_best.pt | 2 | 3 | 0.009464 |

All 5 folds and all 3 repeats are represented. The same ensemble is used for the web application, XAI analysis, and all reported test metrics.

### Released checkpoints

The checkpoints are archived on Zenodo (https://zenodo.org/records/20117103, all 15 cross-validation checkpoints, the tmQM inputs and the ablation tasks), because GitHub does not accept files of this size. The repository holds the code, the five selected checkpoints in the table below have the same MD5 checksums as the corresponding Zenodo files, and the web application is hosted at https://huggingface.co/spaces/catenate/tmc-xai-predictor.

The web application loads the five checkpoints above from its `models/` folder (listed in `best_models.json`). They are the checkpoints saved by `stat_val.py` for the cross-validation run in `Result_MTL/cv_results/checkpoints/`, copied without modification. MD5 checksums:

| File | MD5 |
|------|-----|
| `repeat0_fold0_best.pt` | `e812549a8398b7847b34870f620080ad` |
| `repeat1_fold1_best.pt` | `87a5b3dfe96bc548d3b02fc150740203` |
| `repeat1_fold2_best.pt` | `f98460bfb3e80c25fc15e3817e25b433` |
| `repeat1_fold4_best.pt` | `e40ba0167ce943d3e4d6aeaf29cfd6cc` |
| `repeat2_fold3_best.pt` | `d04b263577d0566a898ee3dc142b40f4` |

## Target Properties

| Property | Description | Unit | Test MAE (ensemble) | Test R² (ensemble) |
|----------|-------------|------|----------|---------|
| HL_Gap | HOMO-LUMO gap | Ha | 0.0093 | 0.838 |
| HOMO_Energy | Highest occupied MO | Ha | 0.0073 | 0.964 |
| LUMO_Energy | Lowest unoccupied MO | Ha | 0.0084 | 0.949 |
| Metal_q | Metal partial charge | e | 0.0763 | 0.980 |
| Dipole_M | Dipole moment | Debye | 1.605 | 0.613 |
| Polarizability | Electronic polarizability | a.u. | 19.41 | 0.958 |
| avg_ml_dist | Average M-L distance | Angstrom | 0.0454 | 0.836 |

Metrics are for the five selected checkpoints on the test set (10,097 of 10,099 complexes; JULMIO and SOQYUV do not rebuild with current RDKit and have blank predictions in `Result_MTL/test_predictions.csv`).

## Dataset

Trained on the **tmQM dataset** — 100,703 transition metal complexes spanning 30 metals from the Cambridge Structural Database, with DFT-computed properties at the TPSSh/def2-SVP level (the `group` column of `data/tmc_properties_with_geometry.csv` assigns each complex to a split).

| Split | Complexes |
|-------|-----------|
| Training | 80,550 |
| Validation | 10,054 |
| Test | 10,099 |
| Total | 100,703 |

The splits are random and stratified by metal. The cross-validation models are trained on the training and validation complexes only; the test complexes are used for final evaluation and for the XAI analysis.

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
| `xai_results_comprehensive/` | XAI scenario analysis on held-out test set (best-per-fold model selection, matching web app ensemble) |

## Ablation Study: METAL_COORD Edge Type

The ablation reported in the paper (Table 3) retrains the full ensemble from scratch with every dative metal-ligand bond encoded as a `SINGLE` bond at graph construction (in `build_data.py`, `Chem.rdchem.BondType.DATIVE` maps to `EDGE_TYPES['SINGLE']` instead of `EDGE_TYPES['METAL_COORD']`). The hyperparameters, splits and ensemble size are unchanged, and both ensembles are scored on the same 10,099-complex test set.

**Result**: MAE rises for all seven properties, by 2.9% to 9.2%, and R² falls for all seven.

| Property | Unit | MAE (full) | MAE (no METAL_COORD) | MAE change | R² (full) | R² (no METAL_COORD) | ΔR² |
|---|---|---|---|---|---|---|---|
| HOMO-LUMO Gap | Ha | 0.00934 | 0.00992 | +6.3% | 0.838 | 0.823 | -0.0143 |
| HOMO Energy | Ha | 0.00736 | 0.00767 | +4.2% | 0.964 | 0.962 | -0.0023 |
| LUMO Energy | Ha | 0.00836 | 0.00881 | +5.4% | 0.949 | 0.945 | -0.0037 |
| Metal Charge | e | 0.07739 | 0.08433 | +9.0% | 0.979 | 0.976 | -0.0034 |
| Dipole Moment | Debye | 1.62093 | 1.70324 | +5.1% | 0.606 | 0.578 | -0.0282 |
| Polarizability | a.u. | 19.95682 | 21.79225 | +9.2% | 0.957 | 0.949 | -0.0074 |
| Average M-L Distance | Angstrom | 0.0455 | 0.04684 | +2.9% | 0.835 | 0.827 | -0.0083 |

The comparison is in `Result_MTL/ablation_no_metal_coord/ablation_comparison.csv`, and the summary of the retrained ensemble is in `Result_MTL/ablation_no_metal_coord/ensemble_summary.json`.

## Explainability (XAI)

tmGNN-XAI uses **signed perturbation-based occlusion** — each atom is masked and the change in prediction is measured. This provides causal (not correlational) attribution.

### Prediction–Explanation Agreement

A key concept is **agreement** between the prediction and its explanation. If a complex is predicted to have a property value above the dataset mean, we expect the atom-level attributions to contain predominantly positive contributions — atoms that justify *why* the prediction is high. Conversely, a below-mean prediction should be supported by predominantly negative attributions. When the explanation aligns with the prediction direction, the model is internally consistent: it not only makes a prediction but can justify it. This is quantified via dual criteria — either ≥70% of all node attributions have the expected sign direction, or the mean signed attribution has the expected direction.

### Trustworthiness Scenarios

Predictions are classified into four scenarios based on two axes — **ensemble consensus** (low CV = models agree on the value) and **prediction–explanation agreement** (attributions justify the prediction direction):

- **Scenario A (Trustworthy)**: Low uncertainty (CV < 10%) AND high agreement — the ensemble agrees and the explanation is consistent
- **Scenario B (Overconfident)**: Low uncertainty but low agreement — models agree on a value but the explanation does not support it
- **Scenario C (Underconfident)**: High uncertainty but high agreement — models disagree but individual explanations are internally consistent
- **Scenario D (Unreliable)**: High uncertainty and low agreement — neither the prediction nor the explanation is reliable

### Ordinal Validation

The scenario framework is validated by comparing prediction accuracy (MAE) across scenarios on the held-out test set (10,099 complexes). Confident predictions (Scenarios A+B) consistently have lower MAE than uncertain predictions (C+D), confirming that ensemble disagreement is a reliable indicator of prediction quality:

| Property | MAE (A+B) | MAE (C+D) | C+D / A+B Ratio |
|----------|-----------|-----------|-----------------|
| HL_Gap | 0.0088 Ha | 0.0218 Ha | 2.5x |
| HOMO_Energy | 0.0070 Ha | 0.0137 Ha | 2.0x |
| LUMO_Energy | 0.0078 Ha | 0.0176 Ha | 2.3x |
| Metal_q | 0.0821 e | 0.0585 e | 0.7x* |
| Dipole_M | 1.40 Debye | 2.28 Debye | 1.6x |
| Polarizability | 17.6 a.u. | 42.3 a.u. | 2.4x |
| avg_ml_dist | 0.044 Å | — | — |

For 5 of 7 properties, C+D predictions are 1.6–2.5x worse than A+B. The exception is Metal_q (*), where the inverted ratio reflects an inherent SMILES information bottleneck: metal charge depends on oxidation state, spin multiplicity, and 3D geometry — information not encoded in SMILES. Late transition metals (Pd, Pt, Au) show particularly high uncertainty for this property.

## Provenance

Values in this repository are recomputed from the released checkpoints and data files, and the tables list the file that produced each number. Where a value differs slightly from the printed paper, this repository is the reference version.

| Item | Source |
|------|--------|
| Raw data | tmQM (Balcells and Skjelstad, 2020); processed by `preprocess_tmqm_full.py` into `data/tmc_properties_with_geometry.csv` |
| Splits | `group` column of the CSV (training 80,550, validation 10,054, test 10,099) |
| Energies | Hartree (HL_Gap, HOMO_Energy, LUMO_Energy) |
| Test metrics | `final_eval.py` (five-model ensemble), summarised in `Result_MTL/ensemble_summary.json`; per-complex values in `Result_MTL/test_predictions.csv` |
| XAI scenario analysis | `xai_multiproperty_comprehensive.py` on the 10,099 test complexes, written to `Result_MTL/xai_results_comprehensive/` |
| Trust cutoffs | Ensemble CV below 0.10 and agreement of at least 0.70, fixed constants in `xai.py` |
| Not included | Large graph files in `output/` are rebuilt by `prep_data.py` |

## Citation

Abdulmujeeb T. Onawole; tmGNN-XAI: An Explainable Graph Neural Network Tool for Predicting Electronic Properties of Transition Metal Complexes from SMILES. *J. Chem. Inf. Model.* 27 July 2026; 66 (14): 8059–8075. https://doi.org/10.1021/acs.jcim.6c01047

```bibtex
@article{onawole2026tmgnn,
  title   = {tmGNN-XAI: An Explainable Graph Neural Network Tool for Predicting
             Electronic Properties of Transition Metal Complexes from SMILES},
  author  = {Onawole, Abdulmujeeb T.},
  journal = {Journal of Chemical Information and Modeling},
  volume  = {66},
  number  = {14},
  pages   = {8059--8075},
  year    = {2026},
  doi     = {10.1021/acs.jcim.6c01047}
}
```

## License

MIT License
