# Machine-Learning Workflow for Catalyst-Space Similarity Mapping

This directory contains the machine-learning workflow used to evaluate whether generated, unlabeled 3D catalyst structures can provide useful structural references for small-data enantioselectivity prediction.

The workflow combines:

- experimentally labeled asymmetric hydrogenation data;
- 21 catalyst 3D descriptors;
- a fixed library of generated, unlabeled catalyst structures;
- catalyst-space similarity (SIM) features;
- substrate Morgan fingerprints; and
- XGBoost regression for prediction of `ABS_delta_G`.

Two main scripts are included:

- `xgboost_model__similarity_mapping.py` — model evaluation, catalyst-grouped cross-validation, SIM/no-SIM comparison, coverage analysis, and repeated GroupShuffleSplit evaluation.
- `predict_generated_catalysts_for_substrate.py` — final model training on all valid labeled data followed by prediction and ranking of generated catalysts for a selected substrate.

## Directory Contents

A typical directory layout is:

```text
ML/
├── README.md
├── xgboost_model__similarity_mapping.py
├── predict_generated_catalysts_for_substrate.py
├── descriptor_labeled_dataset.xlsx
├── descriptor_unlabeled_dataset.xlsx
├── data_test_xtbopt_recoord/
│   └── *.xyz
└── result/
    └── ...
```

## Data

### `descriptor_labeled_dataset.xlsx`

Reaction-level labeled dataset used for model training and evaluation.

The script requires at least:

```text
catalyst_id
substrate_SMILES
valid_ee
ABS_delta_G
```

Only rows satisfying:

```text
valid_ee == 1
```

and containing valid `ABS_delta_G` and `substrate_SMILES` values are used for supervised learning.

The current dataset contains 44 experimentally reported catalysts with valid stereoselectivity data.

### `descriptor_unlabeled_dataset.xlsx`

Catalyst-level descriptor table for the generated, unlabeled catalyst library.

The current library contains:

```text
1916 generated catalysts
```

These generated catalysts do **not** contain experimental stereoselectivity labels. They are used as structural references in catalyst descriptor space.

### `data_test_xtbopt_recoord/`

Archive of the 3D catalyst structures associated with the descriptor tables.

The current archive contains:

```text
1961 XYZ structures
```

consisting of:

```text
44 experimentally reported catalysts with valid ee data
1 experimentally reported catalyst without valid ee data
1916 generated unlabeled catalysts
```

These XYZ files are provided for structural provenance and reproducibility. The machine-learning scripts do not directly read the XYZ files; they use the descriptor tables described above.

## Catalyst Descriptors

The model uses 21 catalyst-level 3D descriptors:

```text
Vbur_total
Vbur_Q1
Vbur_Q2
Vbur_Q3
Vbur_Q4
Vbur_Q5
Vbur_Q6
Vbur_Q7
Vbur_Q8
Vbur_upper
Vbur_lower
DeltaVbur_octant
StdVbur_octant
d_Ir_P
d_Ir_N_fixed
d_Ir_X
spiro_dihedral_deg
spiro_chirality_pm1
X_type_N
X_type_P
X_type_S
```

These descriptors encode total and regional buried volume, upper/lower steric asymmetry, octant-volume dispersion, Ir-donor distances, spiro stereochemistry, and donor atom identity.

The descriptor tables are precomputed before the machine-learning workflow.

## Model Inputs

For each reaction, the final feature representation contains:

```text
21 catalyst descriptors
+
SIM features
+
256-bit substrate Morgan fingerprint
```

Morgan fingerprints are generated from `substrate_SMILES` using:

```text
radius = 2
nBits = 256
```

The supervised prediction target is:

```text
ABS_delta_G
```

The model therefore predicts the **magnitude** of stereoselectivity rather than the preferred enantiomeric direction.

## Similarity-Mapping Features

The SIM representation is constructed in catalyst descriptor space.

For each training split:

1. reactions are grouped by `catalyst_id`;
2. catalyst-level labeled prototypes are constructed using **training data only**;
3. each labeled prototype contains the 21 catalyst descriptors together with catalyst-level mean `ABS_delta_G`, standard deviation, and sample count;
4. the labeled prototypes are combined with the fixed generated catalyst reference library;
5. the resulting SIM features are merged back to reaction-level samples.

For training catalysts, self-neighbors are excluded when labeled-neighborhood features are constructed.

Labeled catalyst prototypes and SIM features are rebuilt inside each training fold. The generated catalyst library is fixed before cross-validation and contains no experimental stereoselectivity labels.

## XGBoost Settings

The current model uses:

```python
RANDOM_STATE = 666

XGB_PARAMS = {
    "n_estimators": 200,
    "max_depth": 2,
    "learning_rate": 0.05,
    "subsample": 0.9,
    "colsample_bytree": 0.8,
    "min_child_weight": 1,
    "gamma": 0,
    "reg_alpha": 0.1,
    "reg_lambda": 1.0,
    "objective": "reg:squarederror",
    "random_state": RANDOM_STATE,
    "n_jobs": -1,
}
```

## Model Validation

### Catalyst-grouped five-fold cross-validation

The principal validation uses:

```text
GroupKFold(n_splits=5)
```

with:

```text
groups = catalyst_id
```

This prevents reactions using the same catalyst from appearing in both training and test subsets within a fold.

Two models are evaluated on the same folds:

```text
SIM model:
21 catalyst descriptors + SIM features + substrate fingerprint

No-SIM model:
21 catalyst descriptors + substrate fingerprint
```

The paired comparison reports:

```text
RMSE
MAE
delta_RMSE = RMSE_noSIM - RMSE_SIM
delta_MAE  = MAE_noSIM  - MAE_SIM
```

Positive `delta_RMSE` or `delta_MAE` indicates improved prediction after including SIM features.

### Coverage analysis

For each test catalyst, the distance to its nearest labeled training prototype is used as the coverage distance.

The code currently refers to the subsets as:

```text
near
far
```

corresponding to:

```text
near = high-coverage region
far  = low-coverage region
```

The median coverage distance is used as the default threshold.

### Repeated GroupShuffleSplit

Robustness tests are performed with catalyst-grouped repeated random splitting:

```text
n_splits = 10
random_state = 666
```

The Supporting Information evaluations use several train/test ratios by changing the `test_size` argument in `repeated_group_shuffle_evaluation(...)`:

```text
test_size = 0.1   -> 90/10 train/test
test_size = 0.2   -> 80/20 train/test
test_size = 0.3   -> 70/30 train/test
test_size = 0.4   -> 60/40 train/test
test_size = 0.5   -> 50/50 train/test
```

For each ratio, 10 catalyst-grouped splits are evaluated with the same random seed.

The current script contains one `test_size` value at a time. To reproduce another ratio, modify the `test_size` argument in the final call to:

```python
repeated_group_shuffle_evaluation(...)
```

and rerun the script.

## Candidate Ranking

`predict_generated_catalysts_for_substrate.py` is used for final candidate prioritization rather than model-performance reporting.

The procedure is:

1. use all valid labeled reactions;
2. construct labeled catalyst prototypes;
3. construct SIM features;
4. train the final XGBoost model using all valid labeled data;
5. predict `ABS_delta_G` for every generated catalyst toward the selected substrate;
6. rank the generated catalysts by predicted `ABS_delta_G`.

The current target substrate is:

```text
O=C(C)CC
```

corresponding to butanone.

Cross-validation results from `xgboost_model__similarity_mapping.py`, rather than the final all-data model, should be used when reporting predictive performance.

## Software Environment

The workflow was developed and tested using:

```text
Python          3.9.18
NumPy           1.26.2
Pandas          1.5.3
scikit-learn    1.6.1
XGBoost         1.7.3
RDKit           2023.03.3
joblib          1.3.2
openpyxl        3.1.5
```

A compatible Conda environment can be created with:

```bash
conda create -n catalyst_ml -c conda-forge python=3.9.18 numpy=1.26.2 pandas=1.5.3 scikit-learn=1.6.1 xgboost=1.7.3 rdkit=2023.03.3 joblib=1.3.2 openpyxl=3.1.5
conda activate catalyst_ml
```

## Usage

Run the scripts from the `ML` directory so that the descriptor files can be found using their current relative paths.

### Model evaluation

```bash
cd path/to/ML
python xgboost_model__similarity_mapping.py
```

By default, the script reads:

```text
descriptor_labeled_dataset.xlsx
descriptor_unlabeled_dataset.xlsx
```

and writes outputs to:

```text
similarity_mapping_abs_dg_results/
```

Typical outputs include:

```text
paired_groupkfold_foldwise_comparison.csv
paired_groupkfold_oof_sim.csv
paired_groupkfold_oof_nosim.csv
paired_groupkfold_summary.json
far_near_subset_metrics_long.csv
far_near_subset_metrics_wide.csv
repeated_gss_results.csv
repeated_gss_summary.json
predictions.csv
catalyst_similarity_mapping_features.csv
feature_importance_full.csv
feature_importance_top200.csv
```

### Generated-catalyst prediction

```bash
cd path/to/ML
python predict_generated_catalysts_for_substrate.py
```

By default, the script writes results to:

```text
predict_generated_catalysts_O_C_C_CC/
```

Typical outputs include:

```text
generated_catalyst_predictions_for_O_C_C_CC.csv
top50_generated_catalysts_for_O_C_C_CC.csv
final_xgb_model_all_labeled.joblib
final_raw_catalyst_scaler.joblib
prediction_run_metadata.json
```

## Archived Results

The `result/` directory can be used to store output files corresponding to the calculations reported in the manuscript and Supporting Information.

The scripts themselves generate their own output directories according to the `OUTPUT_DIR` variables defined near the beginning of each script.

## Reproducibility Notes

- Catalyst-grouped splitting is used throughout model evaluation.
- The generated 1916-catalyst library is fixed before cross-validation.
- Generated catalysts do not carry experimental stereoselectivity labels.
- Labeled catalyst prototypes are reconstructed independently within each training fold.
- Training-catalyst self-neighbors are excluded when constructing labeled-neighborhood SIM features.
- Morgan fingerprints are calculated directly from substrate SMILES.
- `RANDOM_STATE = 666` is used for reproducible stochastic procedures.
- The 1961 XYZ structures are included for structural provenance; the ML scripts operate on the precomputed descriptor tables.
- Exact intermediate numerical values can still depend on software/library versions and floating-point behavior.

## Relationship to the Structure-Generation Workflow

Conceptually:

```text
synthesis-informed catalyst generation
                ↓
3D catalyst structures
                ↓
3D catalyst descriptors
                ↓
fixed generated structural reference library
                ↓
SIM features + raw descriptors + substrate fingerprint
                ↓
XGBoost prediction
                ↓
catalyst-grouped validation / candidate ranking
```

The generated structures are used as **unlabeled structural references**, not as synthetic labeled training examples.

## License

Use the same license as the parent repository unless otherwise specified.
