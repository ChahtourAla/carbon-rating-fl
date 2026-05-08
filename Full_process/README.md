# Full Carbon Project Pipeline with CADT Augmentation

## What this repository is for

This repository contains the **full end-to-end pipeline** used in the project.

The pipeline starts with:

- raw **Calyx** data
- raw **BeZero** data
- raw **Sylvera** data
- raw **Climate Action Data Trust (CADT)** data

Then it:

1. aligns all sources into a common schema
2. merges and deduplicates the agency-rated projects
3. adds the CADT projects without letting CADT override trusted agency labels
4. preprocesses the final dataset
5. builds the model-ready features
6. trains and compares the models
7. selects the final **XGBoost** setup for the CADT-required case

This is the version to use when you want the repository to show the **full process from raw data to final model**.

## Data sources

### Raw agency files

- `calyx_projects.csv`
- `bezero_projects.csv`
- `sylvera_projects.csv`

### Raw CADT file

- `cadt_project_predictions.csv`

## Pipeline overview

### Step 1: Build the common schema for the agency sources

Script:

- `step1_prepare_human_sources_v1.py`

Outputs:

- `calyx_step1_schema_recommended.csv`
- `bezero_step1_schema_recommended.csv`
- `sylvera_step1_schema_recommended.csv`

What it does:

- reads the raw Calyx, BeZero, and Sylvera files
- converts them into one common structure
- maps each source rating system into the shared tier labels `1, 2, 3`

Important mapping idea:

- Calyx already uses `Tier 1 / Tier 2 / Tier 3`
- BeZero letter grades are converted into tiers
- Sylvera uses direct scores when available, and otherwise falls back to the rating range minimum

### Step 2: Merge the human agency sources

Script:

- `step2_merge_human_sources_v1.py`

Outputs:

- `step2_merged_schema_all.csv`
- `step2_duplicate_project_keys.csv`
- `step2_merge_summary.csv`
- `step2_project_level_final.csv`

What it does:

- combines the Calyx, BeZero, and Sylvera Step 1 files
- merges duplicate projects into one project-level record
- keeps the original agency traceability
- applies the trusted rating resolution logic

Human-agency weighting rule:

- `calyx = 0.5`
- `bezero = 0.3`
- `sylvera = 0.2`

Important resolution rule:

- if **any agency** gives a project **Tier 1**, the final project tier becomes **Tier 1**
- otherwise the final tier is selected from the weighted average

### Step 3: Convert CADT into the same schema

Script:

- `step1_prepare_cadt_predicted_v1.py`

Output:

- `cadt_step1_schema_predicted_v1.csv`

What it does:

- reads the raw CADT predictions
- maps CADT columns into the same common schema
- converts the CADT predicted tiers into numeric labels

Important note:

- CADT labels are **model-predicted**
- agency labels are treated as the more trusted labels

### Step 4: Add CADT to the human project base

Script:

- `step2_merge_with_cadt_v1.py`

Outputs:

- `step2_merged_schema_all_with_cadt_v1.csv`
- `step2_duplicate_project_keys_with_cadt_v1.csv`
- `step2_merge_summary_with_cadt_v1.csv`
- `step2_project_level_final_with_cadt_v1.csv`

What it does:

- uses the human Step 2 project base as the trusted anchor
- matches CADT projects onto existing human projects when possible
- adds unmatched CADT rows as new pseudo-labeled projects
- never lets CADT replace trusted human labels

### Step 5: Preprocess and engineer features

Scripts:

- `step3_preprocess_supervisor_v1.py`
- `run_cadt_augmented_pipeline_v1.py`

Outputs:

- `step3_model_ready_with_cadt_v1.csv`
- `step3_features_tree_with_cadt_v1.csv`
- `step3_features_linear_nn_with_cadt_v1.csv`
- `step3_methodology_ordinal_mapping_with_cadt_v1.csv`
- `step3_category_codebooks_with_cadt_v1.json`
- `step3_preprocessing_summary_with_cadt_v1.json`

What it does:

- drops `credits_amount_hint` and credits-derived features from the model features
- drops `proponent`
- ordinal-encodes `methodology`
- creates `y_encoded`
- builds the final model-ready tables

### Step 6: Modeling

#### Step 4 notebook: baseline CADT train-only holdout

- `step4_cadt_train_only_holdout_pro_v1.ipynb`
- script: `step4_cadt_train_only_holdout_v1.py`

This step:

- creates a human-only holdout split
- uses CADT only in training
- keeps validation and test focused on agency-rated data

#### Step 5 notebook: imbalance strategy comparison

- `step5_cadt_imbalance_holdout_v1.ipynb`
- script: `step5_cadt_imbalance_holdout_v1.py`

This step:

- compares imbalance handling choices
- keeps the same agency-only evaluation policy

#### Step 6 notebook: robust CADT XGBoost with Optuna

- `step6_cadt_xgboost_robust_v1.ipynb`
- script: `step6_cadt_xgboost_robust_v1.py`

This step:

- tunes **XGBoost only**
- uses **Optuna**
- keeps validation **human-only**
- keeps test **human-only**
- compares:
  - `baseline_human_only`
  - `weighted_joint_cadt`
  - `two_stage_cadt_then_human`

## Important training policy

The repository uses this evaluation policy on purpose:

- **CADT is allowed in training**
- **CADT is not used in validation**
- **CADT is not used in test**

This is important because CADT labels are pseudo-labels.  
The final evaluation should still reflect how well the model predicts the real agency-rated projects.

## Parallel Experimental Branch: Agency-Specific CADT Augmentation v1

This repository now also contains a **new parallel version** called:

- `agency_specific_cadt_v1`

This version does **not** replace the current global-CADT pipeline.  
It is an additional experimental branch kept in the same repository.

### What agency-specific CADT augmentation means

The current global-CADT version works like this:

- one CADT prediction file is used as one shared pseudo-labeled CADT pool
- that shared CADT pool is later added into the training process

The new agency-specific version works differently:

- one pseudo-label model is trained on **Sylvera human training data only**
- one pseudo-label model is trained on **Calyx human training data only**
- one pseudo-label model is trained on **BeZero human training data only**
- the same raw unlabeled CADT dataset is predicted **three times**
- each agency keeps **only its own CADT-labeled extension**

So the new logic is:

- `Sylvera branch = Sylvera human data + Sylvera-labeled CADT`
- `Calyx branch = Calyx human data + Calyx-labeled CADT`
- `BeZero branch = BeZero human data + BeZero-labeled CADT`

### Why it is different from the current global CADT version

The current global version treats CADT as one shared pseudo-labeled pool.

The new version tests a different idea:

- each agency may rate CADT differently
- each agency may trust different patterns
- each agency may benefit more from its own locally-labeled CADT extension than from one shared global CADT pool

In simple words:

- **global CADT version** = one shared CADT pseudo-label source
- **agency-specific CADT version** = three separate CADT pseudo-label sources, one per agency

### Safety rules for the new version

The same safety rules are preserved:

- CADT remains **training-only**
- validation remains **human-only**
- test remains **human-only**
- CADT from one agency branch must **not** be mixed into another agency branch
- the pseudo-labeler for each agency must be trained on that agency's **human training rows only**

This means the evaluation policy stays defensible even though CADT is being expanded in a new way.

### Preprocessing continuity

The new branch reuses the same accepted supervisor-compliant preprocessing design:

- drop `credits_amount_hint` and credits-derived features
- drop `proponent`
- ordinal-encode `methodology`
- create `y_encoded` from `final_tier`
- keep the same clean feature design across all agency branches

This is important because we want the new branch to be comparable to the current branch.  
The augmentation idea changes, but the preprocessing logic stays aligned.

### Main scripts for the new version

#### Step 0: Agency-specific CADT pseudo-label generation

- `step0_generate_agency_specific_cadt_labels_v1.py`

Outputs:

- `cadt_project_predictions_sylvera_agency_specific_cadt_v1.csv`
- `cadt_project_predictions_calyx_agency_specific_cadt_v1.csv`
- `cadt_project_predictions_bezero_agency_specific_cadt_v1.csv`
- `cadt_agency_specific_labeling_summary_v1.csv`

#### Step 1: Convert the three CADT prediction files into the common schema

- `step1_prepare_cadt_predicted_agency_specific_cadt_v1.py`

Outputs:

- `cadt_step1_schema_predicted_sylvera_agency_specific_cadt_v1.csv`
- `cadt_step1_schema_predicted_calyx_agency_specific_cadt_v1.csv`
- `cadt_step1_schema_predicted_bezero_agency_specific_cadt_v1.csv`
- `cadt_agency_specific_step1_summary_v1.csv`

#### Step 2: Build the three agency-specific augmented project datasets

- `step2_merge_agency_specific_cadt_v1.py`

Outputs:

- `step2_project_level_sylvera_with_own_cadt_agency_specific_cadt_v1.csv`
- `step2_project_level_calyx_with_own_cadt_agency_specific_cadt_v1.csv`
- `step2_project_level_bezero_with_own_cadt_agency_specific_cadt_v1.csv`
- `step2_agency_specific_cadt_merge_summary_v1.csv`

#### Step 3: Apply the same preprocessing separately to the three branches

- `step3_preprocess_agency_specific_cadt_v1.py`

Outputs:

- `step3_model_ready_sylvera_with_own_cadt_agency_specific_cadt_v1.csv`
- `step3_model_ready_calyx_with_own_cadt_agency_specific_cadt_v1.csv`
- `step3_model_ready_bezero_with_own_cadt_agency_specific_cadt_v1.csv`
- `step3_features_tree_sylvera_with_own_cadt_agency_specific_cadt_v1.csv`
- `step3_features_tree_calyx_with_own_cadt_agency_specific_cadt_v1.csv`
- `step3_features_tree_bezero_with_own_cadt_agency_specific_cadt_v1.csv`
- `step3_agency_specific_cadt_preprocessing_summary_v1.csv`

#### Step 4: Build holdout-safe human-only validation/test and augmented train pools

- `step3_build_agency_specific_cadt_holdouts_v1.py`

Outputs:

- `step2_project_level_sylvera_human_train_agency_specific_cadt_holdout_v1.csv`
- `step2_project_level_sylvera_human_validation_agency_specific_cadt_holdout_v1.csv`
- `step2_project_level_sylvera_human_test_agency_specific_cadt_holdout_v1.csv`
- `step2_project_level_sylvera_augmented_train_agency_specific_cadt_holdout_v1.csv`
- matching files for `calyx`
- matching files for `bezero`
- `agency_specific_cadt_holdout_summary_v1.csv`

#### Step 5: Centralized comparison for the new branch

- `centralized_compare_agency_specific_cadt_v1.py`

Outputs:

- `centralized_agency_specific_cadt_results_v1.csv`
- `centralized_agency_specific_cadt_summary_v1.csv`
- `centralized_agency_specific_cadt_notes_v1.md`

### How to run the new agency-specific CADT branch

Run the steps in this order:

```powershell
.\.venv\Scripts\python step0_generate_agency_specific_cadt_labels_v1.py
.\.venv\Scripts\python step1_prepare_cadt_predicted_agency_specific_cadt_v1.py
.\.venv\Scripts\python step2_merge_agency_specific_cadt_v1.py
.\.venv\Scripts\python step3_preprocess_agency_specific_cadt_v1.py
.\.venv\Scripts\python step3_build_agency_specific_cadt_holdouts_v1.py
.\.venv\Scripts\python centralized_compare_agency_specific_cadt_v1.py
```

### What this new branch is for

This branch is designed to answer a new research question:

- does CADT become more useful if each agency labels its own CADT extension separately?

So this new version should be read as:

- **current version** = shared global CADT augmentation
- **new version** = agency-specific CADT augmentation

Both are kept in the repository on purpose so they can be compared fairly.

## How to run the pipeline

### 1. Install the environment

```powershell
python -m venv .venv
.\.venv\Scripts\activate
pip install -r step4_requirements.txt
```

### 2. Rebuild the human agency base from the raw agency files

```powershell
.\.venv\Scripts\python step1_prepare_human_sources_v1.py
.\.venv\Scripts\python step2_merge_human_sources_v1.py
```

This recreates:

- the three Step 1 agency files
- the Step 2 merged human dataset

### 3. Build the CADT-augmented dataset

```powershell
.\.venv\Scripts\python run_cadt_augmented_pipeline_v1.py
```

This uses the checked-in human Step 2 base and rebuilds:

- the CADT Step 1 file
- the CADT-augmented Step 2 files
- the CADT Step 3 feature files

### 4. Full rebuild from raw agency data + CADT in one command

If you want `run_cadt_augmented_pipeline_v1.py` to also rebuild the human base first:

```powershell
.\.venv\Scripts\python run_cadt_augmented_pipeline_v1.py --rebuild-human-base
```

### 5. Run the notebooks in analysis order

1. `step4_cadt_train_only_holdout_pro_v1.ipynb`
2. `step5_cadt_imbalance_holdout_v1.ipynb`
3. `step6_cadt_xgboost_robust_v1.ipynb`

## Final XGBoost model to use

### Recommended model when CADT must be included

Use:

- **variant**: `weighted_joint_cadt`

Why this is the recommended final choice:

- it gives the **best validation selection score**
- it gives a better performance/stability balance than the other CADT-required variants
- it keeps the **train-vs-validation gap** relatively small, which helps reduce overfitting risk

## Why this model is selected

The model is not selected only by raw accuracy.

The main idea is:

- strong validation metrics
- small train-vs-validation gap
- human-only validation and human-only test

The main validation selection score is:

```text
selection_score_val = f1_macro_val - 0.30 * f1_macro_gap_val
```

Where:

- `f1_macro_val` = validation macro F1
- `f1_macro_gap_val` = train macro F1 minus validation macro F1

This means the final model is rewarded for good validation performance and penalized if it overfits.

## Final selected CADT-required XGBoost results

From `step6_cadt_xgboost_robust_summary_v1.csv`:

- `variant = weighted_joint_cadt`
- `selection_score_val = 0.6991`
- `accuracy_val = 0.7733`
- `f1_macro_val = 0.7052`
- `bal_acc_val = 0.7908`
- `accuracy_test = 0.7373`
- `f1_macro_test = 0.6663`
- `bal_acc_test = 0.7671`
- `accuracy_gap_val = 0.0093`
- `f1_macro_gap_val = 0.0205`
- `bal_acc_gap_val = 0.0485`

Interpretation:

- validation performance is strong
- the overfitting gap is small
- this makes it the best CADT-required option in this repository

## Final XGBoost parameters

From `step6_cadt_xgboost_robust_best_params_v1.json`:

### CADT control parameters

```text
min_domain_score = 0.25
cadt_weight = 0.3614381770563153
domain_weight_floor = 0.53128522691469
best_iteration = 599
```

### XGBoost parameters

```python
xgboost_params = {
    "objective": "multi:softprob",
    "num_class": 3,
    "eval_metric": "mlogloss",
    "tree_method": "hist",
    "seed": 42,
    "verbosity": 0,
    "eta": 0.023475384196308638,
    "max_depth": 7,
    "subsample": 0.8071995413729056,
    "colsample_bytree": 0.6769429684400776,
    "min_child_weight": 3,
    "gamma": 0.32244257450800884,
    "alpha": 0.996913528597045,
    "lambda": 1.5173740912703604,
    "max_delta_step": 2,
}
```

## Final recommendation

If CADT must be part of the process, use:

- the **full pipeline from raw agency data + CADT**
- the **human-only validation and human-only test policy**
- the **`weighted_joint_cadt` XGBoost** variant
- the final parameter values listed above

This is the best choice in this repository if you want:

- CADT included in training
- strong validation metrics
- a controlled overfitting gap
- a professional and defensible final XGBoost setup
