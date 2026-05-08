# Agency-Specific CADT Augmentation v1 Audit

## Goal

Create a **new parallel pipeline** that does **agency-specific CADT pseudo-labeling** without overwriting or changing the current CADT-global version.

The new idea is:

- train one CADT pseudo-labeler on **Sylvera human data only**
- train one CADT pseudo-labeler on **Calyx human data only**
- train one CADT pseudo-labeler on **BeZero human data only**
- predict the same raw CADT file 3 times
- attach each predicted CADT version only to its matching agency

The current pipeline must remain fully intact.

## Current pipeline touchpoints

### 1. Trusted human datasets are loaded here

- `step1_prepare_human_sources_v1.py`
  - loads:
    - `calyx_projects.csv`
    - `bezero_projects.csv`
    - `sylvera_projects.csv`
  - builds the common human Step 1 schema
- `step2_merge_human_sources_v1.py`
  - loads:
    - `calyx_step1_schema_recommended.csv`
    - `bezero_step1_schema_recommended.csv`
    - `sylvera_step1_schema_recommended.csv`
  - builds the trusted human Step 2 project base:
    - `step2_project_level_final.csv`

### 2. CADT predicted labels are loaded here

- `step1_prepare_cadt_predicted_v1.py`
  - loads:
    - `cadt_project_predictions.csv`
  - reads:
    - `model_predicted_tier`
  - converts the predicted CADT file into:
    - `cadt_step1_schema_predicted_v1.csv`
- `run_cadt_augmented_pipeline_v1.py`
  - also reads:
    - `cadt_project_predictions.csv`
  - uses `build_step1_frame(...)` from `step1_prepare_cadt_predicted_v1.py`

### 3. The combined CADT-augmented dataset is built here

- `step2_merge_with_cadt_v1.py`
  - loads:
    - `step2_merged_schema_all.csv`
    - `step2_project_level_final.csv`
    - `cadt_step1_schema_predicted_v1.csv`
  - builds:
    - `step2_merged_schema_all_with_cadt_v1.csv`
    - `step2_duplicate_project_keys_with_cadt_v1.csv`
    - `step2_merge_summary_with_cadt_v1.csv`
    - `step2_project_level_final_with_cadt_v1.csv`
- `run_cadt_augmented_pipeline_v1.py`
  - orchestrates the same merge flow through `run_merge(...)`

### 4. Supervisor-compliant preprocessing is applied here

- `step3_preprocess_supervisor_v1.py`
  - default input:
    - `step2_project_level_final.csv`
  - reusable preprocessing functions:
    - `build_model_ready(...)`
    - `build_tree_features(...)`
    - `build_linear_features(...)`
    - `write_outputs(...)`
  - current versioned CADT-aware outputs are produced through:
    - `run_cadt_augmented_pipeline_v1.py`

### 5. Train / validation / test splitting happens here

- `step4_cadt_train_only_holdout_v1.py`
  - does its own `train_test_split(...)`
  - uses:
    - `step2_project_level_final.csv`
    - `step2_project_level_final_with_cadt_v1.csv`
- `cadt_holdout_utils.py`
  - shared split logic for later modeling steps
  - defines:
    - `BASE_PROJECT_FILE = step2_project_level_final.csv`
    - `AUGMENTED_PROJECT_FILE = step2_project_level_final_with_cadt_v1.csv`
  - performs the main human-only holdout logic
- `step5_cadt_imbalance_holdout_v1.py`
  - reuses `cadt_holdout_utils.py`
- `step6_cadt_xgboost_robust_v1.py`
  - performs its own `train / validation / test` split
  - also assumes one global augmented CADT dataset

## Important current-state finding

The repository currently **does not generate the CADT pseudo-labels inside the pipeline**.

Right now:

- `cadt_project_predictions.csv` is treated as an **already prepared input**
- `step1_prepare_cadt_predicted_v1.py` only **aligns** that file to the common schema
- there is **no current in-repo script** that trains a labeler and predicts CADT tiers

This means the new agency-specific version needs a **new pseudo-label generation step**, not just a modification of the existing Step 1 CADT alignment.

## Files to reuse as-is

These files should stay unchanged and be reused directly.

### Core shared utilities

- `cadt_pipeline_utils.py`
  - shared text normalization and key-building utilities

### Human-source preparation

- `step1_prepare_human_sources_v1.py`
  - reusable as the current trusted human-source loader
- `step2_merge_human_sources_v1.py`
  - reusable as the current trusted human project-base builder

### Shared preprocessing logic

- `step3_preprocess_supervisor_v1.py`
  - its feature-cleaning logic is already supervisor-compliant
  - its helper functions should be reused in the new version
  - the file itself does not need to be changed for the old pipeline to keep working

### Existing documentation and baseline artifacts

- `README.md`
- `implementation_log.html`
- all current `_with_cadt_v1` outputs
- all current `step4_*_v1`, `step5_*_v1`, `step6_*_v1` outputs

These should remain untouched while the new branch is added.

## Files to clone into new `_agency_specific_cadt_v1` versions

These are the main files that should be copied into new parallel versions and adapted.

### 1. CADT schema alignment

- Clone:
  - `step1_prepare_cadt_predicted_v1.py`
- Reason:
  - the new version must align **3 different CADT prediction files**
  - each file will come from a different agency-specific pseudo-labeler

### 2. CADT augmentation into Step 2

- Clone:
  - `step2_merge_with_cadt_v1.py`
- Reason:
  - the current file assumes **one global CADT Step 1 file**
  - the new version must build **3 separate agency-specific augmented branches**

### 3. Pipeline orchestrator

- Clone:
  - `run_cadt_augmented_pipeline_v1.py`
- Reason:
  - the current orchestrator assumes one CADT prediction file and one final augmented branch
  - the new version needs a new orchestration path for:
    - pseudo-label generation
    - 3 CADT Step 1 files
    - 3 agency-specific augmented branches
    - 3 agency-specific Step 3 outputs

### 4. Shared holdout / split helper

- Clone:
  - `cadt_holdout_utils.py`
- Reason:
  - the current helper assumes:
    - one base human dataset
    - one global augmented CADT dataset
  - the new version needs agency-specific train pools and agency-specific augmentation paths

### 5. Step 4 holdout experiment

- Clone:
  - `step4_cadt_train_only_holdout_v1.py`
- Reason:
  - it currently hardcodes:
    - `step2_project_level_final.csv`
    - `step2_project_level_final_with_cadt_v1.csv`
  - the new version needs separate experiment inputs per agency-specific augmentation branch

### 6. Step 5 imbalance comparison

- Clone:
  - `step5_cadt_imbalance_holdout_v1.py`
- Reason:
  - it depends on `cadt_holdout_utils.py`
  - it should later compare the new agency-specific augmentation branch against the old branch

### 7. Step 6 robust XGBoost tuning

- Clone:
  - `step6_cadt_xgboost_robust_v1.py`
- Reason:
  - it currently assumes one global CADT augmentation path
  - it later needs to compare:
    - human-only
    - global CADT
    - agency-specific CADT

### 8. Reporting notebooks

- Clone later if notebook refresh is required:
  - `step4_cadt_train_only_holdout_pro_v1.ipynb`
  - `step5_cadt_imbalance_holdout_v1.ipynb`
  - `step6_cadt_xgboost_robust_v1.ipynb`
- Reason:
  - the notebook layer will need a clean new parallel reporting branch once the scripts are ready

## New files that do not exist yet but must be added

These files will need to be created from scratch because the current repo has no equivalent.

### Pseudo-label generation

- `step0_generate_agency_specific_cadt_labels_v1.py`
  - new script to:
    - split each agency human data safely
    - train one agency-only pseudo-labeler per agency
    - predict the raw CADT file 3 times

### Prediction outputs

- `cadt_project_predictions_sylvera_agency_specific_cadt_v1.csv`
- `cadt_project_predictions_calyx_agency_specific_cadt_v1.csv`
- `cadt_project_predictions_bezero_agency_specific_cadt_v1.csv`

### Prediction summary

- `cadt_agency_specific_labeling_summary_v1.csv`

### Agency-specific Step 1 outputs

- `cadt_step1_schema_predicted_sylvera_agency_specific_cadt_v1.csv`
- `cadt_step1_schema_predicted_calyx_agency_specific_cadt_v1.csv`
- `cadt_step1_schema_predicted_bezero_agency_specific_cadt_v1.csv`

### Agency-specific Step 2 outputs

- `step2_project_level_sylvera_with_own_cadt_agency_specific_cadt_v1.csv`
- `step2_project_level_calyx_with_own_cadt_agency_specific_cadt_v1.csv`
- `step2_project_level_bezero_with_own_cadt_agency_specific_cadt_v1.csv`

### Agency-specific Step 3 outputs

- `step3_model_ready_sylvera_with_own_cadt_agency_specific_cadt_v1.csv`
- `step3_model_ready_calyx_with_own_cadt_agency_specific_cadt_v1.csv`
- `step3_model_ready_bezero_with_own_cadt_agency_specific_cadt_v1.csv`
- `step3_features_tree_sylvera_with_own_cadt_agency_specific_cadt_v1.csv`
- `step3_features_tree_calyx_with_own_cadt_agency_specific_cadt_v1.csv`
- `step3_features_tree_bezero_with_own_cadt_agency_specific_cadt_v1.csv`

### Agency-specific split / audit summaries

- `agency_specific_cadt_holdout_summary_v1.csv`
- `step2_agency_specific_cadt_merge_summary_v1.csv`
- `step3_agency_specific_cadt_preprocessing_summary_v1.csv`

## Files that must remain untouched

The following should not be edited in a way that changes current outputs or current behavior:

- `step1_prepare_human_sources_v1.py`
- `step2_merge_human_sources_v1.py`
- `step1_prepare_cadt_predicted_v1.py`
- `step2_merge_with_cadt_v1.py`
- `run_cadt_augmented_pipeline_v1.py`
- `step3_preprocess_supervisor_v1.py`
- `cadt_holdout_utils.py`
- `step4_cadt_train_only_holdout_v1.py`
- `step5_cadt_imbalance_holdout_v1.py`
- `step6_cadt_xgboost_robust_v1.py`
- all existing `_with_cadt_v1` CSV / JSON / notebook outputs

These must remain stable so the current CADT-global pipeline still works exactly as before.

## Recommended parallel version design

The cleanest implementation path is:

1. Keep the current human-source pipeline unchanged.
2. Add a **new agency-specific pseudo-label generation step** before current CADT Step 1 alignment.
3. Produce **3 CADT prediction files**, one per agency labeler.
4. Produce **3 aligned CADT Step 1 files**.
5. Build **3 separate Step 2 agency-specific augmented project bases**.
6. Run the same supervisor-compliant preprocessing design on each branch.
7. Build separate holdout-safe train pools where:
   - CADT stays training-only
   - validation stays human-only
   - test stays human-only
8. Add new centralized comparisons later without disturbing current results.

## Why this design is safe

This design is safe because:

- it preserves the current global CADT pipeline
- it keeps all new work under a new suffix
- it adds the agency-specific idea as a parallel branch
- it keeps human-only evaluation unchanged
- it avoids cross-agency contamination of CADT pseudo-labels

## Short explanation of the new parallel version

The new version should be understood as:

- **current version**:
  - one global CADT pseudo-labeled dataset
  - one global augmented training branch

- **new version**:
  - one Sylvera-specific CADT pseudo-labeled dataset
  - one Calyx-specific CADT pseudo-labeled dataset
  - one BeZero-specific CADT pseudo-labeled dataset
  - each agency receives only its own CADT extension

So the new parallel version does **not replace** the current design.
It adds a new experimental path to test whether **agency-specific pseudo-labeling** produces a better and more realistic augmentation strategy.
