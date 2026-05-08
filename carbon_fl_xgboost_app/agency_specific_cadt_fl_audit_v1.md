# Agency-Specific CADT FL Audit v1

## Goal
Add a new **additional** FL mode for agency-specific CADT augmentation without breaking the existing:
- IID mode
- Dirichlet mode
- current agency mode
- current CADT-lite mode

The cleanest implementation is to keep `partition-type = "agency"` and introduce a new run-config selector such as:
- `agency-data-mode = "default"`
- `agency-data-mode = "agency-specific-cadt-v1"`

This avoids changing the Flower training semantics. The new mode becomes a different agency artifact family, not a new FL algorithm.

## Current insertion points

### 1. Partition builders
These are the artifact entry points that build the CSV/joblib/json files consumed by FL:

- `scripts/make_partitions.py`
  - Builds the **standard** artifact family:
    - `data/global_train.csv`
    - `data/global_val.csv`
    - `data/global_test.csv`
    - `data/preprocess.joblib`
    - `data/label_mapping.json`
    - `data/split_summary.json`
  - Used by IID and Dirichlet paths.

- `scripts/make_agency_partitions.py`
  - Builds the **agency** artifact family:
    - `data/agency_global_train.csv`
    - `data/agency_global_val.csv`
    - `data/agency_global_test.csv`
    - `data/agency_preprocess.joblib`
    - `data/agency_label_mapping.json`
    - `data/agency_client_manifest.csv`
    - `data/agency_split_summary.json`
  - This is the main insertion point for the new agency-specific CADT mode.

### 2. Shared CADT-aware data logic
Main file:
- `carbon_fl_xgboost/cadt_fl_data.py`

Important current responsibilities:
- source file defaults:
  - `DEFAULT_HUMAN_PROJECT_CSV`
  - `DEFAULT_AUGMENTED_PROJECT_CSV`
- splitting human-only validation/test:
  - `create_split_bundle(...)`
- preparing CADT-aware train/val/test frames:
  - `prepare_standard_frames(...)`
- computing CADT domain score and reliability logic:
  - `build_domain_overlap_scores(...)`
  - `compute_cadt_reliability_scores(...)`
- building agency client rows and manifest:
  - `build_agency_training_frame(...)`
- saving artifacts:
  - `fit_and_save_artifacts(...)`
  - `write_frame(...)`
  - `build_cadt_source_report(...)`

This is the core file that needs a new code path for agency-specific CADT augmentation.

### 3. Task/data loading layer
Main file:
- `carbon_fl_xgboost/task.py`

Important current responsibilities:
- artifact path constants:
  - `STANDARD_*`
  - `AGENCY_*`
- mode routing:
  - `_dataset_mode(...)`
  - `_paths_for_mode(...)`
- loading train/val/test + manifest:
  - `_load_standard_*`
  - `_load_agency_*`
- active agency resolution:
  - `resolve_active_agencies(...)`
- agency partitioning from manifest:
  - `_build_agency_partition_ids(...)`
  - `_load_agency_client_dataframe(...)`
- client/server data entry points:
  - `load_data(...)`
  - `load_global_validation(...)`
  - `load_global_test(...)`

This is the main runtime file that must learn how to switch between:
- current agency artifact family
- new agency-specific CADT artifact family

### 4. Flower runtime files
- `carbon_fl_xgboost/client_app.py`
- `carbon_fl_xgboost/server_app.py`

These currently pass through run-config values such as:
- `partition-type`
- `active-agencies`
- `agency-test-scope`
- `client-valid-fraction`

These files likely do **not** need structural changes if the new selector is consumed inside `task.py` and the artifact builders. They may only need tiny optional logging additions.

### 5. Trial-plan / HPO entry points
- `scripts/generate_trial_plan.py`
- `scripts/run_trial_plan.py`
- `scripts/optuna_refine_fl.py`

Current responsibilities:
- create fixed fair plans
- replay the same configs across node counts
- rebuild artifacts per trial
- support CADT-lite search and refinement

These files need new options only if the new agency-specific mode must be selectable from the same trial-plan system.

### 6. Defaults and config surface
- `pyproject.toml`

Current defaults include:
- `partition-type = "agency"`
- `active-agencies = "all"`
- `agency-test-scope = "all"`
- current XGBoost defaults

This file is the right place to add a default selector such as:
- `agency-data-mode = "default"`

## Recommended minimal implementation strategy

### Keep these unchanged in behavior
These should remain behaviorally untouched for the first implementation:
- `scripts/make_partitions.py`
- IID partition building in `task.py`
- Dirichlet partition building in `task.py`
- `carbon_fl_xgboost/multiclass_fedxgb_bagging.py`
- core Flower train/evaluate flow in `client_app.py`
- early stopping / evaluation loop in `server_app.py`

### Add a new selector instead of a new partition type
Recommended new run-config key:
- `agency-data-mode`

Recommended values:
- `default`
- `agency-specific-cadt-v1`

Why:
- keeps `partition-type = "agency"`
- avoids touching IID/Dirichlet routing
- keeps server/client logic stable
- makes HPO integration easier

## Files that need new options later

### Must change
1. `pyproject.toml`
- Add `agency-data-mode = "default"`.

2. `scripts/make_agency_partitions.py`
- Add CLI option such as:
  - `--agency-data-mode`
- Add input-path options for the new Full_process outputs if needed.
- Route between:
  - current global-CADT agency build
  - new agency-specific CADT build

3. `carbon_fl_xgboost/cadt_fl_data.py`
- Add new source defaults pointing to the new Full_process files:
  - per-agency human train/val/test pools
  - per-agency augmented train pools
- Add new builder function(s) for agency-specific artifact creation.
- Add new summary/report output fields describing agency-specific mode.

4. `carbon_fl_xgboost/task.py`
- Add a second agency artifact family path set, for example:
  - `AGENCY_SPECIFIC_TRAIN`
  - `AGENCY_SPECIFIC_VAL`
  - `AGENCY_SPECIFIC_TEST`
  - `AGENCY_SPECIFIC_PREPROC`
  - `AGENCY_SPECIFIC_MAPPING`
  - `AGENCY_SPECIFIC_MANIFEST`
- Extend routing so `partition-type = agency` plus `agency-data-mode` picks the correct family.
- Keep `resolve_active_agencies(...)` working from the selected manifest.

5. `scripts/generate_trial_plan.py`
- Add support for emitting `agency-data-mode=agency-specific-cadt-v1` in plans.

6. `scripts/run_trial_plan.py`
- Ensure the new agency mode selector is passed into the artifact rebuild command and the Flower run-config.
- If the artifact builder uses separate CLI flags, route them here.

### Likely optional / tiny changes only
7. `carbon_fl_xgboost/server_app.py`
- Optional: include `agency-data-mode` in run summary logging.

8. `carbon_fl_xgboost/client_app.py`
- Optional: include `agency-data-mode` in debug logging only.

## Files that need new code paths later

### `carbon_fl_xgboost/cadt_fl_data.py`
Add a new branch that uses the agency-specific Full_process outputs.

Recommended design:
- keep current `create_split_bundle(...)` for the shared global-CADT path
- add a new agency-specific builder, for example:
  - `create_agency_specific_split_bundle(...)`
  - `build_agency_specific_training_frame(...)`
- input concept:
  - Sylvera human train/val/test + Sylvera augmented train
  - Calyx human train/val/test + Calyx augmented train
  - BeZero human train/val/test + BeZero augmented train
- output concept:
  - one agency-global-train frame with rows tagged by owning agency
  - one agency manifest
  - one human-only global validation frame
  - one human-only global test frame

### `carbon_fl_xgboost/task.py`
Add routing based on `agency-data-mode`.

Recommended design:
- keep `_dataset_mode(partition_type)` unchanged
- add a second selector used only when mode is `agency`
- update:
  - `_paths_for_mode(...)`
  - `_load_agency_*`
  - `_load_agency_manifest()`
  to use the selected family

This keeps IID and Dirichlet untouched.

## Clean insertion plan

### Phase 1: artifact generation only
Insert the new logic first in:
- `scripts/make_agency_partitions.py`
- `carbon_fl_xgboost/cadt_fl_data.py`

Goal:
- build a new agency-specific artifact family beside the current one
- no Flower runtime changes yet

### Phase 2: runtime selection
Then update:
- `carbon_fl_xgboost/task.py`
- `pyproject.toml`

Goal:
- switch between current agency artifacts and agency-specific artifacts by config

### Phase 3: HPO / trial plan support
Then update:
- `scripts/generate_trial_plan.py`
- `scripts/run_trial_plan.py`
- optionally `scripts/optuna_refine_fl.py`

Goal:
- allow fair node-count comparison and HPO on the new mode

## Parts that must remain untouched
- standard data artifact family used by IID/Dirichlet
- IID partition code
- Dirichlet partition code
- existing agency mode data family
- existing CADT-lite family
- multiclass bagging strategy
- server-side human-only validation/test policy

## Recommended file change list for the next implementation step
- `pyproject.toml`
- `scripts/make_agency_partitions.py`
- `carbon_fl_xgboost/cadt_fl_data.py`
- `carbon_fl_xgboost/task.py`
- `scripts/generate_trial_plan.py`
- `scripts/run_trial_plan.py`
- optionally `README.md`
- optionally `carbon_fl_xgboost/server_app.py`
- optionally `carbon_fl_xgboost/client_app.py`

## Summary of where the new mode should be inserted
The cleanest insertion point is:
1. build a **new agency-specific artifact family** in `make_agency_partitions.py` + `cadt_fl_data.py`
2. select that family in `task.py` using a new config key such as `agency-data-mode`
3. expose that selector in `pyproject.toml` and in the fixed-plan scripts

This gives a new additional mode without changing the meaning of IID, Dirichlet, current agency mode, or current CADT-lite mode.
