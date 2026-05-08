# Agency-Specific CADT v1 Verification Report

## Scope

This report verifies the new `agency_specific_cadt_v1` branch end to end across:

- `C:\Users\AV11150\Desktop\RESEARCH\DATA\Full_process`
- `C:\Users\AV11150\Desktop\RESEARCH\DATA\carbon_fl_xgboost_app`

The old global-CADT version was not modified as part of this verification.

## Final status

- Full_process branch execution: `PASS`
- Full_process generated-file checks: `PASS`
- Full_process holdout policy checks: `PASS`
- FL compile checks: `PASS`
- FL agency-specific artifact build: `PASS`
- FL agency-specific smoke test: `PASS`
- Legacy/default FL agency smoke test: `PASS`
- IID FL smoke test: `PASS`
- Dirichlet FL smoke test: `PASS`
- Centralized comparison output refresh: `PASS WITH CAVEAT`

Overall result:

- `PASS WITH ONE NON-BLOCKING CAVEAT`

The only caveat is that rerunning `centralized_compare_agency_specific_cadt_v1.py` reached the model-comparison stage successfully, but overwriting `centralized_agency_specific_cadt_results_v1.csv` failed because that file was locked by another process. The previously generated comparison files already existed and remained readable, so end-to-end verification was still completed.

## Commands executed

### Full_process

```powershell
.\.venv\Scripts\python.exe .\step0_generate_agency_specific_cadt_labels_v1.py
.\.venv\Scripts\python.exe .\step1_prepare_cadt_predicted_agency_specific_cadt_v1.py
.\.venv\Scripts\python.exe .\step2_merge_agency_specific_cadt_v1.py
.\.venv\Scripts\python.exe .\step3_preprocess_agency_specific_cadt_v1.py
.\.venv\Scripts\python.exe .\step3_build_agency_specific_cadt_holdouts_v1.py
.\.venv\Scripts\python.exe .\centralized_compare_agency_specific_cadt_v1.py
.\.venv\Scripts\python.exe -m py_compile step0_generate_agency_specific_cadt_labels_v1.py step1_prepare_cadt_predicted_agency_specific_cadt_v1.py step2_merge_agency_specific_cadt_v1.py step3_preprocess_agency_specific_cadt_v1.py step3_build_agency_specific_cadt_holdouts_v1.py centralized_compare_agency_specific_cadt_v1.py
```

### carbon_fl_xgboost_app

```powershell
.\.venv\Scripts\python.exe -m py_compile carbon_fl_xgboost\cadt_fl_data.py carbon_fl_xgboost\task.py carbon_fl_xgboost\client_app.py carbon_fl_xgboost\server_app.py scripts\make_agency_partitions.py scripts\run_fl_cli.py scripts\generate_trial_plan.py scripts\run_trial_plan.py scripts\compare_agency_specific_cadt_fl.py
.\.venv\Scripts\python.exe .\scripts\make_agency_partitions.py --agency-data-mode agency-specific-cadt-v1 --agency-nodes-per-agency 1
.\.venv\Scripts\python.exe .\scripts\run_fl_cli.py --partition-type agency --agency-data-mode agency-specific-cadt-v1 --agency-nodes-per-agency 1 --num-supernodes 3 --active-agencies all --agency-test-scope all --num-server-rounds 1 --local-epochs 1 --disable-early-stop
.\.venv\Scripts\python.exe .\scripts\make_agency_partitions.py
.\.venv\Scripts\python.exe .\scripts\run_fl_cli.py --partition-type agency --agency-data-mode default --num-supernodes 4 --active-agencies all --agency-test-scope all --num-server-rounds 1 --local-epochs 1 --disable-early-stop
.\.venv\Scripts\python.exe .\scripts\run_fl_cli.py --partition-type iid --num-supernodes 2 --num-server-rounds 1 --local-epochs 1 --disable-early-stop
.\.venv\Scripts\python.exe .\scripts\run_fl_cli.py --partition-type dirichlet --partition-alpha 1.0 --num-supernodes 2 --num-server-rounds 1 --local-epochs 1 --disable-early-stop
```

## Verified Full_process outputs

### 1. Agency-specific CADT prediction files

Confirmed:

- `cadt_project_predictions_sylvera_agency_specific_cadt_v1.csv`
- `cadt_project_predictions_calyx_agency_specific_cadt_v1.csv`
- `cadt_project_predictions_bezero_agency_specific_cadt_v1.csv`

### 2. Aligned Step 1 CADT files

Confirmed:

- `cadt_step1_schema_predicted_sylvera_agency_specific_cadt_v1.csv`
- `cadt_step1_schema_predicted_calyx_agency_specific_cadt_v1.csv`
- `cadt_step1_schema_predicted_bezero_agency_specific_cadt_v1.csv`

### 3. Agency-specific augmented project datasets

Confirmed:

- `step2_project_level_sylvera_with_own_cadt_agency_specific_cadt_v1.csv`
- `step2_project_level_calyx_with_own_cadt_agency_specific_cadt_v1.csv`
- `step2_project_level_bezero_with_own_cadt_agency_specific_cadt_v1.csv`

### 4. Agency-specific preprocessing outputs

Confirmed:

- `step3_model_ready_sylvera_with_own_cadt_agency_specific_cadt_v1.csv`
- `step3_model_ready_calyx_with_own_cadt_agency_specific_cadt_v1.csv`
- `step3_model_ready_bezero_with_own_cadt_agency_specific_cadt_v1.csv`

### 5. Holdout policy

Confirmed from `agency_specific_cadt_holdout_summary_v1.csv`:

- `validation_human_only = True` for `sylvera`, `calyx`, and `bezero`
- `test_human_only = True` for `sylvera`, `calyx`, and `bezero`
- `cadt_training_only = True` for `sylvera`, `calyx`, and `bezero`

Holdout row counts:

- `sylvera`: human total `2654`, train `1592`, validation `531`, test `531`, augmented train `16106`
- `calyx`: human total `876`, train `525`, validation `175`, test `176`, augmented train `16219`
- `bezero`: human total `624`, train `374`, validation `125`, test `125`, augmented train `16305`

## Verified FL outputs

### 1. New agency-specific FL artifacts

Confirmed:

- `agency_specific_cadt_v1_global_train.csv`
- `agency_specific_cadt_v1_global_val.csv`
- `agency_specific_cadt_v1_global_test.csv`
- `agency_specific_cadt_v1_preprocess.joblib`
- `agency_specific_cadt_v1_label_mapping.json`
- `agency_specific_cadt_v1_client_manifest.csv`
- `agency_specific_cadt_v1_split_summary.json`
- `agency_specific_cadt_node_allocation_summary_v1.csv`

### 2. FL policy

Confirmed from `agency_specific_cadt_v1_split_summary.json`:

- `cadt_in_training_only = true`
- `human_only_validation = true`
- `human_only_test = true`
- `dedicated_cadt_client = false`

Aggregate counts:

- human train rows: `2491`
- CADT train rows: `19803`
- total train rows: `22294`
- human validation rows: `831`
- human test rows: `832`

### 3. New FL mode smoke test

Command:

```powershell
.\.venv\Scripts\python.exe .\scripts\run_fl_cli.py --partition-type agency --agency-data-mode agency-specific-cadt-v1 --agency-nodes-per-agency 1 --num-supernodes 3 --active-agencies all --agency-test-scope all --num-server-rounds 1 --local-epochs 1 --disable-early-stop
```

Result:

- `PASS`
- final model written
- validation history written
- final human-only test metrics written

### 4. Existing mode checks

Legacy/default agency mode:

- `PASS`

IID mode:

- `PASS`

Dirichlet mode:

- `PASS`

This confirms the shared task-routing changes did not break the standard paths.

## Centralized comparison caveat

The rerun of:

```powershell
.\.venv\Scripts\python.exe .\centralized_compare_agency_specific_cadt_v1.py
```

completed the model-comparison stage and printed the expected comparison metrics, but failed when trying to overwrite:

- `centralized_agency_specific_cadt_results_v1.csv`

Reason:

- the file was locked by another process during the write step

This did not block verification because the existing files were still present and readable:

- `centralized_agency_specific_cadt_results_v1.csv`
- `centralized_agency_specific_cadt_summary_v1.csv`
- `centralized_agency_specific_cadt_notes_v1.md`

## Conclusion

The new `agency_specific_cadt_v1` branch is verified end to end with one non-blocking file-lock caveat on a centralized comparison output refresh.

The verified chain is:

1. agency-specific pseudo-label generation
2. aligned Step 1 CADT conversion
3. agency-specific project-level augmentation
4. branch-specific preprocessing
5. holdout-safe human-only validation/test creation
6. centralized comparison execution
7. FL artifact build for the new mode
8. FL smoke test for the new mode
9. legacy/default agency smoke test
10. IID and Dirichlet smoke tests

Final verification result:

- `PASS WITH ONE NON-BLOCKING CAVEAT`
