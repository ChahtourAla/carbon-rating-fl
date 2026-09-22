# Result generation v2

This runbook is the authoritative order for generating revised-paper results. Run commands from `carbon_fl_xgboost_app` in PowerShell. Every output path is new; the commands refuse to overwrite an existing run.

## 1. Verify the stable protocol

```powershell
.\.venv\Scripts\python scripts\validate_experimental_protocol.py --protocol ..\configs\experimental_protocol_v2.json
.\.venv\Scripts\python scripts\generate_protocol_stability_report.py --config ..\configs\protocol_stability_report_v2.json --version protocol_stability_report_v2_manual_check
```

The first command validates the protocol schema. The second recreates the stability report. Continue only when it says `STABLE`.

## 2. Centralized and local validation selection

Use a fresh run label, for example `paper_v2_run1`:

```powershell
$Run = "paper_v2_run1"
$Seeds = 42,123,2026,777,1001
$Models = "logistic_regression","random_forest","lightgbm","catboost","xgboost"
$Agencies = "calyx","bezero","sylvera"

foreach ($Seed in $Seeds) {
  foreach ($Model in $Models) {
    .\.venv\Scripts\python scripts\run_experiment_v2.py centralized --seed $Seed --model $Model --output-dir "artifacts/experiments_v2/$Run/selection/centralized/$Model/seed_$Seed"
  }
  foreach ($Agency in $Agencies) {
    .\.venv\Scripts\python scripts\run_experiment_v2.py local --seed $Seed --agency $Agency --output-dir "artifacts/experiments_v2/$Run/selection/local/$Agency/seed_$Seed"
  }
}
```

These commands train only on human training data, select with human validation Macro-F1, and freeze the selected model. They do not load the final test set.

## 3. Prepare Scenario A and run human-only federation

```powershell
foreach ($Seed in $Seeds) {
  $Preprocessor = "../metadata/preprocessing_artifacts/preprocessing_v2/seed_$Seed/preprocessor.joblib"
  $Bundle = "artifacts/experiments_v2/$Run/bundles/scenario_a/seed_$Seed"
  .\.venv\Scripts\python scripts\prepare_scenario_a.py --seed $Seed --preprocessor $Preprocessor --output-dir $Bundle

  foreach ($Strategy in "fedxgb_bagging","fedxgb_cyclic") {
    .\.venv\Scripts\python scripts\run_experiment_v2.py federated --seed $Seed --strategy $Strategy --partition agency --scenario-a-bundle $Bundle --output-dir "artifacts/experiments_v2/$Run/selection/federated/agency/$Strategy/seed_$Seed"
    .\.venv\Scripts\python scripts\run_experiment_v2.py federated --seed $Seed --strategy $Strategy --partition iid --output-dir "artifacts/experiments_v2/$Run/selection/federated/iid/$Strategy/seed_$Seed"
    foreach ($Alpha in 1.0,0.5,0.1) {
      $AlphaName = $Alpha.ToString().Replace(".","_")
      .\.venv\Scripts\python scripts\run_experiment_v2.py federated --seed $Seed --strategy $Strategy --partition dirichlet --alpha $Alpha --output-dir "artifacts/experiments_v2/$Run/selection/federated/dirichlet_$AlphaName/$Strategy/seed_$Seed"
    }
  }
}
```

This creates the real three-agency experiment and controlled three-client IID/non-IID experiments. All fitting remains human-only and validation-only.

## 4. Generate federated-teacher CADT predictions

The primary teacher is the frozen Scenario A FedXgbBagging model for the same seed.

```powershell
foreach ($Seed in $Seeds) {
  $Bundle = "artifacts/experiments_v2/$Run/bundles/scenario_a/seed_$Seed"
  $Teacher = "artifacts/experiments_v2/$Run/selection/federated/agency/fedxgb_bagging/seed_$Seed/frozen/frozen_configuration.json"
  .\.venv\Scripts\python scripts\generate_federated_cadt_predictions.py --config ..\configs\cadt_federated_teacher_v2.json --scenario-a-bundle $Bundle --frozen-teacher $Teacher --cadt-input ..\Full_process\cadt_project_predictions.csv --output-dir "artifacts/experiments_v2/$Run/cadt_predictions/seed_$Seed"
}
```

This applies the frozen human-only federated teacher to CADT. It records probabilities, confidence, margin, hashes, seed, and lineage. It does not change raw CADT data.

## 5. Prepare and train the six CADT ablations

The six variant IDs are `human_only`, `human_raw_cadt`, `human_filtered_cadt`, `human_weighted_cadt`, `human_filtered_weighted_cadt`, and `final_confidence_reliability_aware`.

The final variant requires a JSON file containing validation-selected thresholds. The file must be frozen before any final-test evaluation. Never choose these thresholds from test performance.

```powershell
$Variants = "human_only","human_raw_cadt","human_filtered_cadt","human_weighted_cadt","human_filtered_weighted_cadt"
foreach ($Seed in $Seeds) {
  $Bundle = "artifacts/experiments_v2/$Run/bundles/scenario_a/seed_$Seed"
  $Teacher = "artifacts/experiments_v2/$Run/selection/federated/agency/fedxgb_bagging/seed_$Seed/frozen/frozen_configuration.json"
  $PredDir = "artifacts/experiments_v2/$Run/cadt_predictions/seed_$Seed"
  $Pred = "$PredDir/cadt_federated_teacher_predictions.csv"
  $Lineage = "$PredDir/teacher_lineage.json"
  $Preprocessor = "../metadata/preprocessing_artifacts/preprocessing_v2/seed_$Seed/preprocessor.joblib"
  foreach ($Variant in $Variants) {
    $VariantBundle = "artifacts/experiments_v2/$Run/bundles/cadt/$Variant/seed_$Seed"
    .\.venv\Scripts\python scripts\prepare_cadt_ablation.py --variant $Variant --scenario-a-bundle $Bundle --cadt-predictions $Pred --teacher-lineage $Lineage --frozen-teacher $Teacher --preprocessor $Preprocessor --output-directory $VariantBundle
    .\.venv\Scripts\python scripts\run_experiment_v2.py scenario-b --seed $Seed --strategy fedxgb_bagging --scenario-b-bundle $VariantBundle --output-dir "artifacts/experiments_v2/$Run/selection/cadt/$Variant/seed_$Seed"
  }
}
```

Declare the research-team-approved threshold candidates and their frozen Scenario B artifacts in a JSON manifest, then run `scripts/select_cadt_thresholds_v2.py --candidate-manifest <manifest> --output <new-selection.json>`. This selects strictly by validation Macro-F1. Repeat `prepare_cadt_ablation.py` for `final_confidence_reliability_aware` with `--selected-thresholds-json <new-selection.json> --selection-source human_validation_only`, then train it with the same `scenario-b` command. Candidate values are intentionally not invented by the code.

## 6. Reliability component and coefficient studies

Use `scripts/prepare_reliability_component_ablation.py` for the seven configured component variants and `scripts/prepare_coefficient_sensitivity_candidate.py` for the five configured coefficient candidates. Each generated bundle is trained with `run_experiment_v2.py scenario-b`. Both commands require the frozen validation-selected CADT policy via `--frozen-cadt-policy`. The final test remains inaccessible during these studies.

## 6a. Automated five-seed final CADT threshold selection

Before looking at candidate validation results, edit `configs/cadt_threshold_candidates_v1.json`. Add at least two justified candidate vectors, record the approver/date, and set `approval_status` to `approved`. The repository intentionally ships with an empty, pending catalog so it cannot invent a scientific threshold policy.

Run every approved candidate on all five seeds:

```powershell
python scripts\run_cadt_threshold_candidates_v2.py --run-root "artifacts/experiments_v2/$Run"
```

Select one vector by mean validation Macro-F1 across the five seeds:

```powershell
python scripts\select_cadt_thresholds_v2.py `
  --candidate-manifest "artifacts/experiments_v2/$Run/frozen_policies/cadt_threshold_candidate_manifest.json" `
  --output "artifacts/experiments_v2/$Run/frozen_policies/cadt_threshold_selection.json"
```

Prepare and train the frozen winning policy on all five seeds:

```powershell
python scripts\run_final_cadt_method_v2.py `
  --run-root "artifacts/experiments_v2/$Run" `
  --selection "artifacts/experiments_v2/$Run/frozen_policies/cadt_threshold_selection.json"
```

These commands never load the final test set. The selector uses mean validation Macro-F1, then mean validation accuracy and candidate ID only as deterministic tie-breakers.

## 7. One-time final test evaluation

Do this only after every compared configuration is frozen and no further method choice will be made.

```powershell
.\.venv\Scripts\python scripts\evaluate_frozen_v2.py --experiment-id <unique-experiment-label> --frozen-artifact <path-to-frozen_configuration.json> --output-dir <new-final-output-directory> --authorization-token I_AUTHORIZE_ONE_TIME_FINAL_TEST_EVALUATION
```

Run it once for each frozen seed/model that belongs in the final tables. It loads the shared locked human-only test split, evaluates the frozen model, and writes metrics plus an access log.

## 8. Aggregate results and make plots

```powershell
.\.venv\Scripts\python scripts\generate_results_v2.py --results-root "artifacts/experiments_v2/$Run/final" --output-dir "artifacts/experiments_v2/$Run/reports/paper_tables_and_plots"
```

This automatically creates raw per-seed CSV, mean/std/min/max JSON and CSV, a Markdown table with `mean ± std`, a Macro-F1 error-bar plot, and a seed-variation plot. It refuses duplicate experiment/seed records and never copies metrics manually.
