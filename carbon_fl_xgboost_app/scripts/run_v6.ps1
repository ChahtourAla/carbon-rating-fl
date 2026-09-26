[CmdletBinding()]
param(
    [ValidateSet('Prepare','Train','Reliability','Final','Reports','All')][string]$Stage = 'All',
    [Parameter(Mandatory=$true)][string]$RunName
)
$ErrorActionPreference = 'Stop'
Set-StrictMode -Version Latest
if ($RunName -notmatch '^complete_v6_[A-Za-z0-9_-]+$') { throw 'RunName must start with complete_v6_ and contain only letters, digits, underscores or hyphens.' }
Set-Location (Split-Path $PSScriptRoot -Parent)
$PythonExe = Join-Path (Get-Location) '.venv/Scripts/python.exe'
if (-not (Test-Path $PythonExe)) { throw 'Project .venv is missing. See the v6 runbook setup commands.' }
function python {
    & $PythonExe @args
    if ($LASTEXITCODE -ne 0) { throw "Python failed (exit $LASTEXITCODE): $args" }
}
$Config = '../configs/experiment_execution_v6.json'
$Seeds = 42,123,2026,777,1001
$Models = 'logistic_regression','random_forest','lightgbm','catboost','xgboost'
$Agencies = 'calyx','bezero','sylvera'
$Strategies = 'fedxgb_bagging','fedxgb_cyclic'
$RunRoot = "artifacts/experiments_v6/$RunName"
$LogRoot = 'artifacts/v6_run_logs'
New-Item -ItemType Directory -Force $LogRoot | Out-Null
Start-Transcript -Path "$LogRoot/${RunName}_${Stage}_$(Get-Date -Format 'yyyyMMdd_HHmmss').log"
try {

if ($Stage -in @('All','Prepare')) {
python scripts\validate_experimental_protocol.py --protocol ..\configs\experimental_protocol_v3.json
python -m pytest
python -m compileall carbon_fl_xgboost scripts tests

python scripts\generate_project_group_splits.py `
  --version project_group_splits_v3_75_10_15 `
  --config ..\configs\project_group_splits_v3.json

python scripts\audit_project_group_splits_v2.py `
  --config ..\configs\project_group_split_audit_v3.json `
  --version project_group_split_audit_v3_75_10_15

python scripts\generate_real_agency_partitions.py `
  --human-rating-records ..\derived_data\human_only_project_datasets\human_only_project_dataset_v2\human_rating_records.csv `
  --human-projects ..\derived_data\human_only_project_datasets\human_only_project_dataset_v2\human_projects_model_ready.csv `
  --split-registry ..\derived_data\project_group_splits\project_group_splits_v3_75_10_15\split_assignment_registry.csv `
  --all-seeds `
  --config ..\configs\real_agency_partitions_v3.json `
  --output-directory ..\derived_data\real_agency_partitions\real_agency_human_only_partitions_v3_75_10_15

python scripts\fit_approved_preprocessors.py --config ..\configs\preprocessing_v3.json

python scripts/check_v6_readiness.py --phase prepared

}

if ($Stage -in @('All','Train')) {
python scripts/check_v6_readiness.py --phase prepared
foreach ($Seed in $Seeds) {
  foreach ($Model in $Models) {
    $Out = "$RunRoot/selection/centralized/$Model/seed_$Seed"
    if (-not (Test-Path "$Out/frozen/frozen_configuration.json")) {
      python scripts\run_experiment_v2.py --config $Config centralized `
        --seed $Seed --model $Model --output-dir $Out
      if ($LASTEXITCODE -ne 0) { throw "Centralized failed: $Model seed $Seed" }
    }
  }
  foreach ($Agency in $Agencies) {
    $Out = "$RunRoot/selection/local/$Agency/seed_$Seed"
    if (-not (Test-Path "$Out/frozen/frozen_configuration.json")) {
      python scripts\run_experiment_v2.py --config $Config local `
        --seed $Seed --agency $Agency --output-dir $Out
      if ($LASTEXITCODE -ne 0) { throw "Local failed: $Agency seed $Seed" }
    }
  }
}

foreach ($Seed in $Seeds) {
  $Prep = "../metadata/preprocessing_artifacts/preprocessing_v3_75_10_15/seed_$Seed/preprocessor.joblib"
  $Bundle = "$RunRoot/bundles/scenario_a/seed_$Seed"
  if (-not (Test-Path "$Bundle/scenario_a_config_snapshot.json")) {
    python scripts\prepare_scenario_a.py --seed $Seed --preprocessor $Prep `
      --config ..\configs\scenario_a_federated_human_only_v3.json --output-dir $Bundle
  }
  foreach ($Strategy in $Strategies) {
    $Out = "$RunRoot/selection/federated_search/agency/$Strategy/seed_$Seed"
    if (-not (Test-Path "$Out/selected_federated_policy.json")) {
      python scripts\run_federated_search_v3.py --config $Config --seed $Seed `
        --strategy $Strategy --partition agency --scenario-a-bundle $Bundle --output-dir $Out
      if ($LASTEXITCODE -ne 0) { throw "Agency FL failed: $Strategy seed $Seed" }
    }
  }
}

foreach ($Seed in $Seeds) {
  foreach ($Strategy in $Strategies) {
    $Out = "$RunRoot/selection/federated_controlled/iid/$Strategy/seed_$Seed"
    if (-not (Test-Path "$Out/frozen/frozen_configuration.json")) {
      python scripts\run_experiment_v2.py --config $Config federated --seed $Seed `
        --strategy $Strategy --partition iid --output-dir $Out
    }
    foreach ($Alpha in 1.0,0.5,0.1) {
      $AlphaName = $Alpha.ToString("0.0", [Globalization.CultureInfo]::InvariantCulture).Replace(".","_")
      $Out = "$RunRoot/selection/federated_controlled/dirichlet_alpha_$AlphaName/$Strategy/seed_$Seed"
      if (-not (Test-Path "$Out/frozen/frozen_configuration.json")) {
        python scripts\run_experiment_v2.py --config $Config federated --seed $Seed `
          --strategy $Strategy --partition dirichlet --alpha $Alpha --output-dir $Out
      }
      if ($LASTEXITCODE -ne 0) { throw "Controlled FL failed: $Strategy alpha $Alpha seed $Seed" }
    }
  }
}

foreach ($Seed in $Seeds) {
  $Policy = Get-Content "$RunRoot/selection/federated_search/agency/fedxgb_bagging/seed_$Seed/selected_federated_policy.json" -Raw | ConvertFrom-Json
  $Teacher = $Policy.selected_candidate.frozen_artifact
  python scripts\generate_federated_cadt_predictions.py `
    --config ..\configs\cadt_federated_teacher_v4.json `
    --scenario-a-bundle "$RunRoot/bundles/scenario_a/seed_$Seed" `
    --frozen-teacher $Teacher `
    --cadt-input ..\Full_process\cadt_project_predictions.csv `
    --output-dir "$RunRoot/cadt_predictions/seed_$Seed"
  if ($LASTEXITCODE -ne 0) { throw "CADT prediction failed: seed $Seed" }
}

$Variants = "human_only","human_raw_cadt","human_filtered_cadt","human_weighted_cadt","human_filtered_weighted_cadt"
foreach ($Seed in $Seeds) {
  $ScenarioA = "$RunRoot/bundles/scenario_a/seed_$Seed"
  $PredDir = "$RunRoot/cadt_predictions/seed_$Seed"
  $TeacherPolicy = Get-Content "$RunRoot/selection/federated_search/agency/fedxgb_bagging/seed_$Seed/selected_federated_policy.json" -Raw | ConvertFrom-Json
  $Teacher = $TeacherPolicy.selected_candidate.frozen_artifact
  $Prep = "../metadata/preprocessing_artifacts/preprocessing_v3_75_10_15/seed_$Seed/preprocessor.joblib"
  foreach ($Variant in $Variants) {
    $Bundle = "$RunRoot/bundles/cadt_ablations/$Variant/seed_$Seed"
    $Out = "$RunRoot/selection/cadt_ablations/$Variant/seed_$Seed"
    python scripts\prepare_cadt_ablation.py --variant $Variant `
      --scenario-a-bundle $ScenarioA `
      --cadt-predictions "$PredDir/cadt_federated_teacher_predictions.csv" `
      --teacher-lineage "$PredDir/teacher_lineage.json" `
      --frozen-teacher $Teacher --preprocessor $Prep --output-directory $Bundle
    if ($LASTEXITCODE -ne 0) { throw "CADT bundle failed: $Variant seed $Seed" }
    python scripts\run_experiment_v2.py --config $Config scenario-b --seed $Seed `
      --strategy fedxgb_bagging --scenario-b-bundle $Bundle --output-dir $Out
    if ($LASTEXITCODE -ne 0) { throw "CADT training failed: $Variant seed $Seed" }
  }
}

python scripts\run_cadt_threshold_candidates_v2.py `
  --run-root $RunRoot --execution-config $Config `
  --catalog ..\configs\cadt_threshold_candidates_v1.json

python scripts\select_cadt_thresholds_v2.py `
  --candidate-manifest "$RunRoot/frozen_policies/cadt_threshold_candidate_manifest.json" `
  --output "$RunRoot/frozen_policies/cadt_threshold_selection.json"

python scripts\run_final_cadt_method_v2.py `
  --run-root $RunRoot `
  --selection "$RunRoot/frozen_policies/cadt_threshold_selection.json" `
  --execution-config $Config

}

if ($Stage -in @('All','Train','Reliability')) {
python scripts\materialize_frozen_cadt_policy_v5.py `
  --selection "$RunRoot/frozen_policies/cadt_threshold_selection.json" `
  --output "$RunRoot/frozen_policies/resolved_final_cadt_policy.json"

$FrozenCadtPolicy = "$RunRoot/frozen_policies/resolved_final_cadt_policy.json"
$ReliabilityVariants = "remove_domain_similarity","remove_metadata_completeness","remove_registry_recognition","remove_methodology_availability_recognition","remove_date_availability_validity","equal_coefficients","existing_coefficients"
$CoefficientCandidates = "current_coefficients","equal_coefficients","higher_domain_emphasis","higher_completeness_emphasis","reduced_metadata_indicator_emphasis"

foreach ($Seed in $Seeds) {
  $ScenarioA = "$RunRoot/bundles/scenario_a/seed_$Seed"
  $PredDir = "$RunRoot/cadt_predictions/seed_$Seed"
  $TeacherPolicy = Get-Content "$RunRoot/selection/federated_search/agency/fedxgb_bagging/seed_$Seed/selected_federated_policy.json" -Raw | ConvertFrom-Json
  $Teacher = $TeacherPolicy.selected_candidate.frozen_artifact
  $Prep = "../metadata/preprocessing_artifacts/preprocessing_v3_75_10_15/seed_$Seed/preprocessor.joblib"

  foreach ($Variant in $ReliabilityVariants) {
    $Bundle = "$RunRoot/bundles/reliability_component_ablations/$Variant/seed_$Seed"
    $Out = "$RunRoot/selection/reliability_component_ablations/$Variant/seed_$Seed"
    python scripts\prepare_reliability_component_ablation.py --variant $Variant `
      --scenario-a-bundle $ScenarioA --cadt-predictions "$PredDir/cadt_federated_teacher_predictions.csv" `
      --teacher-lineage "$PredDir/teacher_lineage.json" --frozen-teacher $Teacher `
      --preprocessor $Prep --frozen-cadt-policy $FrozenCadtPolicy --output-directory $Bundle
    python scripts\run_experiment_v2.py --config $Config scenario-b --seed $Seed `
      --strategy fedxgb_bagging --scenario-b-bundle $Bundle --output-dir $Out
    if ($LASTEXITCODE -ne 0) { throw "Reliability ablation failed: $Variant seed $Seed" }
  }

  foreach ($Candidate in $CoefficientCandidates) {
    $Bundle = "$RunRoot/bundles/coefficient_sensitivity/$Candidate/seed_$Seed"
    $Out = "$RunRoot/selection/coefficient_sensitivity/$Candidate/seed_$Seed"
    python scripts\prepare_coefficient_sensitivity_candidate.py --candidate $Candidate `
      --scenario-a-bundle $ScenarioA --cadt-predictions "$PredDir/cadt_federated_teacher_predictions.csv" `
      --teacher-lineage "$PredDir/teacher_lineage.json" --frozen-teacher $Teacher `
      --preprocessor $Prep --frozen-cadt-policy $FrozenCadtPolicy --output-directory $Bundle
    python scripts\run_experiment_v2.py --config $Config scenario-b --seed $Seed `
      --strategy fedxgb_bagging --scenario-b-bundle $Bundle --output-dir $Out
    if ($LASTEXITCODE -ne 0) { throw "Coefficient sensitivity failed: $Candidate seed $Seed" }
  }
}

}

if ($Stage -in @('All','Final')) {

python scripts/check_v6_readiness.py --phase trained --run-root $RunRoot
$ManifestPath = "$RunRoot/final_evaluation_manifest_v6.json"
if (-not (Test-Path $ManifestPath)) {
    python scripts/build_final_evaluation_manifest_v6.py --source-run $RunRoot --preprocessing-root ../metadata/preprocessing_artifacts/preprocessing_v3_75_10_15 --output $ManifestPath
}
$Manifest = Get-Content $ManifestPath -Raw | ConvertFrom-Json
if ($Manifest.configuration_count -ne 120) { throw 'Expected exactly 120 frozen final evaluations.' }
foreach ($Entry in $Manifest.configurations) {
    if ((Get-FileHash -LiteralPath $Entry.model_artifact -Algorithm SHA256).Hash.ToLowerInvariant() -ne $Entry.model_sha256) { throw 'Model hash changed after manifest freeze.' }
    if ((Get-FileHash -LiteralPath $Entry.preprocessor -Algorithm SHA256).Hash.ToLowerInvariant() -ne $Entry.preprocessor_sha256) { throw 'Preprocessor hash changed after manifest freeze.' }
    $Out = "$RunRoot/final/$($Entry.experiment_family)/$($Entry.method)/$($Entry.partition)/seed_$($Entry.seed)"
    if (Test-Path "$Out/final_test_result.json") {
        if (-not (Test-Path "$Out/final_test_access_log.json")) { throw "Incomplete final access record: $Out" }
        Write-Host "SKIP existing final evaluation: $Out"
        continue
    }
    if (Test-Path $Out) { throw "Partial final evaluation requires inspection: $Out" }
    $Id = "$RunName-$($Entry.experiment_family)-$($Entry.method)-$($Entry.partition)-seed_$($Entry.seed)"
    python scripts/evaluate_frozen_v2.py --config $Config --frozen-artifact $Entry.frozen_configuration --output-dir $Out --experiment-id $Id --authorization-token I_AUTHORIZE_ONE_TIME_FINAL_TEST_EVALUATION
}

}

if ($Stage -in @('All','Reports')) {

python scripts/check_v6_readiness.py --phase final --run-root $RunRoot
python scripts/generate_paper_reports_v5.py --run-root $RunRoot --output-dir "$RunRoot/validation_report_v6" --report-label V6
python scripts/package_results_v6.py --run-root $RunRoot
python scripts/generate_final_plots_v6.py --run-root $RunRoot
python scripts/finish_v6_package.py --run-root $RunRoot

}

} finally { Stop-Transcript }
