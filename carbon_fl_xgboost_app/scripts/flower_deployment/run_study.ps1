param(
    [Parameter(Mandatory = $true)][ValidatePattern('^[A-Za-z0-9_-]+$')][string]$RunId,
    [Parameter(Mandatory = $true)][string]$V7Root,
    [Parameter(Mandatory = $true)][string]$DiagnosticRoot,
    [Parameter(Mandatory = $true)][string]$RunsRoot,
    [string]$ReuseA42Final = ''
)
$ErrorActionPreference = 'Stop'
$AppRoot = (Resolve-Path (Join-Path $PSScriptRoot '..\..')).Path
$Python = Join-Path $AppRoot '.venv\Scripts\python.exe'
$V7Root = (Resolve-Path -LiteralPath $V7Root).Path
$DiagnosticRoot = (Resolve-Path -LiteralPath $DiagnosticRoot).Path
$RunsRoot = (Resolve-Path -LiteralPath $RunsRoot).Path
$manifestPath = Join-Path $RunsRoot "$RunId.manifest.json"
$progressPath = Join-Path $RunsRoot "$RunId.progress.jsonl"
if ((Test-Path -LiteralPath $manifestPath) -or (Test-Path -LiteralPath $progressPath)) { throw 'Refusing to overwrite study metadata.' }
New-Item -ItemType File -Path $progressPath | Out-Null
$manifest = [ordered]@{ study = $RunId; A = [ordered]@{}; B = [ordered]@{} }
Push-Location $AppRoot
try {
    foreach ($scenario in @('B', 'A')) {
        foreach ($seed in @(42,123,2026,777,1001)) {
            $output = Join-Path $RunsRoot "${RunId}_${scenario}${seed}"
            $policy = Join-Path $V7Root "selection/federated_search/agency/fedxgb_bagging/seed_$seed/selected_federated_policy.json"
            $selection = Get-Content -LiteralPath $policy -Raw | ConvertFrom-Json
            $frozen = ''
            if ($scenario -eq 'A') {
                $bundle = Join-Path $V7Root "bundles/scenario_a/seed_$seed"
                $historical = Join-Path $V7Root "selection/federated_search/agency/fedxgb_bagging/seed_$seed/$($selection.selected_candidate.candidate_id)"
            } else {
                $statusPath = Join-Path $DiagnosticRoot "models/cadt_equal/seed_$seed/status.json"
                $status = Get-Content -LiteralPath $statusPath -Raw | ConvertFrom-Json
                $historical = $status.attempt
                $frozen = Join-Path $historical 'frozen.json'
                $bundle = Join-Path $RunsRoot "${RunId}_bundle_B$seed"
                & $Python -B (Join-Path $PSScriptRoot 'build_diagnostic_bundle.py') --reference-run $V7Root --diagnostic-attempt $historical --seed $seed --output $bundle
                if ($LASTEXITCODE -ne 0) { throw "Diagnostic adapter failed for seed $seed" }
            }
            $arguments = @{ Seed=$seed; Scenario=$scenario; BundleRoot=$bundle; PolicyPath=$policy; OutputRoot=$output }
            if ($frozen) { $arguments.DiagnosticFrozen = $frozen }
            & (Join-Path $PSScriptRoot 'run_deployment_seed.ps1') @arguments
            & $Python -B (Join-Path $PSScriptRoot 'replay_emulation.py') --deployment $output --output "$output/emulation"
            if ($LASTEXITCODE -ne 0) { throw "Emulation replay failed for $scenario $seed" }
            & $Python -B (Join-Path $PSScriptRoot 'verify_historical.py') --replay "$output/emulation" --historical $historical --bundle $bundle --scenario $scenario
            if ($LASTEXITCODE -ne 0) { throw "Historical parity failed for $scenario $seed" }
            & $Python -B (Join-Path $PSScriptRoot 'verify_parity.py') --flower-run "$output/training" --emulation-run "$output/emulation"
            if ($LASTEXITCODE -ne 0) { throw "Flower parity failed for $scenario $seed" }
            if ($scenario -eq 'A' -and $seed -eq 42 -and $ReuseA42Final) {
                $prior = (Resolve-Path -LiteralPath $ReuseA42Final).Path
                $priorArtifact = Get-Content -LiteralPath (Join-Path $prior 'training/frozen/frozen_configuration.json') -Raw | ConvertFrom-Json
                $currentArtifact = Get-Content -LiteralPath "$output/training/frozen/frozen_configuration.json" -Raw | ConvertFrom-Json
                if ($priorArtifact.model_sha256 -ne $currentArtifact.model_sha256) { throw 'Cannot reuse final result: selected model bytes differ.' }
                if (-not (Test-Path -LiteralPath (Join-Path $prior 'final/final_test_access_log.json'))) { throw 'Prior final-test gate record is missing.' }
                Copy-Item -LiteralPath (Join-Path $prior 'final') -Destination "$output/final" -Recurse
                @{ source_run = $prior; reason = 'identical selected model SHA-256; avoid a repeated final-test access' } |
                    ConvertTo-Json | Set-Content -LiteralPath "$output/final/reused_final_evaluation.json" -Encoding utf8
            } else {
                & $Python -B scripts/evaluate_frozen_v2.py --config ../configs/experiment_execution_v7.json `
                    --frozen-artifact "$output/training/frozen/frozen_configuration.json" --output-dir "$output/final" `
                    --experiment-id "flower_${scenario}_$seed" --authorization-token I_AUTHORIZE_ONE_TIME_FINAL_TEST_EVALUATION
                if ($LASTEXITCODE -ne 0) { throw "Final evaluation failed for $scenario $seed" }
            }
            if ($scenario -eq 'A') {
                $referenceMetrics = Join-Path $V7Root 'reports/final_test_all_seed_results.csv'
            } else {
                $analysis = Get-Content -LiteralPath (Join-Path $DiagnosticRoot 'analyses/test/49f577cfd58fabfd/status.json') -Raw | ConvertFrom-Json
                $referenceMetrics = Join-Path $analysis.attempt 'per_seed_metrics.csv'
            }
            & $Python -B (Join-Path $PSScriptRoot 'verify_final_metrics.py') --final-csv "$output/final/final_test_metrics.csv" `
                --reference-csv $referenceMetrics --scenario $scenario --seed $seed --output "$output/final/reference_comparison_current.json"
            if ($LASTEXITCODE -ne 0) { throw "Final metrics differ from the saved reference for $scenario $seed" }
            $manifest[$scenario]["$seed"] = $output
            @{ scenario = $scenario; seed = $seed; output = $output; status = 'verified' } |
                ConvertTo-Json -Compress | Add-Content -LiteralPath $progressPath -Encoding utf8
            # No summary is written until all ten runs have passed.
            Write-Output "Completed and checked scenario $scenario seed $seed"
        }
    }
    $manifest | ConvertTo-Json -Depth 5 | Set-Content -LiteralPath $manifestPath -Encoding utf8
} finally { Pop-Location }
