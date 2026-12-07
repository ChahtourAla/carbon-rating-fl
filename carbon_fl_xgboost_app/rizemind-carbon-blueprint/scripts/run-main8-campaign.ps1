param(
    [string]$Campaign = 'artifacts/comparison/main8_v1',
    [ValidateRange(1,400)][int]$MaxAttempts = 400
)
$ErrorActionPreference = 'Stop'
$Project = (Resolve-Path (Join-Path $PSScriptRoot '..')).Path
Set-Location -LiteralPath $Project
$Python = (Resolve-Path '.venv/Scripts/python.exe').Path
$Profiles = 'rpc_profiles.main8.json'
# Previous campaigns remain historical; never bypass unsettled signer activity.
$OldStates = 'artifacts/comparison/main12_v1/states'
if (Test-Path -LiteralPath $OldStates) {
    foreach ($StateFile in Get-ChildItem -LiteralPath $OldStates -Filter '*.json') {
        $State = Get-Content -LiteralPath $StateFile.FullName -Raw | ConvertFrom-Json
        $Closed = "artifacts/comparison/main12_v1/$($StateFile.BaseName)/j/reconciled.json"
        if ($State.status -ne 'completed' -and -not (Test-Path -LiteralPath $Closed)) {
            throw "Previous campaign attempt $($StateFile.BaseName) requires stopping services and reconciliation with rpc_profiles.main12.json before starting main8."
        }
    }
}
$Report = "$Campaign`_report_$(Get-Date -Format yyMMdd_HHmmss)"
if (-not (Test-Path -LiteralPath '.env')) { throw 'Existing wallet .env is missing.' }
if (-not (Test-Path -LiteralPath 'artifacts/v7_inputs/input_lock.json')) { throw 'Frozen V7 inputs are missing.' }
$ProfileData = Get-Content -LiteralPath $Profiles -Raw | ConvertFrom-Json
if (@($ProfileData.profiles.PSObject.Properties).Count -ne 8) { throw 'Expected the selected eight profiles.' }
if (-not (Test-Path -LiteralPath "$Campaign/campaign.json")) {
    & $Python -m src.campaign --profile-config $Profiles plan --output $Campaign --stage main --repetitions 10 --random-seed 2026
    if ($LASTEXITCODE -ne 0) { throw 'Planning failed; no training launched.' }
}
$Plan = Get-Content -LiteralPath "$Campaign/campaign.json" -Raw | ConvertFrom-Json
if ($Plan.stage -ne 'main' -or $Plan.jobs.Count -ne 400 -or $Plan.repetitions -ne 10 -or $Plan.seeds.Count -ne 5) {
    throw 'Expected the frozen 400-attempt main plan.'
}
# Python verifies plan seal, current source/input hashes, endpoint bindings and
# unresolved submissions. Existing terminal attempts are skipped, never replayed.
$Services = @(& "$PSScriptRoot/native-services.ps1" status)
$Running = @($Services | Where-Object { $_.running }).Count
if ($Running -eq 0) {
    & "$PSScriptRoot/native-services.ps1" start
} elseif ($Running -ne 8) {
    throw 'Only some native services are running. Inspect status; do not start a competing launcher.'
}
if (@(& "$PSScriptRoot/native-services.ps1" status | Where-Object { $_.running }).Count -ne 8) {
    throw 'Eight native services must be running.'
}
Write-Host 'MAIN: 8 RPC endpoints x 5 seeds x 10 scheduled attempts = 400. Execution is sequential.'
Write-Host 'This command submits public TESTNET transactions. Read checks do not guarantee write access or sustained capacity.'
Write-Host 'Safe preflight failures continue. Uncertain submissions/workers pause; failures remain in the denominator.'
$RunExit = 1
try {
    & $Python -m src.campaign --profile-config $Profiles run --campaign $Campaign --max-attempts $MaxAttempts --failure-policy continue-safe
    $RunExit = $LASTEXITCODE
} finally {
    & $Python -m src.campaign --profile-config $Profiles report --campaign $Campaign --output $Report
    if ($LASTEXITCODE -ne 0) { Write-Warning 'Report generation failed; saved attempts remain preserved.' }
    Write-Host "Results: $Campaign"
    Write-Host "Report/dashboard: $Report"
}
if ($RunExit -ne 0) { throw 'Campaign paused. Inspect diagnostics and reconcile before continuing this SAME campaign.' }
