param([string]$Campaign = 'artifacts/comparison/pub_main10')
$ErrorActionPreference = 'Stop'
$Project = (Resolve-Path (Join-Path $PSScriptRoot '..')).Path
Set-Location -LiteralPath $Project
$Python = (Resolve-Path '.venv/Scripts/python.exe').Path
$Profiles = 'rpc_profiles.public.json'
$Report = "$Campaign`_report"
if (-not (Test-Path -LiteralPath 'artifacts/v7_inputs/input_lock.json')) {
    throw 'Frozen V7 inputs are missing. Do not regenerate different inputs.'
}
if (-not (Test-Path -LiteralPath '.env')) { throw 'Existing wallet .env is missing.' }
$ProfileData = Get-Content -LiteralPath $Profiles -Raw | ConvertFrom-Json
if (@($ProfileData.profiles.PSObject.Properties).Count -ne 17) {
    throw 'Expected the all-17 public RPC configuration.'
}
if (-not (Test-Path -LiteralPath "$Campaign/campaign.json")) {
    & $Python -m src.campaign --profile-config $Profiles plan --output $Campaign --stage main --repetitions 10 --random-seed 2026
    if ($LASTEXITCODE -ne 0) { throw 'Planning failed; no training was launched.' }
}
$Plan = Get-Content -LiteralPath "$Campaign/campaign.json" -Raw | ConvertFrom-Json
if ($Plan.stage -ne 'main' -or $Plan.jobs.Count -ne 850 -or $Plan.repetitions -ne 10) {
    throw 'Expected a main campaign with 850 scheduled attempts and ten repetitions.'
}
# Hash, software, endpoint binding and unresolved-submission checks are enforced
# again by the Python runner. Never patch an existing plan to bypass them.
$Services = @(& "$PSScriptRoot/native-services.ps1" status)
$Running = @($Services | Where-Object { $_.running }).Count
if ($Running -eq 0) {
    & "$PSScriptRoot/native-services.ps1" start
} elseif ($Running -ne 8) {
    throw 'Only some native services are running. Inspect status; do not start another training launcher.'
}
$Services = @(& "$PSScriptRoot/native-services.ps1" status)
if (@($Services | Where-Object { $_.running }).Count -ne 8) {
    throw 'Eight native services are required.'
}
Write-Host 'Launching up to 850 remaining attempts sequentially. Public testnet transactions WILL be submitted.'
Write-Host 'Safe preflight failures continue; uncertain submissions/workers pause. Existing terminal attempts are skipped.'
$RunExit = 1
try {
    & $Python -m src.campaign --profile-config $Profiles run --campaign $Campaign --max-attempts 850 --failure-policy continue-safe
    $RunExit = $LASTEXITCODE
} finally {
    & $Python -m src.campaign --profile-config $Profiles report --campaign $Campaign --output $Report
    if ($LASTEXITCODE -ne 0) { Write-Warning 'Report generation failed; original attempt artifacts are preserved.' }
    Write-Host "Results: $Campaign"
    Write-Host "Report/dashboard: $Report"
}
if ($RunExit -ne 0) {
    throw 'Campaign paused. Inspect saved failure evidence and reconcile before running this command again.'
}
