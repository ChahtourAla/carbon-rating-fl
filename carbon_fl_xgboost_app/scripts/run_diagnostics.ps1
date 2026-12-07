[CmdletBinding()]
param(
    [Parameter(Mandatory=$true)]
    [ValidateSet('list','plan','prepare','audit','train','export-reference','evaluate','analyze','report','status','smoke')]
    [string]$Stage,
    [Parameter(Mandatory=$true)][string]$RunName,
    [string]$Group = 'all',
    [string]$Experiments = '',
    [ValidateSet('validation','test')][string]$Split = 'validation',
    [string]$Config = '',
    [switch]$SmokeMode,
    [switch]$AllowFollowupTest,
    [switch]$RequireComplete
)
$ErrorActionPreference = 'Stop'
Set-StrictMode -Version Latest
if ($RunName -notmatch '^diag_[A-Za-z0-9_-]+$') { throw 'Use a run name starting diag_ with letters, numbers, _ or - only.' }
$AppRoot = Split-Path $PSScriptRoot -Parent
$PythonExe = Join-Path $AppRoot '.venv/Scripts/python.exe'
if (-not (Test-Path -LiteralPath $PythonExe)) { throw 'Missing project Python environment. See docs/DIAGNOSTICS_RUN_GUIDE.md.' }
$Arguments = @((Join-Path $PSScriptRoot 'run_diagnostics.py'), $Stage, '--run', $RunName, '--group', $Group, '--split', $Split)
if ($Experiments) { $Arguments += @('--experiments', $Experiments) }
if ($Config) { $Arguments += @('--config', $Config) }
if ($SmokeMode) { $Arguments += '--smoke-mode' }
if ($AllowFollowupTest) { $Arguments += '--allow-followup-test' }
if ($RequireComplete) { $Arguments += '--require-complete' }
$LogRoot = Join-Path $AppRoot 'artifacts/diagnostic_logs'
New-Item -ItemType Directory -Force -Path $LogRoot | Out-Null
$LogPath = Join-Path $LogRoot ("{0}_{1}_{2}.log" -f $RunName,$Stage,(Get-Date -Format 'yyyyMMdd_HHmmss'))
Start-Transcript -Path $LogPath | Out-Null
try {
    & $PythonExe @Arguments
    if ($LASTEXITCODE -ne 0) { throw "Diagnostic stage '$Stage' failed (exit $LASTEXITCODE). See $LogPath" }
} finally {
    Stop-Transcript | Out-Null
}
