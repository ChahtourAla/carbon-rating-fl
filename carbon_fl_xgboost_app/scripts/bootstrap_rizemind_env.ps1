param(
  [string]$Python314Path = "C:\Users\AV11150\AppData\Local\Programs\Python\Python314\python.exe",
  [string]$VenvName = ".venv-rizemind",
  [switch]$InstallLocalProject,
  [switch]$InstallWeb3,
  [switch]$InstallRizemind,
  [switch]$InstallUv
)

$ErrorActionPreference = "Stop"

function Write-Step {
  param([string]$Message)
  Write-Host ""
  Write-Host "==> $Message"
}

if (-not (Test-Path $Python314Path)) {
  throw "Python 3.14 not found at $Python314Path"
}

$repoRoot = Resolve-Path (Join-Path $PSScriptRoot "..")
$venvPath = Join-Path $repoRoot $VenvName

Write-Step "Creating clean Python 3.14 virtual environment at $venvPath"
if (Test-Path $venvPath) {
  throw "Target venv already exists: $venvPath. Delete it explicitly if you want to recreate it."
}

& $Python314Path -m venv $venvPath

$venvPython = Join-Path $venvPath "Scripts\python.exe"
if (-not (Test-Path $venvPython)) {
  throw "Failed to create venv Python at $venvPython"
}

Write-Step "Upgrading pip, setuptools, and wheel"
& $venvPython -m pip install --upgrade pip setuptools wheel

if ($InstallUv.IsPresent) {
  Write-Step "Installing uv into $VenvName"
  & $venvPython -m pip install uv
}

if ($InstallLocalProject.IsPresent) {
  Write-Step "Installing the local Flower/XGBoost project into $VenvName"
  Push-Location $repoRoot
  try {
    & $venvPython -m pip install -e . "flwr[simulation]"
  } finally {
    Pop-Location
  }
}

if ($InstallWeb3.IsPresent) {
  Write-Step "Installing web3 into $VenvName"
  & $venvPython -m pip install web3
}

if ($InstallRizemind.IsPresent) {
  Write-Step "Installing rizemind into $VenvName"
  & $venvPython -m pip install rizemind
}

Write-Step "Environment summary"
& $venvPython -V
& $venvPython -m pip --version

Write-Host ""
Write-Host "Done."
Write-Host "Current repo venv was not modified."
Write-Host "Activate with:"
Write-Host "  .\$VenvName\Scripts\Activate.ps1"
