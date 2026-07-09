param(
  [string]$Python314Path = "C:\Users\AV11150\AppData\Local\Programs\Python\Python314\python.exe",
  [string]$RepoVenvPython = ".\.venv\Scripts\python.exe"
)

$ErrorActionPreference = "Stop"

function Write-Status {
  param(
    [string]$Level,
    [string]$Name,
    [string]$Detail
  )
  Write-Host ("{0,-6} {1,-24} {2}" -f $Level, $Name, $Detail)
}

function Test-Tool {
  param([string]$Name)
  $cmd = Get-Command $Name -ErrorAction SilentlyContinue
  if ($null -eq $cmd) {
    Write-Status "MISS" $Name "not found"
    return $false
  }
  Write-Status "OK" $Name $cmd.Source
  return $true
}

function Test-Python {
  param(
    [string]$Label,
    [string]$Path
  )
  if (-not (Test-Path $Path)) {
    Write-Status "MISS" $Label "$Path not found"
    return $false
  }
  $version = & $Path -V 2>&1
  Write-Status "OK" $Label $version
  return $true
}

function Test-PythonImport {
  param(
    [string]$Label,
    [string]$PythonPath,
    [string]$ModuleName
  )
  if (-not (Test-Path $PythonPath)) {
    Write-Status "MISS" $Label "python not found"
    return $false
  }
  $cmd = "import importlib.util; print(bool(importlib.util.find_spec('$ModuleName')))"
  $result = (& $PythonPath -c $cmd 2>$null).Trim()
  if ($result -eq "True") {
    Write-Status "OK" $Label "$ModuleName importable"
    return $true
  }
  Write-Status "MISS" $Label "$ModuleName not installed"
  return $false
}

Write-Host ""
Write-Host "Rizemind Local Network Preflight"
Write-Host ""

$repoPythonOk = Test-Python "repo-venv" $RepoVenvPython
$py314Ok = Test-Python "python-3.14" $Python314Path

if ($repoPythonOk) {
  $repoVersion = (& $RepoVenvPython -c "import sys; print(f'{sys.version_info.major}.{sys.version_info.minor}')").Trim()
  if ($repoVersion -lt "3.12") {
    Write-Status "WARN" "repo-venv" "Rizemind requires Python >= 3.12; current repo venv is $repoVersion"
  }
}

Test-Tool "docker" | Out-Null
Test-Tool "uv" | Out-Null
Test-Tool "anvil" | Out-Null
Test-Tool "forge" | Out-Null
Test-Tool "cast" | Out-Null

if ($repoPythonOk) {
  Test-PythonImport "repo-web3" $RepoVenvPython "web3" | Out-Null
  Test-PythonImport "repo-rizemind" $RepoVenvPython "rizemind" | Out-Null
}

if ($py314Ok) {
  Test-PythonImport "py314-web3" $Python314Path "web3" | Out-Null
  Test-PythonImport "py314-rizemind" $Python314Path "rizemind" | Out-Null
}

Write-Host ""
Write-Host "Current repo reality"
Write-Host "--------------------"
Write-Host "- This repo already runs Flower + XGBoost locally."
Write-Host "- This repo does not currently include Web3, Anvil, Foundry contract, or Rizemind wiring."
Write-Host "- A local network deployment requires a separate Python 3.12+ environment plus Foundry/Anvil."

Write-Host ""
Write-Host "Recommended next commands"
Write-Host "-------------------------"
Write-Host "1. Install uv and Foundry/Anvil."
Write-Host "2. Create a dedicated Python 3.14 venv for Rizemind integration."
Write-Host "3. Install rizemind, web3, and this repo into that venv."
Write-Host "4. Start Anvil."
Write-Host "5. Port this Flower app into the Rizemind blueprint shape."
Write-Host ""
Write-Host "Guide: artifacts\\local_network_rizemind_guide.md"
