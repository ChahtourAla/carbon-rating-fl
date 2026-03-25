param(
  [Parameter(ValueFromRemainingArguments = $true)]
  [string[]]$RunArgs
)

$ErrorActionPreference = "Stop"

$root = Resolve-Path (Join-Path $PSScriptRoot "..")
$venvPython = Join-Path $root ".venv\Scripts\python.exe"
$venvScripts = Join-Path $root ".venv\Scripts"
$pyproject = Join-Path $root "pyproject.toml"

if (-not (Test-Path $pyproject)) {
  throw "pyproject.toml not found at $pyproject"
}

if (-not (Test-Path $venvPython)) {
  throw "python.exe not found at $venvPython"
}

$oldPath = $env:PATH
$env:PATH = "$venvScripts;$env:PATH"

Push-Location $root
try {
  & $venvPython -m flwr.cli.app run . @RunArgs
} finally {
  Pop-Location
  $env:PATH = $oldPath
}
