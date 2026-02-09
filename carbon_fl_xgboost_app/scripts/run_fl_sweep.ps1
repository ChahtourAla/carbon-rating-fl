$ErrorActionPreference = "Stop"

$root = "C:\Users\AV11150\Desktop\RESEARCH\DATA\carbon_fl_xgboost_app"
$py = Join-Path $root "pyproject.toml"
$flwr = Join-Path $root ".venv\Scripts\flwr.exe"
$venvScripts = Join-Path $root ".venv\Scripts"

if (-not (Test-Path $py)) {
  throw "pyproject.toml not found at $py"
}
if (-not (Test-Path $flwr)) {
  throw "flwr.exe not found at $flwr (activate the venv or install dependencies)"
}

$roundsList = @(10, 15, 20, 25, 30, 35, 40, 45, 50)
$epochsList = @(1, 2, 3, 4, 5)

$grid = @()
foreach ($r in $roundsList) {
  foreach ($e in $epochsList) {
    $grid += @{rounds=$r; epochs=$e}
  }
}

foreach ($g in $grid) {
  $content = (Get-Content -Raw $py) `
    -replace 'num-server-rounds = \d+', "num-server-rounds = $($g.rounds)" `
    -replace 'local-epochs = \d+', "local-epochs = $($g.epochs)"
  $utf8NoBom = New-Object System.Text.UTF8Encoding($false)
  [System.IO.File]::WriteAllText($py, $content, $utf8NoBom)

  Write-Host "Running FL with rounds=$($g.rounds), epochs=$($g.epochs)"
  Push-Location $root
  try {
    $oldPath = $env:PATH
    $env:PATH = "$venvScripts;$env:PATH"
    try {
      & $flwr run .
    } finally {
      $env:PATH = $oldPath
    }
  } finally {
    Pop-Location
  }

  $src = Join-Path $root "artifacts\metrics_history.csv"
  $dst = Join-Path $root ("artifacts\metrics_r{0}_e{1}.csv" -f $g.rounds, $g.epochs)
  Copy-Item $src $dst -Force
}

Write-Host "Sweep complete."
