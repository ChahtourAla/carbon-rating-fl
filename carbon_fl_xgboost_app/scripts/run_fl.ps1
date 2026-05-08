param(
  [ValidateSet("iid", "dirichlet", "agency")]
  [string]$PartitionType,
  [double]$PartitionAlpha,
  [int]$NumSupernodes,
  [string]$ActiveAgencies,
  [ValidateSet("selected", "all")]
  [string]$AgencyTestScope,
  [ValidateSet("default", "agency-specific-cadt-v1")]
  [string]$AgencyDataMode,
  [int]$AgencyNodesPerAgency,
  [int]$NumServerRounds,
  [int]$LocalEpochs,
  [switch]$DisableEarlyStop,
  [Parameter(ValueFromRemainingArguments = $true)]
  [string[]]$RunArgs
)

$ErrorActionPreference = "Stop"

$root = Resolve-Path (Join-Path $PSScriptRoot "..")
$venvPython = Join-Path $root ".venv\Scripts\python.exe"
$launcher = Join-Path $root "scripts\run_fl_cli.py"

if (-not (Test-Path $venvPython)) {
  throw "python.exe not found at $venvPython"
}

if (-not (Test-Path $launcher)) {
  throw "run_fl_cli.py not found at $launcher"
}

$pythonArgs = @($launcher)

if ($PSBoundParameters.ContainsKey("PartitionType")) {
  $pythonArgs += @("--partition-type", $PartitionType)
}
if ($PSBoundParameters.ContainsKey("PartitionAlpha")) {
  $pythonArgs += @("--partition-alpha", "$PartitionAlpha")
}
if ($PSBoundParameters.ContainsKey("NumSupernodes")) {
  $pythonArgs += @("--num-supernodes", "$NumSupernodes")
}
if ($PSBoundParameters.ContainsKey("ActiveAgencies")) {
  $pythonArgs += @("--active-agencies", $ActiveAgencies)
}
if ($PSBoundParameters.ContainsKey("AgencyTestScope")) {
  $pythonArgs += @("--agency-test-scope", $AgencyTestScope)
}
if ($PSBoundParameters.ContainsKey("AgencyDataMode")) {
  $pythonArgs += @("--agency-data-mode", $AgencyDataMode)
}
if ($PSBoundParameters.ContainsKey("AgencyNodesPerAgency")) {
  $pythonArgs += @("--agency-nodes-per-agency", "$AgencyNodesPerAgency")
}
if ($PSBoundParameters.ContainsKey("NumServerRounds")) {
  $pythonArgs += @("--num-server-rounds", "$NumServerRounds")
}
if ($PSBoundParameters.ContainsKey("LocalEpochs")) {
  $pythonArgs += @("--local-epochs", "$LocalEpochs")
}
if ($DisableEarlyStop.IsPresent) {
  $pythonArgs += "--disable-early-stop"
}
if ($RunArgs.Count -gt 0) {
  $pythonArgs += "--"
  $pythonArgs += $RunArgs
}

Push-Location $root
try {
  & $venvPython @pythonArgs
  if ($LASTEXITCODE -ne 0) {
    throw "run_fl_cli.py failed with exit code $LASTEXITCODE"
  }
} finally {
  Pop-Location
}
