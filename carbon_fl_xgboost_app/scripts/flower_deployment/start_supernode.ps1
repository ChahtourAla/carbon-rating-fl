param(
    [Parameter(Mandatory = $true)][ValidateSet(0, 1, 2)][int]$PartitionId,
    [Parameter(Mandatory = $true)][string]$SuperLink,
    [Parameter(Mandatory = $true)][ValidateRange(1024, 65535)][int]$ClientAppIoPort,
    [Parameter(Mandatory = $true)][string]$LogDirectory,
    [Parameter(Mandatory = $true)][string]$LocalBundle,
    [string[]]$TlsArguments = @()
)
$ErrorActionPreference = 'Stop'
$AppRoot = (Resolve-Path (Join-Path $PSScriptRoot '..\..')).Path
$Executable = Join-Path $AppRoot '.venv\Scripts\flower-supernode.exe'
$Bundle = (Resolve-Path -LiteralPath $LocalBundle).Path
if (-not (Test-Path -LiteralPath $LogDirectory -PathType Container)) { throw 'LogDirectory must already exist.' }
$Stdout = Join-Path $LogDirectory "supernode_$PartitionId.stdout.log"
$Stderr = Join-Path $LogDirectory "supernode_$PartitionId.stderr.log"
if ((Test-Path -LiteralPath $Stdout) -or (Test-Path -LiteralPath $Stderr)) { throw 'Refusing to overwrite SuperNode logs.' }
# TOML single-quoted paths preserve Windows backslashes inside Flower node config.
if ($Bundle.Contains("'")) { throw 'Bundle paths containing apostrophes are not supported.' }
$NodeConfig = "partition-id=$PartitionId num-partitions=3 isolated-bundle=true local-bundle-root='$Bundle' local-preprocessor-path='$Bundle\preprocessor.joblib'"
$Arguments = @('--superlink', $SuperLink, '--clientappio-api-address', "127.0.0.1:$ClientAppIoPort",
    '--node-config', ('"' + $NodeConfig + '"'))
if ($TlsArguments.Count) { $Arguments += $TlsArguments } else { $Arguments += '--insecure' }
Start-Process -FilePath $Executable -ArgumentList $Arguments -WorkingDirectory $AppRoot `
    -RedirectStandardOutput $Stdout -RedirectStandardError $Stderr -WindowStyle Hidden -PassThru
