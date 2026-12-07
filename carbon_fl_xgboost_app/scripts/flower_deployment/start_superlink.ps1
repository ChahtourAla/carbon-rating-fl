param(
    [Parameter(Mandatory = $true)][string]$LogDirectory,
    [string]$FleetBind = '127.0.0.1:9092',
    [string[]]$TlsArguments = @()
)
$ErrorActionPreference = 'Stop'
$AppRoot = (Resolve-Path (Join-Path $PSScriptRoot '..\..')).Path
$Executable = Join-Path $AppRoot '.venv\Scripts\flower-superlink.exe'
if (-not (Test-Path -LiteralPath $LogDirectory -PathType Container)) { throw 'LogDirectory must already exist.' }
$Stdout = Join-Path $LogDirectory 'superlink.stdout.log'
$Stderr = Join-Path $LogDirectory 'superlink.stderr.log'
if ((Test-Path -LiteralPath $Stdout) -or (Test-Path -LiteralPath $Stderr)) { throw 'Refusing to overwrite SuperLink logs.' }
$Arguments = @('--fleet-api-address', $FleetBind, '--serverappio-api-address', '127.0.0.1:9091',
    '--control-api-address', '127.0.0.1:9093')
if ($TlsArguments.Count) { $Arguments += $TlsArguments } else { $Arguments += '--insecure' }
Start-Process -FilePath $Executable -ArgumentList $Arguments -WorkingDirectory $AppRoot `
    -RedirectStandardOutput $Stdout -RedirectStandardError $Stderr -WindowStyle Hidden -PassThru
