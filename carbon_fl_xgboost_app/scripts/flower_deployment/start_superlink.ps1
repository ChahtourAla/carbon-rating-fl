param(
    [Parameter(Mandatory = $true)][string]$LogDirectory,
    [string[]]$TlsArguments = @()
)
$ErrorActionPreference = 'Stop'
$AppRoot = (Resolve-Path (Join-Path $PSScriptRoot '..\..')).Path
$Executable = Join-Path $AppRoot '.venv\Scripts\flower-superlink.exe'
if (-not (Test-Path -LiteralPath $LogDirectory -PathType Container)) { throw 'LogDirectory must already exist.' }
$Stdout = Join-Path $LogDirectory 'superlink.stdout.log'
$Stderr = Join-Path $LogDirectory 'superlink.stderr.log'
if ((Test-Path -LiteralPath $Stdout) -or (Test-Path -LiteralPath $Stderr)) { throw 'Refusing to overwrite SuperLink logs.' }
$Arguments = if ($TlsArguments.Count) { $TlsArguments } else { @('--insecure') }
Start-Process -FilePath $Executable -ArgumentList $Arguments -WorkingDirectory $AppRoot `
    -RedirectStandardOutput $Stdout -RedirectStandardError $Stderr -WindowStyle Hidden -PassThru
