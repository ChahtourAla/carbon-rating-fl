param(
    [Parameter(Mandatory = $true)][int]$Seed,
    [Parameter(Mandatory = $true)][ValidateSet('A', 'B')][string]$Scenario,
    [Parameter(Mandatory = $true)][string]$BundleRoot,
    [Parameter(Mandatory = $true)][string]$PolicyPath,
    [Parameter(Mandatory = $true)][string]$OutputRoot,
    [string]$DiagnosticFrozen = '',
    [int]$SmokeRounds = 0
)
$ErrorActionPreference = 'Stop'
$AppRoot = (Resolve-Path (Join-Path $PSScriptRoot '..\..')).Path
$RepoRoot = (Resolve-Path (Join-Path $AppRoot '..')).Path
$Python = Join-Path $AppRoot '.venv\Scripts\python.exe'
$Flwr = Join-Path $AppRoot '.venv\Scripts\flwr.exe'
$BundleRoot = (Resolve-Path -LiteralPath $BundleRoot).Path
$PolicyPath = (Resolve-Path -LiteralPath $PolicyPath).Path
$Target = [IO.Path]::GetFullPath($OutputRoot)
$ArtifactRoot = [IO.Path]::GetFullPath((Join-Path $AppRoot 'artifacts'))
if ($Target.StartsWith($ArtifactRoot + [IO.Path]::DirectorySeparatorChar, [StringComparison]::OrdinalIgnoreCase) -or $Target -eq $ArtifactRoot) {
    throw 'OutputRoot must not be inside the existing artifacts tree.'
}
if (Test-Path -LiteralPath $Target) { throw "Refusing to reuse $Target" }
New-Item -ItemType Directory -Path $Target | Out-Null
$Procs = @()
$OldRun = $env:CARBON_FL_RUN_DIR
$OldEmbedded = $env:CARBON_FL_EMBEDDED_CONFIG
$OldUtf8 = $env:PYTHONUTF8
$OldEncoding = $env:PYTHONIOENCODING
$OldPath = $env:PATH
$OldFlwrHome = $env:FLWR_HOME
try {
    $env:CARBON_FL_EMBEDDED_CONFIG = '1'
    $env:PYTHONUTF8 = '1'
    $env:PYTHONIOENCODING = 'utf-8'
    $env:PATH = (Join-Path $AppRoot '.venv\Scripts') + [IO.Path]::PathSeparator + $OldPath
    $env:FLWR_HOME = Join-Path $Target 'flower_runtime'
    $Training = Join-Path $Target 'training'
    Push-Location $AppRoot
    try {
        & $Python (Join-Path $PSScriptRoot 'reserve_output.py') $Training
        if ($LASTEXITCODE -ne 0) { throw 'Could not reserve the training output.' }
        $env:CARBON_FL_RUN_DIR = $Training
        $ClientBundles = Join-Path $Target 'client_bundles'
        & $Python (Join-Path $PSScriptRoot 'split_bundle_per_agency.py') --source $BundleRoot --output $ClientBundles --scenario $Scenario
        if ($LASTEXITCODE -ne 0) { throw 'Could not prepare isolated client bundles.' }
        $RunConfig = Join-Path $Target 'run_config.toml'
        $ArgsList = @((Join-Path $PSScriptRoot 'prepare_run_config.py'), '--seed', $Seed, '--scenario', $Scenario,
            '--bundle', $BundleRoot, '--policy', $PolicyPath, '--execution', (Join-Path $RepoRoot 'configs\experiment_execution_v7.json'), '--output', $RunConfig)
        if ($DiagnosticFrozen) { $ArgsList += @('--diagnostic-frozen', (Resolve-Path -LiteralPath $DiagnosticFrozen).Path) }
        if ($SmokeRounds -gt 0) { $ArgsList += @('--smoke-rounds', $SmokeRounds) }
        & $Python @ArgsList
        if ($LASTEXITCODE -ne 0) { throw 'Could not resolve parity settings.' }
        # Build from a small isolated app directory: Flower's disk builder otherwise
        # recursively walks local environments and the separate blockchain project.
        $Fab = Join-Path $Target 'flower_app'
        New-Item -ItemType Directory -Path $Fab | Out-Null
        Copy-Item -LiteralPath (Join-Path $AppRoot 'pyproject.toml') -Destination $Fab
        Copy-Item -LiteralPath (Join-Path $AppRoot '.gitignore') -Destination $Fab
        Copy-Item -LiteralPath (Join-Path $AppRoot 'carbon_fl_xgboost') -Destination $Fab -Recurse
        $Procs += & (Join-Path $PSScriptRoot 'start_superlink.ps1') -LogDirectory $Target
        $Ready = $false
        for ($i = 0; $i -lt 120; $i++) {
            if ($Procs[0].HasExited) { throw 'SuperLink exited during startup.' }
            $Socket = [Net.Sockets.TcpClient]::new()
            try { $Socket.Connect('127.0.0.1', 9092); $Ready = $true; break } catch { Start-Sleep -Milliseconds 500 } finally { $Socket.Dispose() }
        }
        if (-not $Ready) { throw 'SuperLink did not open its Fleet API.' }
        $Agencies = @('calyx', 'bezero', 'sylvera')
        foreach ($Partition in 0..2) {
            $LocalBundle = Join-Path $ClientBundles ("{0}_{1}" -f $Partition, $Agencies[$Partition])
            $Procs += & (Join-Path $PSScriptRoot 'start_supernode.ps1') -PartitionId $Partition -SuperLink '127.0.0.1:9092' `
                -ClientAppIoPort (9094 + $Partition) -LogDirectory $Target -LocalBundle $LocalBundle
        }
        $Procs | Select-Object Id, ProcessName | ConvertTo-Json | Set-Content -LiteralPath (Join-Path $Target 'service_processes.json') -Encoding utf8
        # Flower's strategy waits for all three available nodes before training.
        $FlowerArgs = @('run', ('"' + $Fab + '"'), 'local-deployment', '--stream', '--run-config', ('"' + $RunConfig + '"'))
        $RunTimer = [Diagnostics.Stopwatch]::StartNew()
        $FlowerProc = Start-Process -FilePath $Flwr -ArgumentList $FlowerArgs -WorkingDirectory $AppRoot -WindowStyle Hidden -PassThru `
            -RedirectStandardOutput (Join-Path $Target 'flower_run.stdout.log') -RedirectStandardError (Join-Path $Target 'flower_run.stderr.log')
        $Procs += $FlowerProc
        $null = $FlowerProc.Handle
        if (-not $FlowerProc.WaitForExit(3600000)) { throw 'Flower run exceeded its one-hour timeout.' }
        if ($FlowerProc.ExitCode -ne 0) { throw "Flower CLI failed with exit code $($FlowerProc.ExitCode)." }
        $RunTimer.Stop()
        if (-not (Test-Path -LiteralPath (Join-Path $Training 'frozen\frozen_configuration.json'))) { throw 'Deployment did not produce a frozen model.' }
        if (-not (Test-Path -LiteralPath (Join-Path $Training 'round_telemetry.json'))) { throw 'Deployment did not produce round telemetry.' }
        @{ flower_cli_wall_seconds = $RunTimer.Elapsed.TotalSeconds } | ConvertTo-Json | Set-Content -LiteralPath (Join-Path $Target 'run_timing.json') -Encoding utf8
    } finally { Pop-Location }
} finally {
    # Python console entry points spawn child processes on Windows. Terminate the
    # whole tree while the recorded parent still exists; killing only its
    # launcher leaves Flower SuperExec children behind.
    $PreviousErrorAction = $ErrorActionPreference
    $ErrorActionPreference = 'Continue'
    foreach ($Proc in $Procs) {
        if ($Proc -and -not $Proc.HasExited) { & taskkill.exe /PID $Proc.Id /T /F 2>$null | Out-Null }
    }
    $ErrorActionPreference = $PreviousErrorAction
    $env:CARBON_FL_RUN_DIR = $OldRun
    $env:CARBON_FL_EMBEDDED_CONFIG = $OldEmbedded
    $env:PYTHONUTF8 = $OldUtf8
    $env:PYTHONIOENCODING = $OldEncoding
    $env:PATH = $OldPath
    $env:FLWR_HOME = $OldFlwrHome
}
