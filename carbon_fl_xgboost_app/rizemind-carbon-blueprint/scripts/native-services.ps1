param([ValidateSet('start', 'stop', 'status')][string]$Action = 'status')
$ErrorActionPreference = 'Stop'
$Project = (Resolve-Path (Join-Path $PSScriptRoot '..')).Path
$State = Join-Path $Project 'artifacts/native-services'
$Registry = Join-Path $State 'processes.json'
$PythonBin = Join-Path $Project '.venv/Scripts'

function Get-OwnedProcess($Entry) {
    $Process = Get-Process -Id $Entry.pid -ErrorAction SilentlyContinue
    if ($Process -and $Process.Path -eq $Entry.executable -and
        $Process.StartTime.ToUniversalTime().Ticks.ToString() -eq $Entry.started_ticks) {
        return $Process
    }
    return $null
}

$Entries = @()
if (Test-Path $Registry) {
    foreach ($Entry in (Get-Content $Registry -Raw | ConvertFrom-Json)) {
        $Entries += $Entry
    }
}
if ($Action -eq 'status') {
    $Entries | ForEach-Object {
        [pscustomobject]@{ service = $_.service; pid = $_.pid; running = [bool](Get-OwnedProcess $_) }
    }
    return
}
if ($Action -eq 'stop') {
    [array]::Reverse($Entries)
    foreach ($Entry in $Entries) {
        if (Get-OwnedProcess $Entry) {
            # PID, executable and start time are checked before stopping its tree.
            & taskkill.exe /PID $Entry.pid /T /F | Out-Null
        }
    }
    return
}
if (@($Entries | Where-Object { Get-OwnedProcess $_ }).Count -gt 0) {
    throw 'Native services already running. Use status or stop first.'
}
foreach ($Port in @(9091, 9092, 9093, 19094, 19095, 19096)) {
    $Socket = New-Object System.Net.Sockets.TcpClient
    try {
        if ($Socket.ConnectAsync('127.0.0.1', $Port).Wait(300) -and $Socket.Connected) {
            throw "Port $Port is occupied. Stop the Docker/old Flower services first."
        }
    } catch [System.AggregateException] {
        # Connection refused means this loopback port is available.
    } finally { $Socket.Dispose() }
}
$null = New-Item -ItemType Directory -Force -Path $State
$env:V7_RESOURCE_ROOT = $Project
$env:PYTHONUNBUFFERED = '1'
$env:PYTHONUTF8 = '1'
$env:PYTHONIOENCODING = 'utf-8'
# Give each agency its own FAB store; Flower 1.25 DiskFfs.put truncates in place.
# Paired node/client services share only that agency's home. Preserve old caches.
$env:Path = "$PythonBin;$env:Path"
$Definitions = @(
    @{ name = 'superlink'; exe = 'python.exe'; arguments = '-m src.flower_superlink --insecure --isolation process --serverappio-api-address 127.0.0.1:9091 --fleet-api-address 127.0.0.1:9092 --control-api-address 127.0.0.1:9093' },
    @{ name = 'serverapp'; exe = 'flower-superexec.exe'; arguments = '--insecure --plugin-type serverapp --appio-api-address 127.0.0.1:9091' }
)
foreach ($Index in 0..2) {
    $Port = 19094 + $Index
    $Definitions += @{ name = "node$Index"; exe = 'flower-supernode.exe'; arguments = "--insecure --superlink 127.0.0.1:9092 --node-config `"partition-id=$Index num-partitions=3`" --clientappio-api-address 127.0.0.1:$Port --isolation process" }
    $Definitions += @{ name = "client$Index"; exe = 'flower-superexec.exe'; arguments = "--insecure --plugin-type clientapp --appio-api-address 127.0.0.1:$Port" }
}
$Entries = @()
try {
    foreach ($Definition in $Definitions) {
        $CacheOwner = 's'
        if ($Definition.name -match '^(node|client)([0-2])$') {
            $CacheOwner = "a$($Matches[2])"
        }
        $env:FLWR_HOME = Join-Path $Project ".f/$CacheOwner"
        $Executable = (Resolve-Path (Join-Path $PythonBin $Definition.exe)).Path
        $LogStamp = Get-Date -Format yyyyMMdd_HHmmss_fff
        $LogBase = Join-Path $State "$($Definition.name)_$LogStamp"
        $Process = Start-Process -FilePath $Executable -ArgumentList $Definition.arguments -WorkingDirectory $Project -WindowStyle Hidden -PassThru -RedirectStandardOutput "$LogBase.out.log" -RedirectStandardError "$LogBase.err.log"
        $Entries += [pscustomobject]@{ service = $Definition.name; pid = $Process.Id; executable = $Executable; started_ticks = $Process.StartTime.ToUniversalTime().Ticks.ToString(); flwr_home = $env:FLWR_HOME; transport_revision = 'isolated-short-cache-v2' }
        $Entries | ConvertTo-Json | Set-Content -Encoding UTF8 $Registry
    }
    Start-Sleep -Seconds 3
    foreach ($Entry in $Entries) {
        if (-not (Get-OwnedProcess $Entry)) { throw "Service $($Entry.service) exited. Inspect $State logs." }
    }
    Write-Output "Started eight native Flower services. Logs: $State"
} catch {
    Write-Warning 'Startup incomplete. Use native-services.ps1 stop, then inspect logs.'
    throw
}
