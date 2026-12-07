# PowerShell execution guide

Current selected main study: [MAIN_CAMPAIGN_RUNBOOK.md](MAIN_CAMPAIGN_RUNBOOK.md)
(12 endpoints, five seeds, ten repetitions; 600 scheduled attempts).

For all 17 public RPC candidates, follow [PUBLIC_RPC_RUNBOOK.md](PUBLIC_RPC_RUNBOOK.md).

For the repeated-run and multi-RPC study, use [CAMPAIGN_RUNBOOK.md](CAMPAIGN_RUNBOOK.md)
and [RPC_CREDENTIALS.md](RPC_CREDENTIALS.md). The commands below retain the original workflow.

The active comparison is **Base Sepolia, Arc Testnet and Hedera Testnet**.
RizeNet is archived as an optional legacy profile; existing results/deployments
are preserved. New source/network settings require a fresh batch directory.

Prerequisites: Python 3.12, `uv`, Docker Desktop running Linux containers, and
native Windows Foundry (`forge`, `anvil`) on PATH. Install Foundry using its
[official guide](https://getfoundry.sh/introduction/installation). Keep the original
V7 artifacts and sibling `configs`, `metadata`, `derived_data` directories available.

## 1. Dependencies and credentials

```powershell
Set-Location C:\Users\AV11150\Desktop\RESEARCH\DATA\carbon_fl_xgboost_app\rizemind-carbon-blueprint
$ErrorActionPreference = "Stop"
uv --cache-dir .uv-cache sync --locked
$Python = (Resolve-Path .venv\Scripts\python.exe).Path
& $Python -m src.comparison --help
if (-not (Test-Path .env)) { Copy-Item .env.example .env }
notepad .env
```

Preserve existing credentials. Set `RIZENET_MNEMONIC` to a dedicated experiment
wallet. Optional RPC overrides are listed in `.env.example`. Account 0 is the
aggregator; accounts 1–3 are trainers. Deployment derives account 0's key internally
and passes it only in the Foundry child environment. An optional `PRIVATE_KEY`
must match that account. Never put keys in CLI arguments or commit `.env`.

## 2. Prepare and check V7 inputs

```powershell
if (-not (Test-Path artifacts\v7_inputs)) {
    & $Python -m src.comparison prepare --output artifacts/v7_inputs
}
$Stamp = Get-Date -Format yyyyMMdd_HHmmss
& $Python -m unittest discover -s tests -q
& $Python -m src.comparison equivalence --inputs artifacts/v7_inputs --output "artifacts/v7_equivalence_$Stamp"
```

Preparation refuses overwrites. Equivalence uses all five seeds, actual Flower
clients and Rizemind coalition aggregation against the maintained runner and saved
V7 models. It reads no final-test features. Inspect its `equivalence.json`.
Existing frozen model/preprocessor hashes are checked; other exported inputs are
pinned at preparation, not asserted to have historical signed hashes.

## 3. Funds, permissions and contracts

```powershell
& $Python -m src.comparison addresses
forge --version
anvil --version
docker info --format '{{.ServerVersion}}'
Push-Location forge
forge soldeer install
forge build
forge test
Pop-Location
```

If dependencies are already populated, `forge build` can use them directly.
Fund all four printed addresses through the faucet links in `networks.json`.
Fund the same four EVM addresses with test HBAR using the Hedera faucet.
No RizeNet allowlist applies to Hedera. Nonzero balances
are checked; they do not guarantee enough funds for an entire experiment.

Deploy once on each public network, with new output paths:

```powershell
$Stamp = Get-Date -Format yyyyMMdd_HHmmss
& $Python -m src.comparison deploy --network base-sepolia --output "artifacts/comparison/deploy_base_$Stamp"
& $Python -m src.comparison deploy --network arc-testnet --output "artifacts/comparison/deploy_arc_$Stamp"
& $Python -m src.comparison deploy --network hedera-testnet --output "artifacts/comparison/deploy_hedera_$Stamp"
```

The gateway records Foundry transactions too. Prior broadcasts are copied to the
new deployment directory before Foundry refreshes `run-latest.json` pointers.
Alternatively, validate existing deployments:

```powershell
& $Python -m src.comparison preflight --network base-sepolia
& $Python -m src.comparison preflight --network arc-testnet
& $Python -m src.comparison preflight --network hedera-testnet
```

Factory discovery uses `forge/broadcast/SwarmV1Factory.s.sol/<chain-id>/run-latest.json`.
Historical deployment fees remain unavailable without collected receipts.

## 4. Start the three-client Flower deployment

The frozen V7 run used native Windows XGBoost. Its random sampling differs from
the Linux build even with identical version, seed and transformed matrices.
Use native Windows Flower services to preserve the frozen experiment. Windows
`run` defaults to `--execution native`; keep it explicit in study commands.
Run one comparison process at a time. Stop Docker Flower before native startup.

```powershell
docker compose -f docker/v7.docker-compose.yaml down
powershell.exe -NoProfile -ExecutionPolicy Bypass -File scripts/native-services.ps1 start
powershell.exe -NoProfile -ExecutionPolicy Bypass -File scripts/native-services.ps1 status
```

The process-only script policy override does not change Windows policy. The
script starts eight hidden processes, records their identities and writes logs
under `artifacts/native-services`. It checks executable/PID/start time before
stopping a process tree. Client ports are 19094-19096; control API is 9093.
Native workers use absolute host paths for inputs, results and deployment records.
The comparison gateway routes server AND client RPC hooks through loopback.
Do not launch Flower directly against a public endpoint.

Docker remains available for infrastructure diagnostics using `--execution docker`
and the existing compose file, but its Linux training does not reproduce these
Windows V7 models. The final reproduction gate remains mandatory. Do not bypass
it or change sampling settings to make a Linux run pass. See
`validation/platform_sampling_20261019.md` for evidence.

## 5. Local-chain smoke

Start Anvil in a separate Git Bash terminal:

```bash
anvil --host 0.0.0.0 --chain-id 31337 --silent
```

In the main window, temporarily select Anvil's public default mnemonic. These are
public local-development keys, never suitable for real assets. The environment
override is inherited by native services at startup.

```powershell
$env:RIZENET_MNEMONIC = "test test test test test test test test test test test junk"
powershell.exe -NoProfile -ExecutionPolicy Bypass -File scripts/native-services.ps1 stop
powershell.exe -NoProfile -ExecutionPolicy Bypass -File scripts/native-services.ps1 start
$Stamp = Get-Date -Format yyyyMMdd_HHmmss
& $Python -m src.comparison addresses
& $Python -m src.comparison deploy --network localnet --output "artifacts/comparison/deploy_local_$Stamp"
& $Python -m src.comparison run --execution native --inputs artifacts/v7_inputs --output "artifacts/comparison/smoke_local_$Stamp" --networks localnet --seeds 42 --smoke-rounds 2
Remove-Item Env:RIZENET_MNEMONIC
powershell.exe -NoProfile -ExecutionPolicy Bypass -File scripts/native-services.ps1 stop
powershell.exe -NoProfile -ExecutionPolicy Bypass -File scripts/native-services.ps1 start
& $Python -m src.comparison addresses
```

Confirm that the final addresses match the intended funded public-testnet wallet.
If `.env` itself uses Anvil's mnemonic, removing the override restores that value.

## 6. Public smoke, then the full selected experiment

Hedera setup (once, before its smoke run):

1. Open <https://portal.hedera.com/faucet> and fund each of the four addresses
   printed by `src.comparison addresses` with test HBAR. Use the existing ECDSA
   EVM addresses; do not replace them with an unrelated portal account/key.
   The faucet can auto-create Hedera accounts for those addresses. There is no
   RizeNet deployer allowlist step. Account creation/signing and deployment must
   pass a live smoke test. Deployment and the two-round seed-42 Hedera smoke
   subsequently passed; see validation/hedera_integration_20261019.md.
2. Optional `.env` endpoints: `HEDERA_TESTNET_RPC_URL=https://testnet.hashio.io/api`
   and `HEDERA_TESTNET_MIRROR_URL=https://testnet.mirrornode.hedera.com/api/v1`.
   The existing `RIZENET_MNEMONIC` variable is retained as a credential name for
   all networks; its name does not select RizeNet. Keep the same wallet.
3. Restore the public wallet, restart native workers to inherit it, and check
   funding before deploying:

```powershell
Remove-Item Env:RIZENET_MNEMONIC -ErrorAction SilentlyContinue
& $Python -m src.comparison addresses
powershell.exe -NoProfile -ExecutionPolicy Bypass -File scripts/native-services.ps1 stop
powershell.exe -NoProfile -ExecutionPolicy Bypass -File scripts/native-services.ps1 start
& $Python -m src.comparison preflight --network hedera-testnet --no-deployment
$HederaStamp = Get-Date -Format yyyyMMdd_HHmmss
& $Python -m src.comparison deploy --network hedera-testnet --output "artifacts/comparison/deploy_hedera_$HederaStamp"
& $Python -m src.comparison preflight --network hedera-testnet
& $Python -m src.comparison run --execution native --inputs artifacts/v7_inputs --output "artifacts/comparison/smoke_hedera_$HederaStamp" --networks hedera-testnet --seeds 42 --smoke-rounds 2
```

Do not continue after a failed command. Check `$LASTEXITCODE` in PowerShell.
Public contract deployment and the seed-42 two-round Hedera smoke passed on
2026-10-19. Full five-seed public training remains unverified. On a fresh network
or changed contract deployment, repeat readiness and smoke validation before
starting a full study. Keep Forge and Anvil interactive commands in Git Bash;
the Python deployment command invokes native Forge internally and captures all
deployment transactions through the audited gateway. Ensure its bin directory
is on the PowerShell PATH as established during setup.

Hedera uses 18-decimal RPC weibars but 8-decimal Mirror Node tinybars. Its adapter
preserves receipt gas measurements, then obtains total consensus transaction
charges and finality evidence from matched Mirror Node records. Missing mirror
data remains unavailable. See [NETWORKS.md](NETWORKS.md) for fee scope and limits.

```powershell
$Stamp = Get-Date -Format yyyyMMdd_HHmmss
& $Python -m src.comparison run --execution native --inputs artifacts/v7_inputs --output "artifacts/comparison/smoke_public_$Stamp" --networks base-sepolia arc-testnet hedera-testnet --seeds 42 --smoke-rounds 2
```

Inspect `flower.log`, `model/blockchain_audit.json`, `model/contributions.json`,
and `transactions/*.json` in each run. Smoke runs cannot access final-test records
and are excluded from full-run performance averages.

Two repeats of each of five seeds across three networks produce 30 independent
runs of the ONE selected V7 experiment:

```powershell
$Stamp = Get-Date -Format yyyyMMdd_HHmmss
$Batch = "artifacts/comparison/full_$Stamp"
& $Python -m src.comparison run --execution native --inputs artifacts/v7_inputs --output $Batch --networks base-sepolia arc-testnet hedera-testnet --seeds 42 123 2026 777 1001 --repeats 2
```

Each run creates a fresh swarm. Network order rotates by seed/repeat. Full models
must reproduce saved V7 validation predictions and selected rounds before completion
is recorded. `plan.json` freezes order and input/network hashes. Any mismatch or
failure preserves its output and stops the batch. No public runs were launched
automatically by the implementation session.

## 7. Safe resume

### Continue after a transport/source fix

Use `--continue-from` when the old batch's frozen source hash no longer matches
the corrected application. It creates a fresh plan, inheriting the old job order
and repeat IDs, skips only verified completed jobs, and retries interrupted jobs
with fresh swarms. It does not resume an interrupted training round or overwrite
old evidence. Inputs, network policy, execution platform and dependency lock must
match. Old partial jobs must be stopped and reconciled first. The new plan records
its parent path/hash and completed parent jobs; report both batch directories.
Source hashes may differ and remain recorded separately for review.

For `full_three_networks_20261019_205003`, three seed-42 jobs completed. Arc seed
123 stalled during round 34 because Flower 1.25 rejected a zero-byte traffic
update when returning an unavailable object. The native SuperLink now uses the
version-scoped `src.flower_superlink` launcher; installed packages are untouched.
It handles zero-byte updates as no-ops for valid runs and preserves nonzero
counters and message payloads. Restart services to load it. Client message waits
now default to 300 seconds per fit/evaluate message (`--round-timeout`); this is
an operational failure bound, not a change to V7 convergence/early stopping.

Run each command successfully before moving to the next:

```powershell
$OldBatch = "artifacts/comparison/full_three_networks_20261019_205003"
powershell.exe -NoProfile -ExecutionPolicy Bypass -File scripts/native-services.ps1 stop
& $Python -m src.comparison reconcile --network arc-testnet --output "$OldBatch/r000_seed123_arc-testnet"
if ($LASTEXITCODE -ne 0) { throw "Reconciliation failed; do not continue." }
powershell.exe -NoProfile -ExecutionPolicy Bypass -File scripts/native-services.ps1 start
if ($LASTEXITCODE -ne 0) { throw "Service startup failed; inspect native logs." }
$Stamp = Get-Date -Format yyyyMMdd_HHmmss
$Batch = "artifacts/comparison/full_recovery_$Stamp"
& $Python -m src.comparison run --execution native --inputs artifacts/v7_inputs --output $Batch --continue-from $OldBatch --round-timeout 300
```

This inherits the original 30-job schedule and, after reconciliation, schedules
27 remaining jobs. It does not rerun the three completed seed-42 jobs. Keep the
old batch path with the new one for the final study report. Do not use the old
batch's `--resume` after source changes. No new public experiment is started by
the diagnostic/repair session itself.

### Resume unchanged code

After the Hedera seed-2026 round-51 authentication failure in
`full_recovery2_20261020_025741`, use that batch as the next continuation parent.
Stop services, reconcile `r000_seed2026_hedera-testnet` with `--network hedera-testnet`,
restart services, and pass `--continue-from artifacts/comparison/full_recovery2_20261020_025741`
with a new output directory. This schedules 24 jobs; six completed results remain
in the linked earlier batches. Authentication observations now appear under each
run's `model/authentication/round_NNN_fit.json` and `round_NNN_evaluate.json`.
If authentication fails again, retain those files and `transactions/rpc_error_*.json`
for diagnosis rather than repeatedly restarting the same batch.

If continuing the later batch `full_recovery_20261020_003508` after the Base HTTP
failure, use it as the parent, not the original batch. Its Arc and Hedera seed-123
jobs are completed and will also be skipped. Stop services, reconcile
`r000_seed123_base-sepolia` on `base-sepolia`, start services, then run a fresh
output with `--continue-from artifacts/comparison/full_recovery_20261020_003508`.
That schedules 25 jobs. Preserve all linked batch directories for the final
report: the original contains three completed jobs and the first recovery two.
The RPC hardening source change requires a new batch rather than --resume.

An interruption between jobs can resume with the exact existing `$Batch` path:

```powershell
& $Python -m src.comparison run --execution native --inputs artifacts/v7_inputs --output $Batch --resume
```

Completed jobs are skipped. Partially submitted jobs are never replayed. Stop the
old Flower task before reconciling, so it cannot continue submitting in the background.
The example below assumes the interrupted directory is `r000_seed42_base-sepolia`;
replace it with the actual directory and network.

```powershell
powershell.exe -NoProfile -ExecutionPolicy Bypass -File scripts/native-services.ps1 stop
$InterruptedRun = Join-Path $Batch "r000_seed42_base-sepolia"
& $Python -m src.comparison reconcile --network base-sepolia --output $InterruptedRun
powershell.exe -NoProfile -ExecutionPolicy Bypass -File scripts/native-services.ps1 start
& $Python -m src.comparison run --execution native --inputs artifacts/v7_inputs --output $Batch --resume --skip-incomplete
```

Reconciliation only reads receipts/finality. Pending or uncertain submissions block
reconciliation; inspect their hashes on the explorer. The partial run stays incomplete
and remains in reports. Round-level continuation is intentionally unsupported,
because replaying a stateful chain round can duplicate operations. After reconciling,
retry that seed/network in a NEW directory with a fresh swarm:

```powershell
$RetryStamp = Get-Date -Format yyyyMMdd_HHmmss
& $Python -m src.comparison run --execution native --inputs artifacts/v7_inputs --output "artifacts/comparison/retry_$RetryStamp" --networks base-sepolia --seeds 42
```

## Diagnosing apparently frozen rounds

The launcher now streams Flower output to the terminal and flushes `flower.log`
as lines arrive. Native executors use `PYTHONUNBUFFERED=1`. Restart native services after
changing their environment; application Python is uploaded per run. A round includes signed client authentication, three
training updates, and eight Shapley coalition evaluations distributed across the
three agencies. Flower starts isolated ClientApp processes for these messages,
so wall time can exceed model compute time substantially.

Authentication counts and sampling reuse a decision only for the same proxy in
one fit/evaluation phase. Checks run concurrently across agencies. New phases,
rounds, and replacement connections require new signed challenges. Terminal/log
lines report authentication start and elapsed seconds.

In a second PowerShell terminal, inspect the actual current run without restarting:

```powershell
$RunDirectory = Join-Path $LocalRun "r000_seed42_localnet"
Get-Content (Join-Path $RunDirectory "flower.log") -Tail 40 -Wait
# Ctrl+C exits this log viewer only.
```

If progress stops, preserve logs before removing containers:

```powershell
powershell.exe -NoProfile -ExecutionPolicy Bypass -File scripts/native-services.ps1 status
Get-ChildItem artifacts/native-services -Filter *.err.log | ForEach-Object { Get-Content $_.FullName -Tail 25 }
```

Ctrl+C in the launcher does not cancel the remote Flower task. Follow section 7
to stop services and reconcile before retrying in a fresh directory. Do not resume
an old batch after changing source code: its frozen source hashes intentionally
prevent that. See `validation/round_delay_20261019.md` for the investigated delay.

## 8. Explicit final-test gate

To finish Hedera after Base/Arc are complete, follow
[the audited nonce recovery and eight-run continuation](validation/hedera_nonce_recovery_20261021.md).
The recovery command previews by default; `--submit` explicitly spends test HBAR
on one self-transfer at the stuck nonce. It records proof before allowing normal
reconciliation. Do not launch Hedera training before those steps succeed.

Update for `hedera_remaining_20261021_120131`: two more jobs completed before a
round-17 gas-price rejection on seed 1001. Use [the fee correction and six-run
recovery steps](validation/hedera_gas_price_20261021.md), which continue from that
newer batch and preserve those results.

### Continue Base and Arc while Hedera is deferred

If `base_arc_remaining_20261020_171738` stopped with `PermissionError` at Base
round 45, use [the October 21 recovery steps](validation/base_journal_permission_20261021.md).
Fourteen jobs completed; the Base transaction was confirmed successful by a
read-only RPC check. Reconcile it, then continue from that newer batch to run
only the two remaining jobs. The commands below describe the earlier split.

The `--continue-networks` option filters an existing remaining schedule before
inspecting its run directories. It preserves seed order, repeat numbers, and
completed-run checks for selected networks. Deferred jobs are recorded in the new
plan; they are not reconciled, submitted, or marked complete. Selected interrupted
jobs still require reconciliation. The network configuration file stays unchanged.

For `full_recovery3_20261020_092035`, a read-only schedule preview verified **16
remaining jobs: eight Base and eight Arc**. Eight Hedera jobs remain deferred.
Earlier completed jobs were already excluded through the recovery lineage.

Run manually in PowerShell:

```powershell
Set-Location "C:\Users\AV11150\Desktop\RESEARCH\DATA\carbon_fl_xgboost_app\rizemind-carbon-blueprint"
$Python = (Resolve-Path .venv\Scripts\python.exe).Path
$env:Path = "$env:USERPROFILE\.foundry\bin;$env:Path"

& $Python -m src.comparison preflight --network base-sepolia
if ($LASTEXITCODE -ne 0) { throw "Base preflight failed" }
& $Python -m src.comparison preflight --network arc-testnet
if ($LASTEXITCODE -ne 0) { throw "Arc preflight failed" }

powershell.exe -NoProfile -ExecutionPolicy Bypass -File .\scripts\native-services.ps1 start
if ($LASTEXITCODE -ne 0) { throw "Native services failed to start" }
powershell.exe -NoProfile -ExecutionPolicy Bypass -File .\scripts\native-services.ps1 status

$OldBatch = "artifacts/comparison/full_recovery3_20261020_092035"
$Stamp = Get-Date -Format yyyyMMdd_HHmmss
$Batch = "artifacts/comparison/base_arc_remaining_$Stamp"
& $Python -m src.comparison run `
    --execution native `
    --inputs artifacts/v7_inputs `
    --output $Batch `
    --continue-from $OldBatch `
    --continue-networks base-sepolia arc-testnet `
    --round-timeout 300
```

Expected output: `$Batch/plan.json` records the selected schedule and
`deferred_parent_jobs`; each selected job gets its own directory. The first job
is `r000_seed2026_base-sepolia`. No full experiment was launched to validate this
command; the schedule preview and 88 unit tests passed.

For later Base/Arc continuation, use this **new** batch as the parent so its
completed jobs are not repeated. Hedera recovery must instead branch from the
original `$OldBatch` using `--continue-networks hedera-testnet`, after its uncertain
submission is resolved. The filtered batch does not automatically schedule its
deferred jobs later. Do not start concurrent batches using the same services.

For the Hedera HTTP 400 failure in `full_recovery3_20261020_092035`, follow
[the investigation and guarded recovery steps](validation/hedera_http400_failure_20261020.md).
That run has an uncertain `nextRound` submission. A missing receipt is not proof of
rejection; do not bypass reconciliation to start a replacement batch. The gateway
now preserves safe JSON-RPC diagnostics inside HTTP errors and checks the exact
transaction hash after a failed acknowledgement without broadcasting again.

After the protocol and configurations are frozen, evaluate completed full runs.
This deliberately accesses the held-out test set through the maintained V7 gate:

```powershell
Get-ChildItem $Batch -Directory | ForEach-Object {
    if (Test-Path (Join-Path $_.FullName "completed.json")) {
        & $Python -m src.comparison evaluate --inputs artifacts/v7_inputs --run $_.FullName --authorization I_AUTHORIZE_ONE_TIME_FINAL_TEST_EVALUATION
        if ($LASTEXITCODE -ne 0) { throw "Evaluation failed; inspect the run before retrying." }
    }
}
```

It verifies frozen model/input/preprocessor/split identities, refuses smoke runs
and existing authorizations, and writes separate access logs. Do not change settings
using these final-test results.

## 9. Generate reports and stop services

```powershell
$ReportStamp = Get-Date -Format yyyyMMdd_HHmmss
& $Python -m src.comparison report --runs artifacts/comparison --output "artifacts/comparison_report_$ReportStamp"
powershell.exe -NoProfile -ExecutionPolicy Bypass -File scripts/native-services.ps1 stop
```

Use `--runs $Batch` for just one batch, or a parent containing the intended study
batches and deployment records. The broad example includes all attempts under
`artifacts/comparison`; inspect run IDs and smoke labels. Reports refuse overwrites.

Outputs: `transactions.csv`, `runs.csv`, `rounds.csv`, `operations.csv`,
`per_seed_coverage.csv`, `aggregate.csv`, charts and `report.md`. Raw receipts stay
in run journals. Missing measurements remain unavailable. Fees are test-currency
amounts, not real spending or automatically comparable fiat costs.
