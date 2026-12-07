# All-public RPC campaign — PowerShell

## Single-command launch after reviewing prerequisites

From the blueprint directory:

```powershell
powershell.exe -NoProfile -ExecutionPolicy Bypass -File .\scripts\run-public-campaign.ps1
```

This command **submits public testnet transactions**. It creates `pub_main10` if
absent, starts the eight native services when all are stopped, and runs up to 850
remaining jobs sequentially with safe continuation. Partial service startup blocks
execution. It generates `artifacts/comparison/pub_main10_report/` after the runner
ends or pauses. Existing completed or safely reconciled attempts are skipped.
Uncertain worker/transaction outcomes still pause for reconciliation. A changed
frozen protocol requires a fresh reviewed campaign, never edited hashes. Keep the
laptop awake, plugged in and connected; no other training or signer process may run.
Provider-specific anonymous access, sustained capacity and funds are not guaranteed
by passing offline tests. Use the checks below before choosing full execution.

This study uses `rpc_profiles.public.json`: 11 Base Sepolia endpoints, four Arc
Testnet endpoints and two Hedera Testnet endpoints. No provider API key is required
by this configuration; this does not guarantee anonymous access is actually allowed.
The original nine-profile configuration and historical results remain separate.

There are **850 scheduled full attempts** at ten repetitions and five seeds:
550 Base + 200 Arc + 100 Hedera. This replaces the 450-attempt estimate only for
this new study. Base official and preconfirmation are the same provider with
different endpoint identities; do not interpret them as independent infrastructure.
dRPC is marked as an aggregator. Ten repetitions cannot complete an eleven-position
rotation for Base: scheduling balances positions as closely as possible, with each
endpoint missing one position per seed. Start-gap exclusions still apply to pairs.

## 1. Environment and profile list

```powershell
Set-Location "C:\Users\AV11150\Desktop\RESEARCH\DATA\carbon_fl_xgboost_app\rizemind-carbon-blueprint"
uv --cache-dir .uv-cache sync --locked
$Python = (Resolve-Path .venv\Scripts\python.exe).Path
$env:Path = "$env:USERPROFILE\.foundry\bin;$env:Path"
$RpcConfig = "rpc_profiles.public.json"
& $Python -m src.campaign --profile-config $RpcConfig profiles
```

Keep the original wallet `.env` locally. Public RPC access does not eliminate the
need for funded testnet signers. Never share the wallet secret or mnemonic.

## 2. Read-only candidate checks — no wallet needed

```powershell
$Stamp = Get-Date -Format yyyyMMdd_HHmmss
& $Python scripts/check_public_candidates.py --output "artifacts/rpc_checks/public_$Stamp.json"
```

All 17 candidates are tried. The script sends no transactions and loads no wallet.
Read `validation/public_rpc_candidates_20261031.md`: observed failures include
401, 429 and 503. Keep these candidates and failure evidence; do not silently
substitute another service. A 401 needs access-policy investigation; 429 is a
rate-limit observation, and 503 is availability at that observation time.

## 3. Workflow-specific read-only checks

For bounded repeated checks of a selected subset, without transaction submission:

```powershell
$Stamp = Get-Date -Format yyyyMMdd_HHmmss
& $Python scripts/check_public_readiness.py --profiles base-sepolia-official arc-testnet-circle arc-testnet-blockdaemon --samples 2 --output "artifacts/rpc_checks/ready_$Stamp"
```

This saves basic probes, per-sample capability checks and `summary.json`. A pass
does not prove anonymous write support; transient retries must also be reviewed.
See `validation/remaining_rpc_readiness_20261031.md` for the eleven-endpoint check.

```powershell
$Profiles = (Get-Content $RpcConfig -Raw | ConvertFrom-Json).profiles.PSObject.Properties.Name
foreach ($Profile in $Profiles) {
    & $Python -m src.campaign --profile-config $RpcConfig check --profile $Profile --funded --output "artifacts/rpc_checks/funded_${Profile}_$Stamp.json"
    if ($LASTEXITCODE -ne 0) { Write-Warning "Not ready: $Profile. Preserve evidence and investigate." }
}
```

These checks use the existing wallet addresses and deployment records but submit
no transactions. Failed capability checks are not full training repetitions.
Investigate incompatible/authentication errors before spending tokens on full runs.
If an endpoint cannot participate, record its exclusion explicitly in the study
report; do not describe a reduced plan as the all-17 study.

## 4. Tests, local validation and services

Follow sections 4–6 of `CAMPAIGN_RUNBOOK.md` for offline equivalence, the isolated
local-chain smoke and native services. Direct Forge/Anvil commands use Git Bash.
Do not run old Docker training or another signer process concurrently.

## 5. Inspect a smoke plan — planning submits nothing

Campaign folder names must be at most 20 characters to keep Windows artifact paths
short. For timestamped names, use `$Stamp = Get-Date -Format yyMMdd_HHmmss` and
`$Smoke = "artifacts/comparison/sm_$Stamp"` (16 characters), or
`$Pilot = "artifacts/comparison/pi_$Stamp"`. Do not append a full timestamp to
`pub_smoke_` or `pub_pilot_`: that exceeds the limit.

```powershell
& $Python -m src.campaign --profile-config $RpcConfig plan --output artifacts/comparison/pub_smoke --stage smoke --seeds 42 --repetitions 1
Get-Content artifacts/comparison/pub_smoke/campaign.json
```

This schedules 17 attempts, two rounds each. Only when ready, the following
**manual command submits testnet transactions**, at most one attempt per invocation:

```powershell
& $Python -m src.campaign --profile-config $RpcConfig run --campaign artifacts/comparison/pub_smoke --max-attempts 1
```

Run again to continue to the next unstarted attempt, provided the previous attempt
is terminal. `--failure-policy continue-safe` is the default: a proven operational
preflight failure is recorded and automatically closed once the gateway is closed,
no worker was dispatched and no transaction journal exists. The launcher proceeds
without replaying it. Failures after dispatch, unknown defects, operator interruption,
or possible transactions pause for inspection/reconciliation. Use `--failure-policy stop`
to stop on every failure. `--max-attempts` counts successes AND safely closed failures.
Smoke/pilot observations are excluded from main repetitions.

## 6. Pilot and main plans

```powershell
& $Python -m src.campaign --profile-config $RpcConfig plan --output artifacts/comparison/pub_pilot --stage pilot --seeds 42 --repetitions 1
# Manual public execution, one full pilot attempt:
& $Python -m src.campaign --profile-config $RpcConfig run --campaign artifacts/comparison/pub_pilot --max-attempts 1
# Continue manually; review actual request volume and public rate limits.
& $Python -m src.campaign --profile-config $RpcConfig report --campaign artifacts/comparison/pub_pilot --output artifacts/pub_pilot_report

# Freeze a fresh main plan after reviewing the pilot, funding and policy:
& $Python -m src.campaign --profile-config $RpcConfig plan --output artifacts/comparison/pub_main10 --stage main --repetitions 10 --random-seed 2026 --analysis-policy campaign_policy.json
Get-Content artifacts/comparison/pub_main10/campaign.json
# Manual public execution, one scheduled attempt:
& $Python -m src.campaign --profile-config $RpcConfig run --campaign artifacts/comparison/pub_main10 --max-attempts 1
```

To process the entire remaining schedule in one invocation, after checks/services:

```powershell
& $Python -m src.campaign --profile-config $RpcConfig run --campaign artifacts/comparison/pub_main10 --max-attempts 850 --failure-policy continue-safe
```

This is sequential execution, not 850 concurrent jobs. It still pauses on uncertain
submissions or workers and protocol changes. It never retries a failed independent
repetition until success. Keep the laptop awake and preserve partial results.

Terminal progress now shows `[PILOT] Attempt 3/10` (or the main campaign count),
RPC, seed, human-numbered repetition, last observed stage and training round.
It prints at stage changes and every 15 seconds during a quiet attempt. Counts
include completed, failed, unresolved, not started and remaining. Remaining includes
the active/unresolved attempt; a safely closed failure is no longer remaining.
The ordinal refers to the full saved schedule, including on resume, not just the
current invocation. Session/attempt limits may intentionally leave jobs unstarted.
The phase is the latest observed log/controller stage, not proof of remote liveness
or a measured ETA. Variable early stopping means a round percentage is not inferred.

Review estimated costs/runtime, missing estimates and balance headroom. Public does
not mean unlimited. No failover is used, and public submission support is unverified
until manually tested. Keep the same `$RpcConfig` on every command, including resume.

## 7. Interrupted/failed attempts and continuation

Use `status` to obtain the exact attempt ID. Stop native services before reconciliation.
Do not replace the placeholder below until you have identified the interrupted attempt.

```powershell
& $Python -m src.campaign --profile-config $RpcConfig status --campaign artifacts/comparison/pub_main10
powershell.exe -NoProfile -ExecutionPolicy Bypass -File .\scripts\native-services.ps1 stop
$Attempt = "REPLACE_WITH_EXACT_ATTEMPT_ID"
& $Python -m src.campaign --profile-config $RpcConfig reconcile --campaign artifacts/comparison/pub_main10 --attempt $Attempt --services-stopped
if ($LASTEXITCODE -ne 0) { throw "Unresolved: do not replay; inspect saved evidence" }
powershell.exe -NoProfile -ExecutionPolicy Bypass -File .\scripts\native-services.ps1 start
& $Python -m src.campaign --profile-config $RpcConfig run --campaign artifacts/comparison/pub_main10 --max-attempts 1
```

Reconciliation can fail while the selected endpoint is unavailable. Preserve the
attempt until resolved; do not switch providers under its identity. Nonce recovery
is a separate explicit transaction procedure described in the campaign runbook.

For Base only, an already saved recovery self-transfer rejected with HTTP 429 can
use `src.nonce_recovery --recovery-rpc-profile <explicit-other-profile>` together
with the ORIGINAL `--rpc-profile`. This is a separately audited recovery operation,
not experimental failover. Preview is read-only; `--submit` requires unchanged nonce,
correct signer and an identical reconstructed hash. After a journaled route send,
further invocations only observe that hash; they never automatically resend.
See `validation/explicit_recovery_route_20261031.md` for the Tenderly incident.
Known failed attempts remain in the denominator; continuation starts the next job.

Failures also receive a short `failure_explanation` in the saved controller state,
the report's `failures.csv` and `attempts.csv`, and the dashboard diagnostics table.
The category and evidence level distinguish recorded symptoms from an unknown root
cause. Exception messages and credential-bearing URLs are not copied into summaries.
Historical campaign artifacts are never rewritten to add these descriptions; reports
can derive them from saved telemetry. A recovered RPC error within a successful run
does not by itself label that run failed. Unknown interrupted outcomes remain unresolved.

## 8. Report, dashboard and extensions

To view Base, Arc and Hedera from separate smoke batches in one offline dashboard:

```powershell
& $Python -m src.campaign report-multi --campaigns artifacts/comparison/sm_261031_175326 artifacts/comparison/sm_261031_182550 artifacts/comparison/sm_261031_184104 --output "artifacts/comparison/all_smoke_$(Get-Date -Format yyMMdd_HHmmss)"
```

Open `dashboard.html` under the printed output directory. Statistical groups retain
campaign study and protocol identity, and frozen analysis policies must match.
Shared lineage folders are deduplicated. Different campaigns can reuse attempt IDs;
the dashboard uses campaign plus attempt identity. Unstarted jobs in abandoned
partial plans stay visible, so summed scheduled jobs are not unique endpoint counts.
This command does not access wallets or networks and launches no training.

```powershell
& $Python -m src.campaign --profile-config $RpcConfig report --campaign artifacts/comparison/pub_main10 --output artifacts/pub_main10_report
Invoke-Item artifacts/pub_main10_report/dashboard.html
# Only after all parent attempts are completed or reconciled:
& $Python -m src.campaign --profile-config $RpcConfig plan --output artifacts/comparison/pub_main20 --stage main --repetitions 20 --extend-from artifacts/comparison/pub_main10
# Execute the new 850 attempts manually; original attempts are not repeated.
# After finishing/reconciling that extension:
& $Python -m src.campaign --profile-config $RpcConfig plan --output artifacts/comparison/pub_main30 --stage main --repetitions 30 --extend-from artifacts/comparison/pub_main20
```

Plans are immutable. Source/profile/endpoint changes require a fresh reviewed plan.
Use fresh output names if the examples already exist. Report limitations and
within-seed failure/variation tables before interpreting endpoint rankings.
