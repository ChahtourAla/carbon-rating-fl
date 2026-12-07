# Manual repeated-run and multi-RPC V7 study

Current failure policy: the launcher defaults to `--failure-policy continue-safe`.
It automatically records/closes operational preflight failures only after the gateway
is closed, no worker dispatch occurred, and no transaction journal exists. Other
failures still pause for manual reconciliation. `--failure-policy stop` restores
stop-on-every-failure behavior. Attempt limits count successes and safely closed failures.

For the expanded all-17 public endpoint study, use [PUBLIC_RPC_RUNBOOK.md](PUBLIC_RPC_RUNBOOK.md).
It uses a separate profile file and schedules 850 main attempts. This guide retains
the original nine-profile, 450-attempt configuration.

Use the project-local Python. Existing completed runs and frozen inputs are retained.
No public transaction is submitted by `profiles`, `plan`, `status`, `check`, or
`report`. Commands named `run`, nonce recovery `--submit`, and contract deployment
DO submit transactions when you invoke them. Do not run independent launchers,
deployments, wallets using the same signer, or old Docker training concurrently.

## 1. Set up — PowerShell

```powershell
Set-Location "C:\Users\AV11150\Desktop\RESEARCH\DATA\carbon_fl_xgboost_app\rizemind-carbon-blueprint"
uv --cache-dir .uv-cache sync --locked
$Python = (Resolve-Path .venv\Scripts\python.exe).Path
$env:Path = "$env:USERPROFILE\.foundry\bin;$env:Path"
& $Python --version
```

Read [RPC_CREDENTIALS.md](RPC_CREDENTIALS.md), create only the accounts you choose,
and fill `.env.rpc` from the ignored template. Keep the existing wallet `.env`.
Record actual service tiers/limits in `rpc_profiles.json` before planning. Shared
inputs must already exist at `artifacts/v7_inputs`; do not prepare different data.

## 2. List and check services — PowerShell

```powershell
& $Python -m src.campaign profiles
$Profiles = @("base-public", "base-alchemy", "base-quicknode", "arc-circle", "arc-drpc", "arc-quicknode", "hedera-hashio", "hedera-hgraph", "hedera-quicknode")
New-Item -ItemType Directory -Force artifacts/rpc_checks | Out-Null
foreach ($Profile in $Profiles) {
    & $Python -m src.campaign check --profile $Profile --output "artifacts/rpc_checks/$Profile.json"
    if ($LASTEXITCODE -ne 0) { throw "RPC check failed for $Profile; resolve credentials/capabilities first" }
}
```

Expected chain IDs: Base 84532, Arc 5042002, Hedera 296. Read checks are not proof
that raw-transaction submission works. They do not measure a provider ranking.
Exact block/receipt null handling, funding, contract execution, quotas, and private
plan eligibility require the following preflight/smoke checks.

## 3. Wallet, factory and permissions — PowerShell

```powershell
& $Python -m src.comparison addresses
foreach ($Profile in $Profiles) {
    & $Python -m src.campaign check --profile $Profile --funded
    if ($LASTEXITCODE -ne 0) { throw "Funding/factory check failed for $Profile" }
}
```

Fund the aggregator AND three trainer accounts through the network faucets listed
in the original [RUNBOOK.md](RUNBOOK.md). Use only testnets. Preflight validates
chain ID, balances, existing factory code, deployment artifact identity and any
configured allowlist requirement. All RPC services on one chain use the same
existing factory; do not deploy a separate factory for every provider.

If a testnet reset or missing factory requires deployment, first confirm the chain
and follow the existing deployment section in RUNBOOK. The implemented CLI is:

```powershell
$Stamp = Get-Date -Format yyyyMMdd_HHmmss
& $Python -m src.comparison deploy --network base-sepolia --output "artifacts/comparison/deploy_base_$Stamp"
# Only if actually needed, replace network/output for arc-testnet or hedera-testnet.
```

Deployment uses the original per-network transport and is separate from the pinned
provider trial. The private provider is validated against the resulting factory
through `campaign check --funded`. Do not re-deploy valid historical contracts.

## 4. Offline validation — PowerShell

```powershell
& $Python -m unittest discover -s tests -q
if ($LASTEXITCODE -ne 0) { throw "Tests failed" }
$Stamp = Get-Date -Format yyyyMMdd_HHmmss
& $Python -m src.comparison equivalence --inputs artifacts/v7_inputs --output "artifacts/v7_equivalence_rpc_$Stamp" --seeds 42 123 2026 777 1001
if ($LASTEXITCODE -ne 0) { throw "V7 equivalence failed" }
& $Python scripts/offline_observability_equivalence.py --output "artifacts/v7_observed_$Stamp" --seeds 42
if ($LASTEXITCODE -ne 0) { throw "Instrumented equivalence failed" }
```

This does not open final-test records or use blockchain accounts. Source/dependency/
input/config identities are frozen when planning. Fix code and validate BEFORE
creating the campaign; changes afterward intentionally prevent execution.

## 5. Isolated local-chain smoke — Git Bash

Use Git Bash for direct Foundry commands:

```bash
cd /c/Users/AV11150/Desktop/RESEARCH/DATA/carbon_fl_xgboost_app/rizemind-carbon-blueprint
export PATH="$HOME/.foundry/bin:$PATH"
forge --version
anvil --version
.venv/Scripts/python.exe scripts/local_campaign_smoke.py --anvil "$HOME/.foundry/bin/anvil.exe" --output artifacts/local_rpc_smoke_manual
```

Use a new output directory if it already exists. This script starts a hidden,
isolated loopback Anvil on an available port, uses only the standard public Anvil
development account, deploys a minimal contract, sends one self-transfer, verifies
receipts and fees, tests duplicate-send suppression, and stops its own process.
It does not touch project wallets, port 8545, Flower services, or public networks.
This validates the audited transport/contract path, not full distributed FL.

For full local Flower validation using the existing factory setup, follow the
original RUNBOOK's localnet deployment and services, then plan `--profiles local`
with `--stage smoke --seeds 42 --repetitions 1`. Use matching Anvil-only credentials
in that local session. Restore the public-study wallet environment and restart
services before any public test. Do not overwrite the actual wallet `.env`.

## 6. Manual public smoke — PowerShell

These next `run` commands spend test tokens. Start the existing native services:

```powershell
powershell.exe -NoProfile -ExecutionPolicy Bypass -File .\scripts\native-services.ps1 start
powershell.exe -NoProfile -ExecutionPolicy Bypass -File .\scripts\native-services.ps1 status
& $Python -m src.campaign plan --output artifacts/comparison/rpc_smoke --stage smoke --seeds 42 --repetitions 1
Get-Content artifacts/comparison/rpc_smoke/campaign.json
& $Python -m src.campaign run --campaign artifacts/comparison/rpc_smoke --max-attempts 1
```

Expected: nine two-round smoke attempts, one per service, executed one at a time.
Repeat the last command to advance; completed attempts are verified/skipped, not
repeated. Only increase `--max-attempts` after checking one successful attempt.
Full original-V7 equality is not expected for a deliberately truncated smoke run.

A public-only smoke without private credentials is:

```powershell
& $Python -m src.campaign plan --output artifacts/comparison/rpc_public_smoke --stage smoke --profiles base-public arc-circle hedera-hashio --seeds 42 --repetitions 1
& $Python -m src.campaign run --campaign artifacts/comparison/rpc_public_smoke --max-attempts 1
```

This is a separate smoke campaign; it does not satisfy private-provider validation.

## 7. Small full-workload pilot — PowerShell

```powershell
& $Python -m src.campaign plan --output artifacts/comparison/rpc_pilot --stage pilot --seeds 42 --repetitions 1
& $Python -m src.campaign run --campaign artifacts/comparison/rpc_pilot --max-attempts 1
# Repeat the run command until nine full pilot attempts are terminal.
& $Python -m src.campaign report --campaign artifacts/comparison/rpc_pilot --output artifacts/rpc_pilot_report
```

Pilot and smoke observations are ALWAYS excluded from main-study repetitions.
Use `requests.csv`, grouped by profile/method, to calculate account credit needs.
Compare observed call rates and monthly totals with your actual plan. Historical
run medians are initial estimates only. Missing RPC/credit/subscription estimates
are unavailable, not zero. A few successful probes cannot establish quota capacity.

The planner uses matching completed pilot telemetry to estimate per-method RPC
usage when available. Credit estimates require your configured method-credit rates.
Review estimates and account quotas before manually starting any campaign.

Paired comparisons require completed attempts in the same planned seed/time block
and actual start times within six hours by default. Excluded pairs are reported.
Success-rate Wilson intervals use terminal workflow outcomes; unresolved attempts
without a known outcome remain unknown. Coverage and the completed/started fraction
are shown separately. Generate reports while the launcher is paused for a consistent snapshot.

## 8. Freeze and inspect the main plan — PowerShell

Review `campaign_policy.json` BEFORE creating the plan. Defaults describe a practical
CV ≤20%, relative mean-interval halfwidth ≤10%, minimum 10 completed measurements,
and a separate reliability lower-bound target of 90%. These are configurable
criteria, not statistical guarantees. Even 30 zero-failure observations may not
meet the reliability criterion; the report must say insufficient evidence.

```powershell
& $Python -m src.campaign plan --output artifacts/comparison/rpc_main10 --stage main --repetitions 10 --random-seed 2026 --analysis-policy campaign_policy.json
Get-Content artifacts/comparison/rpc_main10/campaign.json
& $Python -m src.campaign status --campaign artifacts/comparison/rpc_main10
```

Expected: 450 scheduled full attempts (3 networks × 3 services × 5 seeds × 10).
The plan contains public identities, scheduling seed, provider-order blocks,
session assignments, frozen hashes, estimates and assumptions. Planning does not
require private credentials, submit transactions, reserve funds or prove access.
Campaign names are limited to 20 characters for Windows path compatibility.

Within each seed/network, provider positions rotate in a randomly initialized
order, keeping position counts within one over ten repetitions. Network ordering
is also reproducible. Runs within a time block are neighbouring, not simultaneous.
Time-of-day, underlying routing and network upgrades can still confound results.

## 9. Execute manually in manageable sessions — PowerShell

```powershell
& $Python -m src.campaign run --campaign artifacts/comparison/rpc_main10 --max-attempts 3
& $Python -m src.campaign status --campaign artifacts/comparison/rpc_main10
```

Repeat those commands in later sessions. Do not change source, inputs, dependencies,
provider profiles or credentials mid-campaign. An endpoint binding is created on
first use and checked thereafter; no silent failover or credential rotation is
allowed. Optional `--session 0` selects that plan's session assignment. A planned
session is not a promise that its runs fit into one day; use estimates and your
available time. Keep the laptop awake, plugged in and free of other training.

Artifacts: `rpc_main10/campaign.json`, `states/<attempt>.json`,
`<attempt>/j/` for the existing runner's model, receipts and metrics,
`<attempt>_host.jsonl` for host samples. All independent attempts use fresh state.

## 10. Failure, shutdown and safe continuation

The launcher stops on failure and never automatically replaces a failed attempt.
Ctrl+C does not cancel a remote Flower task. Stop native services before reconciling:

```powershell
powershell.exe -NoProfile -ExecutionPolicy Bypass -File .\scripts\native-services.ps1 stop
& $Python -m src.campaign status --campaign artifacts/comparison/rpc_main10
& $Python -m src.campaign reconcile --campaign artifacts/comparison/rpc_main10 --attempt REPLACE_WITH_ATTEMPT_ID --services-stopped
```

If successful, restart services and rerun the same `campaign run` command. The
failed/reconciled attempt remains a failed scheduled repetition; it is not replayed
or replaced by a success. Unstarted attempts continue. Pending/uncertain transactions
block advancement. Never create reconciliation files or delete journals by hand.

For a Hedera uncertain submission, the explicit nonce-recovery tool now accepts
`--rpc-profile` and uses the pinned endpoint/auth headers. Only after inspecting the
actual saved hash and with services stopped:

```powershell
# Preview only; replace all three placeholders with that attempt's actual values.
& $Python -m src.nonce_recovery --network hedera-testnet --run artifacts/comparison/rpc_main10/ATTEMPT_ID/j --transaction 0xFULL_ORIGINAL_TRANSACTION_HASH --rpc-profile hedera-hgraph
# Explicitly add --submit only after the preview checks and reviewing test-HBAR cost.
```

Do not use a different profile from the original attempt. Recovery transaction
evidence is stored in a short sibling path inside the campaign and remains outside
successful repetition samples. Use normal campaign reconciliation afterward.
Recovery does not resume training from the interrupted round.

Source/profile/input changes require a newly reviewed campaign; the current CLI
does not silently merge results across software versions. Existing attempts stay
preserved and reportable. Do not edit manifests/bindings to bypass this safeguard.

## 11. Statistics, charts and offline dashboard — PowerShell

```powershell
& $Python -m src.campaign report --campaign artifacts/comparison/rpc_main10 --output artifacts/rpc_main10_report
Invoke-Item artifacts/rpc_main10_report/dashboard.html
Invoke-Item artifacts/rpc_main10_report/report.md
```

Use a new report directory on each export; reports refuse overwrites. The dashboard
is a self-contained file, makes no network calls, and needs neither wallet nor API
credentials. It can be opened directly without a server. It filters campaign,
network, provider, seed, repetition and status; shows individual observations,
round timelines, phase measurements, within-seed uncertainty, paired comparisons
and failure evidence. Statistical tables use full planned repetitions for the
selected scientific group rather than conditioning reliability on “success only.”

Exports include attempts, requests, transactions, operations, phases, phase summaries,
rounds, host samples, same-seed summaries, paired effects, recovery transactions and
diagnostics. Fee sums use integer/Decimal arithmetic; charts are approximate floats.
Read the report's timing, censoring, small-sample and causal limitations.

For the original whole-tree historical/deployment/recovery comparison separately:

```powershell
$Stamp = Get-Date -Format yyyyMMdd_HHmmss
& $Python -m src.comparison report --runs artifacts/comparison --output "artifacts/historical_report_$Stamp"
```

That legacy network-level report does not stratify RPC providers. Do not use its
aggregates as the new within-network RPC comparison.

## 12. Explicit extension — PowerShell

Only after all parent attempts are completed or safely reconciled, and after
reviewing the predeclared precision rule:

```powershell
& $Python -m src.campaign plan --output artifacts/comparison/rpc_main20 --stage main --repetitions 20 --extend-from artifacts/comparison/rpc_main10 --analysis-policy campaign_policy.json
& $Python -m src.campaign run --campaign artifacts/comparison/rpc_main20 --max-attempts 3
```

Only repetitions 10–19 are scheduled; original repetitions 0–9 are not rerun.
The report follows the verified parent lineage and includes both fragments in the
same study. For 30, use `--repetitions 30 --extend-from .../rpc_main20` with a fresh
output. Source, profiles, input, versions, policy and scheduling protocol must match.
Extension is never automatic and does not guarantee a stable result.

```powershell
powershell.exe -NoProfile -ExecutionPolicy Bypass -File .\scripts\native-services.ps1 stop
```
