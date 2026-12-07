# Selected twelve-endpoint main campaign

This is the authorized main study: **12 endpoints × 5 seeds × 10 scheduled full
attempts = 600**, with 300 Base, 200 Arc and 100 Hedera attempts. Seeds are 42,
123, 2026, 777 and 1001. The screened endpoints are frozen in
`rpc_profiles.main12.json`, including screening evidence hashes and five excluded
profiles. Original 17/9-profile configurations and all scientific evidence remain.
Passing public read checks does not guarantee transaction access or full-run reliability.

No new smoke or pilot is required by this workflow. Offline validation passed all
five V7 seeds, plus instrumented seed 42; automated checks are documented in
`validation/main600_measurements.md`. Pilot observations are not main repetitions.

## Launch — one PowerShell command

Run from any directory:

```powershell
powershell.exe -NoProfile -ExecutionPolicy Bypass -File "C:\Users\AV11150\Desktop\RESEARCH\DATA\carbon_fl_xgboost_app\rizemind-carbon-blueprint\scripts\run-main-campaign.ps1"
```

**This submits public testnet transactions.** The launcher uses the prepared frozen
plan `artifacts/comparison/main12_v1/`, starts native services if all are stopped,
processes remaining jobs sequentially and generates a fresh report when execution
finishes or pauses. No provider subscription or account creation is performed.
Keep the laptop plugged in, awake and online; avoid competing training or signer
processes. Full execution may require weeks rather than the seed-42 pilot's hours:
the other seeds run more rounds. Inspect `RESOURCE_GUIDANCE.md` in the campaign
directory for explicit planning assumptions and test-token funding estimates.

Prerequisites: the synchronized project `.venv`, existing wallet `.env`, funded
aggregator and trainer accounts on all three networks, the saved factory records
and prepared `artifacts/v7_inputs/`. Public profiles need no provider credentials
in configuration, but each service may restrict anonymous requests. Existing
final-test authorization remains separately required; launch does not evaluate it.

## Results and progress

- Attempt artifacts: `artifacts/comparison/main12_v1/<attempt-id>/j/`.
- Controller outcome/initial diagnosis: `main12_v1/states/<attempt-id>.json`.
- Durable phase/round checkpoints: `j/model/partial_rounds.json`,
  `partial_progress.json`, `partial_history.json`, and `round_times.json`.
- Censored process timing: `j/execution_timing.json`. No final completed model is
  invented from partial training. `fully_closed_rounds` means all round phases closed.
- Request, receipt, phase and fee evidence: `j/transactions/`.
- Finality status and unavailable reason: transaction records plus
  `finality_capability.json` / `finality_summary.json` for the configured EVM observer.
- Reconciliation findings: append-only `j/failure_followups.jsonl`; the initial
  failure state remains intact. A later successful receipt does not make training successful.

Terminal progress shows current attempt/full schedule, RPC, seed, repetition,
last observed stage/round and completed/failed/unresolved/remaining counts. Quiet
periods print a status line every 15 seconds. This is not a remote liveness guarantee.

Each final/pause report is saved to a NEW
`artifacts/comparison/main12_v1_report_<timestamp>/` folder. It contains the offline
dashboard, readable report, request/transaction/round/phase/attempt CSVs, new
`partial_rounds.csv`, `finality.csv`, `failure_followups.csv`, same-seed statistics,
paired effects and charts. Preserve each report snapshot.

## Failure policy and safe continuation

Ten attempts means ten scheduled attempts, not ten successes. Safe operational
preflight failures automatically close and continue only when no worker was
dispatched, the gateway is closed and no transaction journal exists. Other failures,
operator interruptions, unknown defects and uncertain worker/submission states pause.
Do not automatically resubmit, delete journals or switch the experiment's provider.

To inspect and reconcile, first identify the exact attempt in terminal/state output:

```powershell
Set-Location "C:\Users\AV11150\Desktop\RESEARCH\DATA\carbon_fl_xgboost_app\rizemind-carbon-blueprint"
$Python = (Resolve-Path .venv\Scripts\python.exe).Path
$Main = "artifacts/comparison/main12_v1"
& $Python -m src.campaign --profile-config rpc_profiles.main12.json status --campaign $Main
& .\scripts\native-services.ps1 stop
$Attempt = "REPLACE_WITH_EXACT_ATTEMPT_ID"
& $Python -m src.campaign --profile-config rpc_profiles.main12.json reconcile --campaign $Main --attempt $Attempt --services-stopped
if ($LASTEXITCODE -ne 0) { throw "Unresolved; inspect transaction evidence. Do not restart." }
```

Once reconciled, run the SAME one-command launcher again. Completed and safely
closed failed jobs are skipped; the next unstarted attempt runs. It never replays
a failed attempt as if the failure did not occur. Explicit nonce recovery is a
separate action, using `--profile-config rpc_profiles.main12.json` and the original
`--rpc-profile`. Any alternate recovery route must be explicitly selected and is
audited separately; it never turns into training failover.

## Regenerate/open a report without training or network calls

Prefer generating a snapshot while the launcher is paused or finished:

```powershell
$Report = "artifacts/comparison/main12_v1_report_$(Get-Date -Format yyMMdd_HHmmss)"
& $Python -m src.campaign --profile-config rpc_profiles.main12.json report --campaign $Main --output $Report
if ($LASTEXITCODE -ne 0) { throw "Report generation failed; original evidence is preserved." }
Invoke-Item "$Report/dashboard.html"
```

Reports/dashboard require saved artifacts, not wallet credentials or blockchain
access. Failures remain in coverage/reliability denominators. Successful-run
performance summaries are conditional on completion; partial runtimes are censored.
Missing values stay unavailable. Different currencies are never added together.

## Measurement definitions

Finality is observed after training with a shared 30-second polling budget for EVM
finalized-tag observation, inherited from `networks.json`. Individual RPC calls can
extend beyond that budget. Unsupported/invalid finalized queries are cached within
the attempt and not repeatedly polled. Query errors, unavailable blocks, unverified
canonical blocks, missing receipts and window expiry receive separate reasons.
These are observation upper bounds, NOT exact consensus times. Base finality may
remain unavailable. Hedera uses the fixed configured Mirror observer; its indexing
observation is also an upper bound. Completion does not require every finality
observation to be available. Receipt/confirmation and finality are separate fields.

Application receipt waiting remains unchanged (the existing 120-second Web3 call
default); failure to observe a receipt is not proof of a revert or permanent rejection.
Training data, CADT weights, aggregation, client ordering, validation, stopping and
best-model selection are unchanged. Partial journal writes are instrumentation and
are included in relevant measured wall time; timing spans overlap and are not additive.

Failure explanations report observed errors and phases, without exception messages,
raw signed transactions or credentials. Underlying causes such as provider load,
quotas, routing and clock differences can remain unknown. A hostname/URL is never
used as proof of independent infrastructure. Recommendations must preserve these limits.

## Explicit extensions after reviewing the initial campaign

Only after all parent attempts are completed or reconciled, and without source,
profile, policy or endpoint changes:

```powershell
& $Python -m src.campaign --profile-config rpc_profiles.main12.json plan --output artifacts/comparison/main12_v2 --stage main --repetitions 20 --extend-from $Main
& $Python -m src.campaign --profile-config rpc_profiles.main12.json run --campaign artifacts/comparison/main12_v2 --max-attempts 600 --failure-policy continue-safe
# After that extension is completed/reconciled:
& $Python -m src.campaign --profile-config rpc_profiles.main12.json plan --output artifacts/comparison/main12_v3 --stage main --repetitions 30 --extend-from artifacts/comparison/main12_v2
```

Each extension schedules 600 NEW attempts, not repetitions of the completed jobs.
Never edit a frozen plan's hashes. Source or measurement-policy changes require a
fresh reviewed campaign and separate protocol grouping. Ten repetitions do not
guarantee stability or a high reliability lower bound; insufficient evidence is valid.
