# Fresh eight-RPC main campaign

400 scheduled full attempts: eight RPC services x five seeds x ten repetitions.
Base: official, PublicNode, BlockReq, dRPC (200 attempts).
Arc: Circle, dRPC, QuickNode (150 attempts).
Hedera: Hashio (50 attempts).
Seeds: 42, 123, 2026, 777, 1001. Scheduling seed: 2026.

Selection is based on the eight completed seed-42 pilot runs, recorded with an
artifact hash in rpc_profiles.main8.json. This is selection on prior success,
not evidence of guaranteed reliability. With one Hedera provider, this campaign
cannot compare providers within Hedera. Cross-network and same-seed repetition
analyses remain available. Failed scheduled attempts remain in the denominator.

All V7 settings, frozen inputs, final-test gate, timing/fee/finality diagnostics,
and failure controls are unchanged. No previous pilot/main12 observations count
as repetitions in this fresh campaign. No training source changes were made.
Historical profiles, plans, failed attempts, receipts and reports remain intact.

## Close the old campaign first (PowerShell)

Ensure the previous launcher has exited. Then:

```powershell
Set-Location "C:\Users\AV11150\Desktop\RESEARCH\DATA\carbon_fl_xgboost_app\rizemind-carbon-blueprint"
$Python = (Resolve-Path .venv\Scripts\python.exe).Path
& .\scripts\native-services.ps1 stop
& $Python -m src.campaign --profile-config rpc_profiles.main12.json reconcile --campaign artifacts/comparison/main12_v1 --attempt a000004200005 --services-stopped
if ($LASTEXITCODE -ne 0) { throw "Unresolved old attempt; do not start main8." }
```

This is the last reported failed attempt. If additional attempts were started,
inspect the old campaign status and reconcile each interrupted attempt before
launching. The new launcher refuses old non-completed attempts without saved
reconciliation. Never delete transaction evidence or recovery records.

## Start or continue (PowerShell)

```powershell
powershell.exe -NoProfile -ExecutionPolicy Bypass -File .\scripts\run-main8-campaign.ps1
```

This command submits public testnet transactions when manually executed. It
starts the eight native Flower services and executes sequentially. It skips
completed/reconciled attempts on continuation and preserves failure outcomes.
Unknown transaction or worker state pauses for manual reconciliation. It does
not retry until ten successes. Keep the laptop awake, powered and online.

Plan/results: artifacts/comparison/main8_v1/
Reports: artifacts/comparison/main8_v1_report_<timestamp>/dashboard.html
Profiles: rpc_profiles.main8.json
Original campaign: artifacts/comparison/main12_v1/ (preserved separately).

For a failed new attempt, stop services, then use:

```powershell
$Attempt = "REPLACE_WITH_EXACT_ATTEMPT_ID"
& .\scripts\native-services.ps1 stop
& $Python -m src.campaign --profile-config rpc_profiles.main8.json reconcile --campaign artifacts/comparison/main8_v1 --attempt $Attempt --services-stopped
if ($LASTEXITCODE -ne 0) { throw "Unresolved; do not restart." }
powershell.exe -NoProfile -ExecutionPolicy Bypass -File .\scripts\run-main8-campaign.ps1
```

No public transactions were submitted to validate this new selection. Previous
main12 cost/runtime estimates apply to a different schedule; do not label them
as estimates for 400 attempts. Funding checks are still required as balances
and fees change. Direct Forge/Anvil commands, if needed, remain in Git Bash.
