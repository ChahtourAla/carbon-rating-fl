# Base and Arc continuation while Hedera is quarantined

The original main8_v1 plan and all receipts/recovery evidence stay unchanged.
The new basearc_v1 plan contains only previously unstarted Base/Arc conditions,
identified by RPC profile, seed and repetition. Completed or reconciled failed
conditions are excluded, not repeated or counted as new successes. The source
campaign plan hash and exclusions are recorded in remaining_continuation.

The new controller source version is frozen separately. Do not silently pool
software versions in statistical summaries. Removing Hedera from the execution
order changes time blocks; retain that limitation in comparisons. The original
400-condition campaign remains incomplete until Hedera is resolved.

Explicit --quarantine-networks hedera-testnet bypasses an OTHER campaign's
unresolved guard only for failed/interrupted Hedera attempts with a saved closed
gateway marker and no Hedera jobs in the selected plan. It never marks those
transactions resolved. It cannot bypass an unresolved Base/Arc attempt, an active
started attempt, a missing gateway-closure marker, or same-campaign failures.
The global execution lock remains enabled; run sequentially with one signer.

## Manual PowerShell execution

Wait for the old launcher to exit. Stop native services to terminate old workers:

```powershell
Set-Location "C:\Users\AV11150\Desktop\RESEARCH\DATA\carbon_fl_xgboost_app\rizemind-carbon-blueprint"
& .\scripts\native-services.ps1 stop
powershell.exe -NoProfile -ExecutionPolicy Bypass -File .\scripts\run-basearc-campaign.ps1
```

This manually starts public testnet training/transactions on Base and Arc only.
Use this same launcher for safe continuation, not run-main8-campaign.ps1 (its
software freeze predates the new controller). No Hedera transactions are sent.
The launcher's finally block saves a fresh artifact-only report even on pause.

Results: artifacts/comparison/basearc_v1/
Reports: artifacts/comparison/basearc_v1_report_<timestamp>/dashboard.html
Quarantine audit markers: basearc_v1/quarantine_<campaign>_<attempt>.json
Original results: artifacts/comparison/main8_v1/ (unchanged).

For an interrupted Base/Arc attempt stop services, reconcile the exact NEW
attempt ID with rpc_profiles.basearc.json and campaign basearc_v1. Continue only
on success. Hedera nonce recovery stays separate and requires manual resolution.
No new public transactions were submitted during implementation/testing.

## Flower cache isolation correction

The native launcher now uses flower-isolated/server and separate agency0/1/2
FLWR_HOME directories, with each node/client pair sharing only its own home.
This avoids concurrent agencies truncating the same Flower 1.25 DiskFfs FAB.
Old caches are preserved. The process registry records flwr_home and transport_revision.
The basearc_v1/transport_isolation_revision.json sidecar records the operational
change after a000012300013. Treat pre/post-revision observations separately for
diagnostics; historical race timing was not captured. A real DiskFfs test
reproduced BadZipFile and verified separate-store integrity. Public end-to-end
validation remains pending. Stop services before resuming with the same launcher.

### Short-path correction (v2)

The longer flower-isolated paths exceeded Windows limits. The launcher now uses
project-local .f/s and .f/a0, .f/a1, .f/a2 homes (ignored by Git). Old caches are
preserved. Actual saved FAB installation was checked offline with Flower.
transport_short_paths_revision.json records the boundary after a000202600014.
Reconcile that failed attempt before restarting. No public run with v2 yet.
