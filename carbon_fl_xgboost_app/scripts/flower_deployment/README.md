# Flower deployment

This workflow targets Flower 1.25.0. A local two-round Scenario A smoke run
completed with one SuperLink and three SuperNodes; all ten full multi-seed
runs have passed local parity checks. The cross-machine setup has not been
verified. The current output records
serialized Flower Message sizes, not TCP, TLS, HTTP/2, retransmission, or other
transport overhead. Earlier smoke runs record model payload sizes only.

Run from `carbon_fl_xgboost_app` in PowerShell with a fresh output path:

```powershell
$v7 = (Resolve-Path 'artifacts/experiments_v7/complete_v7_20260925_215345').Path
powershell.exe -NoProfile -ExecutionPolicy Bypass -File scripts/flower_deployment/run_deployment_seed.ps1 `
  -Seed 42 -Scenario A -BundleRoot "$v7/bundles/scenario_a/seed_42" `
  -PolicyPath "$v7/selection/federated_search/agency/fedxgb_bagging/seed_42/selected_federated_policy.json" `
  -OutputRoot 'flower_deployment_runs/NEW_UNIQUE_NAME' -SmokeRounds 2
```

Omit `-SmokeRounds` for the selected policy's full run. Each output path must be
new; prior attempts and original V7 artifacts are never overwritten. The
runner starts local services without TLS; use only on a trusted host. Its
process-tree cleanup depends on Windows permissions to terminate its children.
The committed app `.gitignore` excludes local data and the separate blockchain
project from the Flower bundle. The runner packages a small isolated app copy
so Flower does not recursively scan those directories.

The paper's equal-reliability experiment is a later diagnostic, distinct from
the original V7 final CADT method. Its saved client memberships and weights
can be combined with matching V7 feature rows using `build_diagnostic_bundle.py`.
`verify_historical.py` must pass against the saved diagnostic before using such
an adapter. The diagnostic aggregated BeZero, Calyx, Sylvera in that order:
the deployment preserves partition IDs 0, 1, 2 and uses order 1, 0, 2 for this
experiment. `replay_emulation.py` records hashes unavailable in historical
logs; `verify_parity.py` compares those hashes, scores, and selected validation
probabilities against a completed deployment.

For a future multi-machine deployment, provide a SuperLink on the server and
one SuperNode on each agency machine. Use `split_bundle_per_agency.py` to
create three bundles and transfer only the corresponding directory to each
agency. Run `start_supernode.ps1` with that local directory, the server's Fleet
address, and an available local ClientAppIo port. Set
`CARBON_FL_EMBEDDED_CONFIG=1` in each service environment. The client checks
that its bundle's `clients/` directory has exactly its own file, and verifies
the copied preprocessor against the snapshot hash. That check is not an OS
permission boundary: isolate the machines, accounts, and filesystems separately.
The local runner creates all three bundles on one host and therefore does not
establish agency data custody. A real network deployment must configure TLS,
authentication, and appropriate access controls; the local insecure setting
is not a production configuration.
`start_superlink.ps1` binds the Fleet API to loopback by default; a network
deployment must explicitly supply a reachable server interface via `-FleetBind`.
