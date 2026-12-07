# V7 CADT federated learning on blockchain

The selected 12-endpoint, **600-attempt main campaign** is documented in
[MAIN_CAMPAIGN_RUNBOOK.md](MAIN_CAMPAIGN_RUNBOOK.md), with one-command manual launch.

All 17 supplied public RPC candidates are configured in `rpc_profiles.public.json`;
follow [PUBLIC_RPC_RUNBOOK.md](PUBLIC_RPC_RUNBOOK.md) for their separate study.

The new repeated-run study is documented in [CAMPAIGN_RUNBOOK.md](CAMPAIGN_RUNBOOK.md),
with account and endpoint setup in [RPC_CREDENTIALS.md](RPC_CREDENTIALS.md).

Runs only V7 `final_confidence_reliability_aware` across five frozen seeds.
Calyx, BeZero and Sylvera each train on their saved records, including CADT rows
allocated to them in V7. There is no fourth CADT client.

The Flower path preserves preprocessing, weights, bagging, client ordering and
stopping rules. Rizemind authentication, model signatures, contribution scoring,
distribution and blockchain round closure wrap training. Coalition aggregation
cannot mutate or replace the global training model.

Follow [RUNBOOK.md](RUNBOOK.md) for PowerShell setup, deployment, smoke runs,
experiments, final evaluation and reports. [NETWORKS.md](NETWORKS.md) documents
sources and measurement limits. Network settings live in [networks.json](networks.json).

Entry point: `python -m src.comparison --help`.
Active networks: Base Sepolia, Arc Testnet and Hedera Testnet.
Native Windows services: `scripts/native-services.ps1` (required to reproduce the
frozen Windows sampling trajectory). Docker remains an infrastructure option.
Flower is locked to 1.25.0 and XGBoost to 3.1.3, the saved V7 model version.
XGBoost 3.3.0 changes the predictions and selected rounds.

The obsolete trial/sweep scripts, legacy CSV loader, four-client Docker setup and
Flower 1.21 timing patches were removed. Original V7 artifacts, historical
blockchain results, secrets and deployed contract evidence are retained.

Offline validation is separate from live blockchain validation. Public runs need
Foundry, funded testnet EVM accounts, RPC access and deployed contracts. Hedera
requires test HBAR on the same four EVM addresses. RizeNet remains a legacy profile
for historical evidence; it is excluded from the default study.
