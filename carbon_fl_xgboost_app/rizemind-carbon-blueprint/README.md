# Rizemind Carbon Blueprint

This blueprint wraps the carbon credit federated XGBoost workflow with Rizemind authentication, contribution scoring, and blockchain-backed auditability.

## What it contains

- Flower server and clients for federated XGBoost training
- Rizemind authentication and model notary hooks
- Decentralized Shapley contribution scoring
- MLflow-backed metric storage
- Docker Compose files for Superlink, Supernodes, and Superexec
- Exported run artifacts including blockchain audit metadata

## Requirements

- Python 3.12+
- `uv`
- Docker and Docker Compose

## Install dependencies

```bash
uv sync --all-groups
```

## Configure secrets

1. Copy `.env.example` to `.env`.
2. Set `RIZENET_MNEMONIC` to the mnemonic used for the aggregator and trainer accounts.

```bash
cp .env.example .env
```

The default configuration reads `[tool.eth.account].mnemonic` from `$RIZENET_MNEMONIC`. If you prefer Rizemind's keystore flow, you can switch to `[tool.eth.account.mnemonic_store]` instead.

## Build Docker images

```bash
docker build -f docker/superexec.Dockerfile -t rizemind_superexec:0.0.1 .
```

## Create the network

```bash
docker network create flwr-network
```

## Standard deployment

The default `local-deployment` profile is pinned to the best pre-Rizemind
4-node FL configuration that was selected from the repository analysis:

- agencies: `calyx,bezero,sylvera,cadt`
- rounds: `50`
- local epochs: `8`
- early stop: `val_f1_macro`, min rounds `18`, patience `10`
- XGBoost params: the winning CADT-lite refinement trial values
- mounted training data: repo-root `data/agency_split_summary.json`, which already
  materializes the winning CADT-lite weighting profile used by the non-Rizemind run

Start the 4-client local chain setup:

```bash
docker compose -f docker/superlink.docker-compose.yaml -f docker/supernode.docker-compose.yaml up -d
```

Run the Flower deployment:

```bash
uv run flwr run . local-deployment --stream
```

If you want to confirm the pinned defaults before launching, run:

```bash
python -m unittest tests.test_best_local_network_config
```

## Smoke deployment

Use the smoke profile when validating auth, account mapping, and audit outputs with a small run:

```bash
docker compose -f docker/superlink.docker-compose.yaml -f docker/supernode.smoke.docker-compose.yaml up -d

uv run flwr run . local-deployment-smoke --stream --run-config "num-server-rounds=2 local-epochs=1 min-train-nodes=2 min-evaluate-nodes=2 min-available-nodes=2 num-supernodes=2 active-agencies='calyx,bezero' agency-nodes-per-agency=1 early-stop-enabled=false"
```

## Exported artifacts

Each completed run writes artifacts under `artifacts/exports/...`, including:

- `final_model.json`
- `metrics_history.csv`
- `final_test_metrics.json`
- `run_summary.json`
- `rizemind_audit.json`
- `rizemind_contributions.csv`

## Tear down

```bash
docker compose -f docker/supernode.docker-compose.yaml -f docker/superlink.docker-compose.yaml down
docker compose -f docker/supernode.smoke.docker-compose.yaml -f docker/superlink.docker-compose.yaml down
docker network rm flwr-network
```
