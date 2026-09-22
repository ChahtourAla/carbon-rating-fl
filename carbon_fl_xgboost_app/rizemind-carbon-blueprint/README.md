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
3. Optionally set `RIZEMIND_NETWORK` to a fallback profile (`localnet`, `base-sepolia`, `arc-testnet`, or `testnet`).

```bash
cp .env.example .env
```

The default configuration reads `[tool.eth.account].mnemonic` from `$RIZENET_MNEMONIC`. If you prefer Rizemind's keystore flow, you can switch to `[tool.eth.account.mnemonic_store]` instead.

The server uses account `0` as the aggregator, and derives trainer addresses from accounts `1..N`.

- For `base-sepolia`, make sure account `0` has Base Sepolia ETH.
- For `arc-testnet`, make sure account `0` has Arc Testnet USDC from the Circle faucet, because USDC is the gas token on Arc.

## Build Docker images

```bash
docker build -f docker/superexec.Dockerfile -t rizemind_superexec:0.0.1 .
```

## Create the network

```bash
docker network create flwr-network
```

## Standard deployment

The default `local-deployment` Flower profile is pinned to the stable 4-node agency run. The blockchain backend is selected separately through `rizemind-network`.

- agencies: `calyx,bezero,sylvera,cadt`
- rounds: `50`
- local epochs: `1`
- early stop: `val_f1_macro`, min rounds `10`, patience `12`
- XGBoost params: the winning CADT-lite refinement trial values
- mounted training data: repo-root `data/agency_split_summary.json`, which already
  materializes the winning CADT-lite weighting profile used by the baseline run

The old `e8` profile remains useful for offline sweeps, but it was too aggressive
for the default Rizemind local-chain run and could collapse after only a few rounds.

### Localnet

Start the 4-client Flower setup:

```bash
docker compose -f docker/superlink.docker-compose.yaml -f docker/supernode.docker-compose.yaml up -d
```

Run the default local-chain deployment:

```bash
uv run flwr run . local-deployment --stream
```

You can also force the same profile explicitly:

```bash
uv run flwr run . local-deployment --stream --run-config "rizemind-network='localnet'"
```

### Base Sepolia

The Base Sepolia run still uses the same local Flower containers on your machine. The difference is that Rizemind writes its blockchain state to the public Base Sepolia testnet instead of your local chain.

Current official Base Sepolia details:

- RPC URL: `https://sepolia.base.org`
- Chain ID: `84532`
- Explorer: `https://sepolia.basescan.org`

The public Base endpoints are rate-limited, so they are fine for testing but not ideal for heavy production traffic.

Before the first Base Sepolia training run, deploy the Rizemind selector and swarm factory contracts to Base Sepolia so that Foundry generates the broadcast artifact expected by the blueprint:

```bash
cd forge

export PRIVATE_KEY=<YOUR_PRIVATE_KEY>
export SELECTOR_FACTORY_OWNER=$(cast wallet address --private-key "$PRIVATE_KEY")

forge script script/deployments/selectors/SelectorFactory.s.sol --rpc-url base-sepolia --private-key "$PRIVATE_KEY" --broadcast
forge script script/deployments/selectors/AlwaysSampled.s.sol --rpc-url base-sepolia --private-key "$PRIVATE_KEY" --broadcast
forge script script/deployments/selectors/RandomSampling.s.sol --rpc-url base-sepolia --private-key "$PRIVATE_KEY" --broadcast
forge script script/deployments/SwarmV1Factory.s.sol --rpc-url base-sepolia --private-key "$PRIVATE_KEY" --broadcast

cd ..
```

Those commands should create `forge/broadcast/SwarmV1Factory.s.sol/84532/run-latest.json`, which the Base Sepolia profile uses directly.

Start the same Flower services:

```bash
docker compose -f docker/superlink.docker-compose.yaml -f docker/supernode.docker-compose.yaml up -d
```

Run the deployment against the Base Sepolia blockchain profile:

```bash
uv run flwr run . local-deployment --stream --run-config "rizemind-network='base-sepolia'"
```

For backward compatibility, older commands that still pass `rizemind-network='testnet'` still resolve to the same Base Sepolia profile.

The Base Sepolia profile does not use the local `31337` factory artifact. It expects the Base Sepolia deployment artifact under `forge/broadcast/SwarmV1Factory.s.sol/84532/run-latest.json`.

### ARC Testnet

The ARC Testnet run still uses the same local Flower containers on your machine. The difference is that Rizemind writes its blockchain state to Arc Testnet instead of your local chain or Base Sepolia.

Current official Arc Testnet details:

- RPC URL: `https://rpc.testnet.arc.network`
- Chain ID: `5042002`
- Explorer: `https://testnet.arcscan.app`
- Faucet: `https://faucet.circle.com`
- Gas token: `USDC`

Important note for Arc: gas is paid in testnet USDC, not ETH.

Before the first Arc Testnet training run, deploy the Rizemind selector and swarm factory contracts to Arc Testnet so that Foundry generates the broadcast artifact expected by the blueprint:

```bash
cd forge

export PRIVATE_KEY=<YOUR_PRIVATE_KEY>
export SELECTOR_FACTORY_OWNER=$(cast wallet address --private-key "$PRIVATE_KEY")

forge script script/deployments/selectors/SelectorFactory.s.sol --rpc-url arc-testnet --private-key "$PRIVATE_KEY" --broadcast
forge script script/deployments/selectors/AlwaysSampled.s.sol --rpc-url arc-testnet --private-key "$PRIVATE_KEY" --broadcast
forge script script/deployments/selectors/RandomSampling.s.sol --rpc-url arc-testnet --private-key "$PRIVATE_KEY" --broadcast
forge script script/deployments/SwarmV1Factory.s.sol --rpc-url arc-testnet --private-key "$PRIVATE_KEY" --broadcast

cd ..
```

Those commands should create `forge/broadcast/SwarmV1Factory.s.sol/5042002/run-latest.json`, which the Arc Testnet profile uses directly.

Start the same Flower services:

```bash
docker compose -f docker/superlink.docker-compose.yaml -f docker/supernode.docker-compose.yaml up -d
```

Run the deployment against the Arc Testnet blockchain profile:

```bash
uv run flwr run . local-deployment --stream --run-config "rizemind-network='arc-testnet'"
```

The Arc Testnet profile does not use the local `31337` factory artifact. It expects the Arc Testnet deployment artifact under `forge/broadcast/SwarmV1Factory.s.sol/5042002/run-latest.json`.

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

To smoke test the Base Sepolia blockchain profile, append `rizemind-network='base-sepolia'` to the same command.

To smoke test the Arc Testnet blockchain profile, append `rizemind-network='arc-testnet'` to the same command.

## Exported artifacts

Each completed run writes artifacts under `artifacts/exports/...`, including:

- `final_model.json`
- `metrics_history.csv` (central global validation history used for best-model selection and early stopping)
- `rizemind_evaluate_history.csv` (decentralized coalition evaluation history used for Rizemind contribution accounting)
- `final_test_metrics.json`
- `run_summary.json`
- `rizemind_audit.json`
- `rizemind_contributions.csv`

The configured experiment names currently separate local-chain, Base Sepolia, and Arc Testnet runs:

- `rizemind_local_chain_stable`
- `rizemind_base_sepolia`
- `rizemind_arc_testnet`

## Tear down

```bash
docker compose -f docker/supernode.docker-compose.yaml -f docker/superlink.docker-compose.yaml down
docker compose -f docker/supernode.smoke.docker-compose.yaml -f docker/superlink.docker-compose.yaml down
docker network rm flwr-network
```
