# Local Network Guide: Flower + Rizemind + Anvil

This guide is the correct interpretation of your target:

- run the FL model on a local blockchain network
- use Foundry Anvil as the local EVM chain
- keep training on your machine
- add Rizemind as the blockchain coordination layer around Flower

## 1. What The Current Repo Can And Cannot Do

This repository already does:

- Flower-based federated training
- XGBoost local client training
- central validation on human-only data
- final test evaluation
- final model export to `final_model.json`

This repository does not currently do:

- connect to Anvil
- use Web3
- deploy or call smart contracts
- manage mnemonics or blockchain accounts
- use Rizemind

That means you are not one command away from Anvil deployment.
You first need an integration layer.

## 2. Correct Architecture

The right mental model is:

1. Flower still runs the FL workflow.
2. XGBoost still trains offchain on the machine.
3. Anvil provides the local blockchain network.
4. Rizemind provides the onchain coordination and verifiability layer.
5. Smart contracts do not train the model.
6. The blockchain records coordination, commitments, or accountability data around training.

So this is not "move the model onto chain".
It is "run FL locally and anchor coordination to a local blockchain".

## 3. External Requirements Confirmed

From the public Rizemind sources:

- the `rizemind` package currently requires `Python >= 3.12`
- the official Rizemind repository uses `uv`
- Rizemind integration tests require `Anvil`
- the public `rizemind-flower-blueprint` is a minimal example for integrating Rizemind with Flower

## 4. What I Confirmed On This Machine

Current state:

- repo venv Python: `3.10.8`
- separate Python available: `3.14.0`
- Docker installed
- `uv` missing
- `anvil` missing
- `forge` missing
- `cast` missing
- `rizemind` not installed
- `web3` not installed

So the main blockers are environment and dependency bring-up, not Flower itself.

## 5. Best Implementation Strategy

Do not try to force Rizemind into the current Python `3.10` venv.

Use this order:

1. Keep the existing `.venv` for the current repo.
2. Create a separate Python `3.14` environment for Rizemind integration.
3. Install Foundry so `anvil`, `forge`, and `cast` exist.
4. Install `uv`.
5. Install `rizemind`.
6. Start with the official Rizemind Flower blueprint shape.
7. Port this repository's Flower app into that shape.
8. Only then run against Anvil.

## 6. Preflight Check

Run this first:

```powershell
.\scripts\check_rizemind_local_network.ps1
```

That script prints the exact local readiness state for:

- Python
- Docker
- uv
- Anvil
- Foundry
- Rizemind
- web3

## 7. Local Network Bring-Up Sequence

### Step 1. Create a separate Rizemind venv

Use Python 3.14, not the current repo venv:

```powershell
& "C:\Users\AV11150\AppData\Local\Programs\Python\Python314\python.exe" -m venv .venv-rizemind
.\.venv-rizemind\Scripts\Activate.ps1
python -m pip install --upgrade pip
```

### Step 2. Install `uv`

Preferred:

```powershell
powershell -ExecutionPolicy ByPass -c "irm https://astral.sh/uv/install.ps1 | iex"
```

Fallback inside the venv:

```powershell
python -m pip install uv
```

### Step 3. Install Foundry

```powershell
powershell -ExecutionPolicy ByPass -c "irm https://foundry.paradigm.xyz | iex"
foundryup
```

Expected tools after install:

- `anvil`
- `forge`
- `cast`

### Step 4. Install Rizemind

The public package is:

```powershell
python -m pip install rizemind
```

If you want the editable source instead:

```powershell
git clone https://github.com/T-RIZE-Group/rizemind.git .deps\rizemind
cd .deps\rizemind
uv sync --all-groups
cd ..\..
```

### Step 5. Pull the official Flower blueprint for reference

```powershell
git clone https://github.com/T-RIZE-Group/rizemind-flower-blueprint.git .deps\rizemind-flower-blueprint
```

This is the safest reference point for how T-RIZE expects Flower + Rizemind to be wired.

## 8. Start The Local Blockchain

Once Foundry is installed:

```powershell
anvil --host 127.0.0.1 --port 8545 --chain-id 31337
```

This gives you a local chain at:

- RPC URL: `http://127.0.0.1:8545`
- Chain ID: `31337`

Keep this terminal open.

## 9. Generate A Rizemind Account

The public blueprint documents:

```powershell
uv run rzmnd account generate local_aggregator
```

That creates the mnemonic/account material Rizemind expects for local coordination.

## 10. Integration Approach For This Repo

There are two possible paths.

### Path A. Recommended

Use the public `rizemind-flower-blueprint` as the base and port this repo's FL logic into it.

Port these parts:

- this repo's data-building flow
- `carbon_fl_xgboost/client_app.py`
- `carbon_fl_xgboost/server_app.py`
- `carbon_fl_xgboost/task.py`
- the agency/CADT data options

This is safer because the blueprint already matches Rizemind's expected structure.

### Path B. In-place retrofit

Keep this repo as the base and add Rizemind/Web3 wiring directly into it.

That is more fragile because this repo currently has:

- no Web3 config
- no mnemonic config
- no Anvil contract flow
- no Rizemind dependency or CLI integration

## 11. What Needs To Change In This Repo

At minimum:

1. Add a Python `3.12+` integration environment.
2. Add `rizemind` and `web3` dependencies for that environment.
3. Add local chain configuration for Anvil.
4. Add account/mnemonic configuration.
5. Add contract deployment or contract attachment logic.
6. Add client/server hooks that commit round metadata or model-related attestations through Rizemind.
7. Keep model training offchain.

## 12. What You Can Already Run Today

What is runnable today:

- the FL model locally without blockchain
- smoke runs
- full local Flower runs

What is not runnable today:

- Flower + Rizemind + Anvil end-to-end

Because the repo does not yet contain the required integration code or dependencies.

## 13. Practical Next Step

Your next correct move is not `run_fl.ps1`.
It is this:

```powershell
.\scripts\check_rizemind_local_network.ps1
```

Then, after installing the missing prerequisites:

```powershell
anvil --host 127.0.0.1 --port 8545 --chain-id 31337
```

And after that, build the Rizemind-capable Python environment and port this repo into the blueprint structure.

## 14. Recommended Decision

If your goal is to get to a working local blockchain-backed FL demo fastest:

- do not retrofit this repo blind
- use the official `rizemind-flower-blueprint` as the integration template
- port this repo's carbon FL logic into it

That is the shortest defensible path to a real Anvil-backed local deployment.
