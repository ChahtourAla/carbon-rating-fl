# carbon-fl-xgboost (Flower) - Carbon Credit Tier Ratings

This project turns a centralized XGBoost carbon-rating classifier into a federated learning (FL) system using Flower and the built-in FedXgbBagging strategy.

## Quickstart

### 1) Install
```bash
python -m venv .venv
.venv\Scripts\activate
pip install -e .
```

What each command does:
- `python -m venv .venv`: create a local virtual environment in the `.venv` folder.
- `.venv\Scripts\activate`: activate the virtual environment (Windows PowerShell). On macOS/Linux use `source .venv/bin/activate`.
- `pip install -e .`: install the project and its dependencies in editable mode.

### 2) Create client partitions + preprocessing artifacts
```bash
python scripts/make_partitions.py --csv data/projects_modeling_dataset.csv --test-size 0.2 --seed 42
```

What each command does:
- `python scripts/make_partitions.py`: run the partitioning/preprocessing script.
- `--csv data/projects_modeling_dataset.csv`: path to the raw dataset CSV.
- `--test-size 0.2`: hold out 20% of the data for the global test set.
- `--seed 42`: random seed for reproducible splits.

Creates:
- `data/global_train.csv` (train split for federated clients)
- `data/global_test.csv` (held-out test split for server evaluation)
- `data/preprocess.joblib` (fitted preprocessing pipeline)
- `data/label_mapping.json` (label-to-index mapping)

### 3) Run federated training (simulation)
```bash
flwr run .
```

What each command does:
- `flwr run .`: start a local Flower simulation using `pyproject.toml` for config.

### 4) Output
- `final_model.json` (aggregated global XGBoost model)

## Project flow (simple explanation, in run order)

### Step 1: Setup the environment
Files involved:
- `pyproject.toml`: lists dependencies and Flower configuration (server rounds, client count, XGBoost params).

What happens:
- You create a virtual environment and install the project so Python can find the package and its dependencies.

### Step 2: Prepare data and preprocessing
File involved:
- `scripts/make_partitions.py`: reads the raw CSV, removes rows without a target label, creates a label mapping, splits into train/test, fits preprocessing on the train split, and saves artifacts.

What it produces:
- `data/global_train.csv`: training split used to create client partitions.
- `data/global_test.csv`: test split used by the server for evaluation.
- `data/preprocess.joblib`: fitted preprocessing pipeline (impute, scale, one-hot encode).
- `data/label_mapping.json`: mapping from label names to numeric class IDs.

### Step 3: Run federated training (simulation)
Files involved:
- `carbon_fl_xgboost/server_app.py`: starts the server, coordinates rounds, evaluates the global model on `data/global_test.csv`, and saves `final_model.json` plus `artifacts/metrics_history.csv`.
- `carbon_fl_xgboost/client_app.py`: runs on each client partition, trains a local update, and returns the model update to the server.
- `carbon_fl_xgboost/task.py`: shared utilities for loading data partitions, applying preprocessing, and computing evaluation metrics.

What happens:
- Flower spins up a local simulation with multiple clients (see `pyproject.toml`), trains for several rounds, and aggregates updates into a global XGBoost model.
- Client partitions are created in memory by `carbon_fl_xgboost/task.py` using `IidPartitioner` on `data/global_train.csv` (no per-client CSV files are written).

### Step 4: (Optional) Plot metrics
File involved:
- `scripts/plot_metrics.py`: reads `artifacts/metrics_history.csv` and generates line plots in `artifacts/plots/`.

## Plot metrics (optional)
```bash
python scripts/plot_metrics.py
```

What each command does:
- `python scripts/plot_metrics.py`: read `artifacts/metrics_history.csv` and save plots to `artifacts/plots/`.

## Compare multiple runs (optional)
After each run, save the metrics CSV with a unique name (so it won't be overwritten).

Windows PowerShell:
```bash
copy artifacts\metrics_history.csv artifacts\metrics_rounds_28_epoch_8_nodes_5.csv
```

macOS/Linux:
```bash
cp artifacts/metrics_history.csv artifacts/metrics_rounds_28_epoch_8_nodes_5.csv
```

Then generate comparison plots:
```bash
python scripts/plot_metrics.py --glob "artifacts/metrics_*.csv" --compare
```

What each command does:
- The `copy`/`cp` command preserves the results from each run.
- `python scripts/plot_metrics.py --glob "artifacts/metrics_*.csv" --compare`: read all matching CSVs and save comparison plots to `artifacts/plots/` (files named `compare_*`).

## Configuration notes
- Federated simulation settings live in `pyproject.toml` under `[tool.flwr.federations.local-simulation]`.
- Training hyperparameters live in `pyproject.toml` under `[tool.flwr.app.config]`.
