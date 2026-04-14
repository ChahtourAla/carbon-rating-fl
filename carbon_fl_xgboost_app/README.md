# carbon-fl-xgboost (Flower) - Carbon Credit Tier Ratings

This project trains a federated XGBoost classifier with Flower using the `FedXgbBagging` strategy.

It now supports three partition modes:

- `iid`: balanced random client splits
- `dirichlet`: synthetic non-IID client splits
- `agency`: clients mapped to real source agencies (`calyx`, `bezero`, `sylvera`)

## 1. Setup

```powershell
python -m venv .venv
.\.venv\Scripts\activate
pip install -e .
```

## 2. Prepare data artifacts

### Standard artifacts for `iid` and `dirichlet`

This creates the standard FL train/test files and preprocessing artifacts:

```powershell
& .\.venv\Scripts\python.exe .\scripts\make_partitions.py --csv .\data\step3_features_tree.csv --test-size 0.2 --seed 42
```

Creates:

- `data/global_train.csv`
- `data/global_test.csv`
- `data/preprocess.joblib`
- `data/label_mapping.json`

### Agency artifacts for `agency`

This creates a separate artifact set for agency-mode FL. It splits by `project_key_primary` first, then duplicates multi-agency projects into each listed agency.

```powershell
& .\.venv\Scripts\python.exe .\scripts\make_agency_partitions.py --csv .\data\step3_features_tree.csv --test-size 0.2 --seed 42
```

Creates:

- `data/agency_global_train.csv`
- `data/agency_global_test.csv`
- `data/agency_preprocess.joblib`
- `data/agency_label_mapping.json`
- `data/agency_client_manifest.csv`

## 3. Run federated training

On Windows, use the wrapper script:

```powershell
& .\scripts\run_fl.ps1
```

### Run `iid`

```powershell
& .\scripts\run_fl.ps1 --run-config 'partition-type="iid"'
```

### Run `dirichlet` non-IID

Example with `alpha=1.0`:

```powershell
& .\scripts\run_fl.ps1 --run-config 'partition-type="dirichlet"' --run-config 'partition-alpha=1.0'
```

Example with stronger non-IID:

```powershell
& .\scripts\run_fl.ps1 --run-config 'partition-type="dirichlet"' --run-config 'partition-alpha=0.5'
```

### Run `agency`

Valid agency names in the current data:

- `calyx`
- `bezero`
- `sylvera`

Run with all agencies:

```powershell
& .\scripts\run_fl.ps1 --run-config 'partition-type="agency"' --run-config 'active-agencies="all"'
```

Run with one specific agency:

```powershell
& .\scripts\run_fl.ps1 --run-config 'partition-type="agency"' --run-config 'active-agencies="calyx"'
```

Run with two agencies:

```powershell
& .\scripts\run_fl.ps1 --run-config 'partition-type="agency"' --run-config 'active-agencies="calyx,sylvera"'
```

### Control total number of Flower nodes

Example with `5` total nodes:

```powershell
& .\scripts\run_fl.ps1 --federation-config 'options.num-supernodes=5' --run-config 'partition-type="agency"' --run-config 'active-agencies="all"'
```

## 4. Run FL hyperparameter search (Auto HPO)

Main script:

```powershell
& .\.venv\Scripts\python.exe .\scripts\auto_hpo_fl.py --trials 30
```

By default:

- `iid` ranks by `final_accuracy`
- `dirichlet` ranks by `final_f1_macro`
- `agency` ranks by `final_f1_macro`

### HPO for `iid`

```powershell
& .\.venv\Scripts\python.exe .\scripts\auto_hpo_fl.py --trials 30 --partition-type iid
```

### HPO for `dirichlet`

```powershell
& .\.venv\Scripts\python.exe .\scripts\auto_hpo_fl.py --trials 30 --partition-type dirichlet --partition-alpha 1.0
```

### HPO for `agency`

All agencies:

```powershell
& .\.venv\Scripts\python.exe .\scripts\auto_hpo_fl.py --trials 30 --partition-type agency --active-agencies all
```

One agency:

```powershell
& .\.venv\Scripts\python.exe .\scripts\auto_hpo_fl.py --trials 30 --partition-type agency --active-agencies calyx
```

Two agencies:

```powershell
& .\.venv\Scripts\python.exe .\scripts\auto_hpo_fl.py --trials 30 --partition-type agency --active-agencies calyx,sylvera
```

Recommended when comparing different cases: save each search in its own output folder.

Example:

```powershell
& .\.venv\Scripts\python.exe .\scripts\auto_hpo_fl.py --trials 30 --partition-type agency --active-agencies calyx,sylvera --out-dir .\artifacts\auto_hpo\calyx_sylvera_AGENCY
```

## 5. Plot results

### Plot one run

```powershell
& .\.venv\Scripts\python.exe .\scripts\plot_metrics.py --csv .\artifacts\metrics_history.csv
```

### Plot top-k HPO trials by client group

Example:

```powershell
& .\.venv\Scripts\python.exe .\scripts\plot_metrics.py --glob 'artifacts/auto_hpo/*/trial_*/metrics_history.csv' --per-run --compare --top-k 3 --top-metric final_f1_macro --out-dir artifacts/auto_hpo/plots_top3
```

### Plot top-k agency HPO trials only

Example:

```powershell
& .\.venv\Scripts\python.exe .\scripts\plot_metrics.py --glob 'artifacts/auto_hpo/*AGENCY/trial_*/metrics_history.csv' --per-run --compare --top-k 3 --top-metric final_f1_macro --out-dir artifacts/auto_hpo/plots_top3_AGENCY
```

## 6. Main files

Core FL app:

- `carbon_fl_xgboost/client_app.py`
- `carbon_fl_xgboost/server_app.py`
- `carbon_fl_xgboost/task.py`

Data preparation:

- `scripts/make_partitions.py`
- `scripts/make_agency_partitions.py`

Automation and analysis:

- `scripts/auto_hpo_fl.py`
- `scripts/plot_metrics.py`
- `scripts/summarize_fl_runs.py`
- `scripts/run_fl.ps1`

## 7. Important notes

- `iid` and `dirichlet` use the standard artifacts under `data/global_*`.
- `agency` uses a separate artifact family under `data/agency_*`.
- `agency` mode keeps multi-agency projects by duplicating them into each listed agency after a project-level split.
- `FedXgbBagging` is the FL strategy used by the server. This project does not use `FedAvg`.
- Current runtime defaults live in `pyproject.toml`.

## 8. Main output files

Single run outputs:

- `final_model.json`
- `artifacts/metrics_history.csv`

HPO outputs:

- `artifacts/auto_hpo/.../trial_xxxx/metrics_history.csv`
- `artifacts/auto_hpo/.../hpo_log.json`
- `artifacts/auto_hpo/.../best_run.json`
