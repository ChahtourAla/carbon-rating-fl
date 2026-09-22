# Federated Carbon Credit Rating via XGBoost

This directory contains the maintained research implementation used for the
version-5 experiments. Historical trial-plan, centralized CADT-labeling, and
pre-v5 plotting programs have been removed.

Repository-wide scientific policies and provenance are documented in
[`../docs`](../docs). Versioned configuration files are stored in
[`../configs`](../configs), approved derived datasets in
[`../derived_data`](../derived_data), and preprocessing/manifest artifacts in
[`../metadata`](../metadata).

## Scientific task

The model predicts harmonized agency-derived rating tiers from project
metadata. It does not directly measure environmental integrity, additionality,
permanence, or leakage.

The maintained workflow compares:

- centralized Logistic Regression, Random Forest, LightGBM, CatBoost, and
  XGBoost;
- agency-local XGBoost for Calyx, BeZero, and Sylvera;
- human-only agency federation;
- controlled three-client IID and Dirichlet federation;
- FedXgbBagging and FedXgbCyclic behavior;
- federated-teacher CADT pseudo-labeling and reliability-aware CADT training.

Human validation is used for model selection. The locked human-only final test
set is available only through the explicit frozen-configuration evaluation
gate. CADT is never allowed into human validation or test data.

## Maintained v5 configuration

The main configuration is:

```text
../configs/experiment_execution_v5.json
```

It uses seeds `42`, `123`, `2026`, `777`, and `1001`. Supporting files retain
their original versioned filenames when v5 depends on them. A filename ending
in `v2` or `v3` therefore does not mean that it is obsolete.

The retained v5 output is:

```text
artifacts/experiments_v5/complete_v5_20260922_155643/
```

Experiment outputs are immutable. Always create a new run directory; never
overwrite this retained run.

## Environment

From this directory in PowerShell:

```powershell
.\.venv\Scripts\Activate.ps1
python -m pip install -e . "flwr[simulation]"
```

Optional centralized baselines also require the `baselines` dependency group.

## Maintained experiment entry points

The current workflow is composed of small, explicit commands:

- `scripts/run_experiment_v2.py` — centralized and federated execution using
  an explicitly supplied v5 configuration;
- `scripts/run_local_xgboost_selection.py` — three agency-local XGBoost
  baselines;
- `scripts/prepare_scenario_a.py` — leakage-safe human-only agency bundles;
- `scripts/run_federated_search_v3.py` — validation-only federated candidate
  selection;
- `scripts/generate_federated_cadt_predictions.py` — frozen federated-teacher
  CADT predictions;
- `scripts/prepare_cadt_ablation.py` — declared CADT ablations;
- `scripts/run_cadt_threshold_candidates_v2.py` — resume-safe threshold
  candidate execution;
- `scripts/select_cadt_thresholds_v2.py` — validation-only threshold selection;
- `scripts/run_final_cadt_method_v2.py` — frozen final CADT policy execution;
- `scripts/generate_paper_reports_v5.py` — complete validation tables and
  figures for the v5 run.

Always pass the v5 execution configuration explicitly where the command
supports `--config` or `--execution-config`:

```powershell
$Config = "..\configs\experiment_execution_v5.json"
```

The numeric suffix of an entry-point filename is retained for compatibility;
the resolved execution configuration determines the experiment version.

## Data and protocol preparation

The maintained preparation and audit scripts include dataset manifests, label
harmonization, deterministic project matching, conflict handling, human-only
dataset construction, project-group splitting, split-integrity checks,
real/controlled partitions, train-only preprocessing, leakage detection, and
feature/protocol reports.

These commands use approved files under `../configs`. They refuse unsafe
overwrites and fail on leakage, split contamination, invalid labels, or broken
provenance.

## Result reports

To rebuild the v5 paper report without retraining models:

```powershell
$RunRoot = "artifacts/experiments_v5/complete_v5_20260922_155643"
python scripts\generate_paper_reports_v5.py `
    --run-root $RunRoot `
    --output-dir "$RunRoot/paper_report_v5"
```

The report contains structured CSV/Markdown tables and plots for global and
per-tier metrics, confusion matrices, centralized/local/federated comparisons,
IID/non-IID behavior, strategy comparisons, CADT ablations, CADT label
distributions, seed variation, and learning curves.

## Tests

```powershell
python -m pytest
python -m compileall carbon_fl_xgboost scripts tests
```

The suite covers label harmonization, matching, splitting, leakage protection,
preprocessing isolation, evaluation, partitioning, federated aggregation, CADT
reliability, sample weighting, frozen selection, and result schemas.

## Flower and blockchain integration

The Flower application and blockchain integration are intentionally preserved:

- `carbon_fl_xgboost/client_app.py`
- `carbon_fl_xgboost/server_app.py`
- `carbon_fl_xgboost/task.py`
- `carbon_fl_xgboost/multiclass_fedxgb_bagging.py`
- `carbon_fl_xgboost/cadt_fl_data.py`
- `scripts/run_fl.ps1`
- `scripts/run_fl_cli.py`
- `scripts/make_partitions.py`
- `scripts/make_agency_partitions.py`
- `scripts/bootstrap_rizemind_env.ps1`
- `scripts/check_rizemind_local_network.ps1`
- `scripts/generate_arc_testnet_report.py`
- `scripts/plot_rizemind_base_sepolia_epoch_sweep.py`
- `scripts/redesign_arc_report.py`
- `rizemind-carbon-blueprint/`

The deterministic v5 experiment runner reproduces configured bagging and cyclic
training behavior in one process. The separate Flower application files remain
available for actual Flower server/client or simulation execution.

## Repository safety

- Never fit on validation/test records or fit preprocessing on validation,
  test, or CADT.
- Never use the final test set for tuning or selection.
- Never allow identifiers, targets, sources, weights, reliability values, or
  evaluation-control fields into predictive features.
- Never introduce legacy CADT labels into the federated-teacher pipeline.
- Never overwrite historical experiment outputs.
