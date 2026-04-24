# carbon-fl-xgboost (Flower) - CADT-Aware Federated Learning

This repository trains a federated XGBoost classifier with Flower for carbon credit tier prediction.

It is the FL version of the CADT-aware centralized pipeline. The main idea is:

- train with human-rated agency data and, when needed, CADT pseudo-labeled data
- keep validation human-only
- keep final test human-only
- compare FL settings fairly with fixed saved trial plans
- support direct agency-mode experiments and CADT-lite experiments

## 1. What This Repo Does

This repo has two main stages:

1. Build FL-ready data artifacts
2. Run federated XGBoost training

The repo supports three FL modes:

- `iid`
- `dirichlet`
- `agency`

The `agency` mode supports these source groups:

- `calyx`
- `bezero`
- `sylvera`
- `cadt`

## 2. Data Policy

The current version follows these rules:

- CADT is used for training only
- validation is human-only
- final test is human-only
- CADT rows get lower trust than human rows
- CADT rows are weighted by domain similarity
- CADT rows also get a reliability score
- CADT participation can be reduced per trial

This is important because the goal is not to test on CADT. The goal is to see whether CADT can help the model learn better while evaluation stays on human-rated data only.

## 3. How The Pipeline Works

At a high level, the pipeline works like this:

1. Read the cleaned project-level tables from the sibling `Full_process` repository.
2. Split the human-rated projects into train, validation, and test.
3. Keep validation and test human-only.
4. Add CADT rows only to training.
5. Build FL artifacts for either:
   - standard mode (`iid`, `dirichlet`)
   - agency mode (`agency`)
6. Run Flower with XGBoost clients and a custom multiclass aggregation strategy.
7. Save validation history, final human-only test metrics, and run summaries.
8. For fair HPO, generate one fixed trial plan and replay the same exact 50 trials across different node counts.

## 4. Main Code Files

These are the most important files in the current version:

- [pyproject.toml](pyproject.toml)
  - Flower app registration and default FL/XGBoost config
- [carbon_fl_xgboost/server_app.py](carbon_fl_xgboost/server_app.py)
  - server logic, human-only validation, final human-only test, output saving
- [carbon_fl_xgboost/client_app.py](carbon_fl_xgboost/client_app.py)
  - local client training and client-side evaluation
- [carbon_fl_xgboost/task.py](carbon_fl_xgboost/task.py)
  - data loading, partitioning, DMatrix creation, evaluation helpers
- [carbon_fl_xgboost/cadt_fl_data.py](carbon_fl_xgboost/cadt_fl_data.py)
  - CADT-aware preprocessing, weighting, reliability scoring, artifact building
- [carbon_fl_xgboost/multiclass_fedxgb_bagging.py](carbon_fl_xgboost/multiclass_fedxgb_bagging.py)
  - custom multiclass FL aggregation strategy
- [scripts/make_partitions.py](scripts/make_partitions.py)
  - builds standard artifacts for `iid` and `dirichlet`
- [scripts/make_agency_partitions.py](scripts/make_agency_partitions.py)
  - builds agency-mode artifacts
- [scripts/generate_trial_plan.py](scripts/generate_trial_plan.py)
  - creates fixed saved trial plans
- [scripts/run_trial_plan.py](scripts/run_trial_plan.py)
  - runs a saved plan and writes full summaries
- [scripts/run_fl.ps1](scripts/run_fl.ps1)
  - simple PowerShell launcher for direct FL runs
- [scripts/run_fl_cli.py](scripts/run_fl_cli.py)
  - structured CLI wrapper used by `run_fl.ps1`
- [scripts/optuna_refine_fl.py](scripts/optuna_refine_fl.py)
  - optional second-stage Optuna search

## 5. Required Input Data

By default, this repo expects the sibling folder:

```text
..\Full_process
```

Inside that folder, it expects these files:

- `step2_project_level_final.csv`
- `step2_project_level_final_with_cadt_v1.csv`

These defaults are defined in [cadt_fl_data.py](carbon_fl_xgboost/cadt_fl_data.py).

If your files are somewhere else, you can override them with command-line arguments when building artifacts.

## 6. Environment Setup

Run these commands from the repo root:

```powershell
cd C:\Users\AV11150\Desktop\RESEARCH\DATA\carbon_fl_xgboost_app

python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -e . "flwr[simulation]"
```

## 7. Build The Data Artifacts

### Standard artifacts for `iid` and `dirichlet`

```powershell
.\.venv\Scripts\python.exe .\scripts\make_partitions.py
```

This creates:

- `data/global_train.csv`
- `data/global_val.csv`
- `data/global_test.csv`
- `data/preprocess.joblib`
- `data/label_mapping.json`
- `data/split_summary.json`

### Agency artifacts for `agency`

```powershell
.\.venv\Scripts\python.exe .\scripts\make_agency_partitions.py
```

This creates:

- `data/agency_global_train.csv`
- `data/agency_global_val.csv`
- `data/agency_global_test.csv`
- `data/agency_preprocess.joblib`
- `data/agency_label_mapping.json`
- `data/agency_client_manifest.csv`
- `data/agency_split_summary.json`

### Build artifacts with custom source files

Example:

```powershell
.\.venv\Scripts\python.exe .\scripts\make_agency_partitions.py --human-project-csv "C:\path\to\step2_project_level_final.csv" --augmented-project-csv "C:\path\to\step2_project_level_final_with_cadt_v1.csv"
```

## 8. Run Federated Training Directly

These commands run Flower directly, without using the fixed trial-plan system.

### Run agency mode with all sources including CADT

```powershell
.\scripts\run_fl.ps1 -PartitionType agency -ActiveAgencies all -AgencyTestScope all
```

### Run agency mode with human agencies only

```powershell
.\scripts\run_fl.ps1 -PartitionType agency -ActiveAgencies calyx,bezero,sylvera -AgencyTestScope all
```

### Run IID mode

```powershell
.\scripts\run_fl.ps1 -PartitionType iid -NumSupernodes 2
```

### Run Dirichlet mode

```powershell
.\scripts\run_fl.ps1 -PartitionType dirichlet -PartitionAlpha 1.0 -NumSupernodes 2
```

### Direct-run outputs

A direct FL run writes:

- `final_model.json`
- `artifacts/metrics_history.csv`
- `artifacts/final_test_metrics.json`
- `artifacts/run_summary.json`

Meaning:

- `metrics_history.csv`: validation metrics by round
- `final_test_metrics.json`: final human-only test result
- `run_summary.json`: summary of the full run
- `final_model.json`: final saved XGBoost model

## 9. Run Fixed Trial Plans

This is the main workflow for fair comparison.

The idea is simple:

- first create one fixed saved plan
- then run that exact same plan on different node counts
- this makes the comparison fair, because the trial configurations do not change

### Generate a shared IID 50-trial plan

```powershell
.\.venv\Scripts\python.exe .\scripts\generate_trial_plan.py --trials 50 --seed 42 --partition-type iid --fixed-server-rounds 50 --out .\artifacts\plans\iid_50_trials_seed42_r50.json
```

### Run the same IID plan with 1 node

```powershell
.\.venv\Scripts\python.exe .\scripts\run_trial_plan.py --plan .\artifacts\plans\iid_50_trials_seed42_r50.json --num-supernodes 1 --out-dir .\artifacts\trial_plan_runs\iid_1_node_r50
```

### Run the same IID plan with 2 nodes

```powershell
.\.venv\Scripts\python.exe .\scripts\run_trial_plan.py --plan .\artifacts\plans\iid_50_trials_seed42_r50.json --num-supernodes 2 --out-dir .\artifacts\trial_plan_runs\iid_2_nodes_r50
```

### Generate a shared Dirichlet 50-trial plan

```powershell
.\.venv\Scripts\python.exe .\scripts\generate_trial_plan.py --trials 50 --seed 42 --partition-type dirichlet --partition-alpha 1.0 --fixed-server-rounds 50 --out .\artifacts\plans\dirichlet_a1_50_trials_seed42_r50.json
```

### Run the same Dirichlet plan with 4 nodes

```powershell
.\.venv\Scripts\python.exe .\scripts\run_trial_plan.py --plan .\artifacts\plans\dirichlet_a1_50_trials_seed42_r50.json --num-supernodes 4 --out-dir .\artifacts\trial_plan_runs\dirichlet_a1_4_nodes_r50
```

### Important rule

For fair node-count comparison, always reuse the same plan file across node counts.

## 10. CADT-Lite Agency Search

CADT-lite is the current CADT-aware search mode used to control how much CADT influences training.

It can search these data controls:

- `data.min-domain-score`
- `data.cadt-weight`
- `data.max-cadt-rows`
- `data.cadt-class-balance`
- `data.domain-weight-floor`
- `data.cadt-participation-rate`

### CADT reliability scoring

Each CADT row gets a `cadt_reliability_score` between `0.05` and `1.0`.

The score uses:

- domain similarity
- metadata completeness
- registry quality
- methodology quality
- start-date quality

The score is then multiplied into the CADT row sample weight.

The reliability summary is saved in:

- `data/split_summary.json`
- `data/agency_split_summary.json`

### Broad CADT-lite 50-trial plan

```powershell
.\.venv\Scripts\python.exe .\scripts\generate_trial_plan.py --trials 50 --seed 42 --partition-type agency --active-agencies calyx,bezero,sylvera,cadt --agency-test-scope all --fixed-server-rounds 50 --cadt-lite-search --out .\artifacts\plans\agency_all_human_cadt_lite_reliability_participation_v1_50_trials_seed42_r50.json
```

### Run the broad CADT-lite plan

```powershell
.\.venv\Scripts\python.exe .\scripts\run_trial_plan.py --plan .\artifacts\plans\agency_all_human_cadt_lite_reliability_participation_v1_50_trials_seed42_r50.json --num-supernodes 4 --out-dir .\artifacts\trial_plan_runs\agency_all_human_cadt_lite_reliability_participation_v1_4_nodes_seed42_r50
```

### Agency mode node rule

If you run:

```text
active-agencies = all
```

then you need at least `4` nodes because the active source groups are:

- `calyx`
- `bezero`
- `sylvera`
- `cadt`

## 11. Second-Stage CADT-Lite Refinement

After the broad CADT-lite run finishes, take its `best_run.json` and generate a narrower refinement plan.

### Generate the refinement plan

```powershell
.\.venv\Scripts\python.exe .\scripts\generate_trial_plan.py --trials 50 --seed 123 --partition-type agency --active-agencies calyx,bezero,sylvera,cadt --agency-test-scope all --fixed-server-rounds 50 --cadt-lite-refine-from .\artifacts\trial_plan_runs\agency_all_human_cadt_lite_reliability_participation_v1_4_nodes_seed42_r50\best_run.json --out .\artifacts\plans\agency_all_human_cadt_lite_reliability_participation_refine_v1_50_trials_seed123_r50.json
```

### Run the refinement plan

```powershell
.\.venv\Scripts\python.exe .\scripts\run_trial_plan.py --plan .\artifacts\plans\agency_all_human_cadt_lite_reliability_participation_refine_v1_50_trials_seed123_r50.json --num-supernodes 4 --out-dir .\artifacts\trial_plan_runs\agency_all_human_cadt_lite_reliability_participation_refine_v1_4_nodes_seed123_r50
```

## 12. Optional Optuna Refinement

This is a separate optional search path.

Example:

```powershell
.\.venv\Scripts\python.exe .\scripts\optuna_refine_fl.py --partition-type agency --active-agencies all --num-supernodes 4 --trials 20 --out-dir .\artifacts\optuna_refine\agency_all_4_nodes
```

This writes:

- `artifacts/optuna_refine/agency_all_4_nodes/best_run.json`

## 13. What `run_trial_plan.py` Generates

When you run a saved plan, results are written to the folder you pass with `--out-dir`.

Example:

```text
artifacts/trial_plan_runs/agency_all_human_cadt_lite_reliability_participation_v1_4_nodes_seed42_r50
```

Inside that folder you get:

- `summary.csv`
  - one summary row per trial
- `best_run.json`
  - the best trial from that run
- `report.md`
  - short human-readable summary
- `trial_0001/`, `trial_0002/`, ...
  - one folder per trial

Inside each `trial_xxxx` folder you can get:

- `artifact_rebuild_stdout.txt`
- `artifact_rebuild_stderr.txt`
- `run_stdout.txt`
- `run_stderr.txt`
- `metrics_history.csv`
- `final_test_metrics.json`
- `run_summary.json`
- `runner_exception.txt` if the trial crashed

## 14. Main Output Paths

### Data artifacts

- `data/global_train.csv`
- `data/global_val.csv`
- `data/global_test.csv`
- `data/preprocess.joblib`
- `data/label_mapping.json`
- `data/split_summary.json`
- `data/agency_global_train.csv`
- `data/agency_global_val.csv`
- `data/agency_global_test.csv`
- `data/agency_preprocess.joblib`
- `data/agency_label_mapping.json`
- `data/agency_client_manifest.csv`
- `data/agency_split_summary.json`

### Direct-run outputs

- `final_model.json`
- `artifacts/metrics_history.csv`
- `artifacts/final_test_metrics.json`
- `artifacts/run_summary.json`

### Fixed-plan outputs

- `artifacts/plans/*.json`
- `artifacts/trial_plan_runs/<run_name>/summary.csv`
- `artifacts/trial_plan_runs/<run_name>/best_run.json`
- `artifacts/trial_plan_runs/<run_name>/report.md`
- `artifacts/trial_plan_runs/<run_name>/trial_xxxx/...`

## 15. Analysis Workflow And Analysis Outputs

After you finish one or more fixed-plan runs, use the analysis scripts in `scripts/` to build reusable tables, generate plots, and review the final Markdown report.

The current analysis workflow uses these scripts:

- [scripts/analyze_trial_plan_runs.py](scripts/analyze_trial_plan_runs.py)
  - scans `artifacts/trial_plan_runs/` and builds reusable summary tables
- [scripts/build_comparison_tables.py](scripts/build_comparison_tables.py)
  - builds the main comparison tables for IID, Dirichlet, agency, CADT ablation, and final recommendations
- [scripts/plot_analysis_v1.py](scripts/plot_analysis_v1.py)
  - generates the core performance plots
- [scripts/plot_cadt_diagnostics_v1.py](scripts/plot_cadt_diagnostics_v1.py)
  - generates deeper CADT-lite diagnostic plots and the CADT parameter analysis CSV
- [scripts/plot_learning_curves_v1.py](scripts/plot_learning_curves_v1.py)
  - generates round-by-round learning-curve plots for the representative best runs

### Run the analysis workflow

Run these commands from the repo root after your fixed-plan runs are available in `artifacts/trial_plan_runs/`:

```powershell
.\.venv\Scripts\python.exe .\scripts\analyze_trial_plan_runs.py
.\.venv\Scripts\python.exe .\scripts\build_comparison_tables.py
.\.venv\Scripts\python.exe .\scripts\plot_analysis_v1.py
.\.venv\Scripts\python.exe .\scripts\plot_cadt_diagnostics_v1.py
.\.venv\Scripts\python.exe .\scripts\plot_learning_curves_v1.py
```

### Main generated analysis tables

These files are written into `artifacts/analysis_v1/`:

- `artifacts/analysis_v1/combined_trial_runs.csv`
- `artifacts/analysis_v1/best_runs_summary.csv`
- `artifacts/analysis_v1/table_iid_node_comparison.csv`
- `artifacts/analysis_v1/table_dirichlet_node_comparison.csv`
- `artifacts/analysis_v1/table_agency_scenarios.csv`
- `artifacts/analysis_v1/table_cadt_ablation.csv`
- `artifacts/analysis_v1/table_final_recommended_runs.csv`
- `artifacts/analysis_v1/learning_curve_index.csv`
- `artifacts/analysis_v1/cadt_parameter_diagnostics.csv`

### Main generated analysis plots

Core comparison plots are written into:

- `artifacts/analysis_v1/plots/`

That folder includes files such as:

- `artifacts/analysis_v1/plots/iid_node_count_vs_best_validation_f1_macro.png`
- `artifacts/analysis_v1/plots/iid_node_count_vs_final_test_f1_macro.png`
- `artifacts/analysis_v1/plots/iid_node_count_vs_validation_test_gap_f1_macro.png`
- `artifacts/analysis_v1/plots/dirichlet_node_count_vs_best_validation_f1_macro.png`
- `artifacts/analysis_v1/plots/dirichlet_node_count_vs_final_test_f1_macro.png`
- `artifacts/analysis_v1/plots/dirichlet_node_count_vs_validation_test_gap_f1_macro.png`
- `artifacts/analysis_v1/plots/trial_distribution_by_family.png`
- `artifacts/analysis_v1/plots/validation_vs_test_f1_macro_scatter.png`
- `artifacts/analysis_v1/plots/agency_scenario_comparison.png`
- `artifacts/analysis_v1/plots/cadt_ablation_comparison.png`

CADT diagnostic plots are written into:

- `artifacts/analysis_v1/plots/cadt_diagnostics/`

Learning-curve plots are written into:

- `artifacts/analysis_v1/plots/learning_curves/`

### Analysis explanations and final report

The current analysis also writes Markdown explanation files:

- `artifacts/analysis_v1/tables_explained.md`
- `artifacts/analysis_v1/cadt_diagnostics_explained.md`

The final professional analysis report is saved at:

- `artifacts/analysis_v1/final_analysis_report.md`

This report explains:

- what the repo does
- what IID, Dirichlet, and agency modes mean
- why fixed trial plans are used
- why validation and test are human-only
- what CADT-lite means
- what was compared
- which plots and tables were generated
- what the main findings are
- what the recommended final FL setup is

## 16. Current Default FL / XGBoost Configuration

The current defaults in [pyproject.toml](pyproject.toml) start from:

- partition mode: `agency`
- active agencies: `all`
- validation scope: `all`
- client valid fraction: `0.0`
- objective: `multi:softprob`
- num class: `3`
- tree method: `hist`

Current XGBoost starting parameters:

- `eta = 0.023475384196308638`
- `max_depth = 7`
- `subsample = 0.8071995413729056`
- `colsample_bytree = 0.6769429684400776`
- `min_child_weight = 3`
- `gamma = 0.32244257450800884`
- `reg_alpha = 0.996913528597045`
- `reg_lambda = 1.5173740912703604`
- `max_delta_step = 2`

## 17. Recommended Way To Use This Repo

If you want to use the current repo exactly as intended, follow this order:

1. Build data artifacts.
2. Generate a fixed saved trial plan.
3. Run that plan for the node count you want.
4. Compare results using `summary.csv`, `best_run.json`, and `report.md`.
5. If needed, run the CADT-lite refinement stage.

For the current CADT-aware version, the most important workflow is:

- build agency artifacts
- generate CADT-lite plan
- run CADT-lite plan
- inspect `artifacts/trial_plan_runs/.../summary.csv`
- inspect `best_run.json`
- run refinement if needed

This is the cleanest way to evaluate whether CADT helps the federated model while keeping validation and final test human-only.
