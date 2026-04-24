# carbon-fl-xgboost (Flower) - CADT-Aware Federated Learning

This repository trains a federated XGBoost classifier with Flower using the `FedXgbBagging` strategy.

The updated pipeline now matches the CADT-aware centralized workflow:

- training can use both human-rated agency data and CADT pseudo-labeled data
- validation is human-only
- final test is human-only
- agency mode can use:
  - `calyx`
  - `bezero`
  - `sylvera`
  - `cadt`
- CADT rows use reduced trust through row-level sample weights

## 1. Main idea

The repo has two stages:

1. **Build FL artifacts**
   - create train / validation / test files
   - create preprocessing objects
   - create label mappings
2. **Run federated learning**
   - clients train locally
   - server aggregates updates
   - server validates on human-only validation data
   - server tests once at the end on human-only test data

## 2. Modes

The repo keeps three FL modes:

- `iid`
- `dirichlet`
- `agency`

`agency` is now extended so it can include `cadt` as a dedicated client group.

## 3. Data policy

- CADT is used in training only
- validation is human-only
- test is human-only
- CADT rows get lower trust than human rows
- CADT rows also use domain-based weighting

## 4. Build artifacts

These scripts read the project-level CADT-aware tables from the sibling `Full_process` repo by default.

### Standard artifacts for `iid` and `dirichlet`

```powershell
& .\.venv\Scripts\python.exe .\scripts\make_partitions.py
```

Creates:

- `data/global_train.csv`
- `data/global_val.csv`
- `data/global_test.csv`
- `data/preprocess.joblib`
- `data/label_mapping.json`
- `data/split_summary.json`

### Agency artifacts for `agency`

```powershell
& .\.venv\Scripts\python.exe .\scripts\make_agency_partitions.py
```

Creates:

- `data/agency_global_train.csv`
- `data/agency_global_val.csv`
- `data/agency_global_test.csv`
- `data/agency_preprocess.joblib`
- `data/agency_label_mapping.json`
- `data/agency_client_manifest.csv`
- `data/agency_split_summary.json`

## 5. Run federated training

### Run agency mode with all sources including CADT

```powershell
& .\scripts\run_fl.ps1 -PartitionType agency -ActiveAgencies all -AgencyTestScope all
```

### Run agency mode with only human agencies

```powershell
& .\scripts\run_fl.ps1 -PartitionType agency -ActiveAgencies calyx,bezero,sylvera -AgencyTestScope all
```

### Run `iid`

```powershell
& .\scripts\run_fl.ps1 -PartitionType iid -NumSupernodes 2
```

### Run `dirichlet`

```powershell
& .\scripts\run_fl.ps1 -PartitionType dirichlet -PartitionAlpha 1.0 -NumSupernodes 2
```

## 6. Fair HPO across node counts

For fair comparison between `1 node`, `2 nodes`, and more, use a fixed saved trial plan.

### Generate one shared 50-trial plan for IID node-count comparison

```powershell
& .\.venv\Scripts\python.exe .\scripts\generate_trial_plan.py --trials 50 --seed 42 --partition-type iid --out .\artifacts\plans\iid_50_trials_seed42.json
```

This generator now uses a **space-filling** search design, so the 50 trials are spread across a much wider parameter space instead of clustering around very similar values.

If you want every trial to use the same FL round count, for example exactly `50` rounds, use:

```powershell
& .\.venv\Scripts\python.exe .\scripts\generate_trial_plan.py --trials 50 --seed 42 --partition-type iid --fixed-server-rounds 50 --out .\artifacts\plans\iid_50_trials_seed42_r50.json
```

### Run the same plan with 1 node

```powershell
& .\.venv\Scripts\python.exe .\scripts\run_trial_plan.py --plan .\artifacts\plans\iid_50_trials_seed42.json --num-supernodes 1 --out-dir .\artifacts\trial_plan_runs\iid_1_node
```

### Run the same plan with 2 nodes

```powershell
& .\.venv\Scripts\python.exe .\scripts\run_trial_plan.py --plan .\artifacts\plans\iid_50_trials_seed42.json --num-supernodes 2 --out-dir .\artifacts\trial_plan_runs\iid_2_nodes
```

The plan file is the same in both runs. That is the fair comparison rule.

### Important note for agency mode

`agency` mode with all sources (`calyx`, `bezero`, `sylvera`, `cadt`) needs at least `4` nodes because each source group is treated as its own client family.

## 7. Optional Optuna refinement

After you pick the best node count and mode, you can run a second-stage Optuna refinement:

```powershell
& .\.venv\Scripts\python.exe .\scripts\optuna_refine_fl.py --partition-type agency --active-agencies all --num-supernodes 2 --trials 20 --out-dir .\artifacts\optuna_refine\agency_all_2_nodes
```

## 8. Validation and test outputs

The server now saves:

- `artifacts/metrics_history.csv`
  - validation metrics by round
- `artifacts/final_test_metrics.json`
  - final human-only test metrics
- `artifacts/run_summary.json`
  - basic summary of the run

## 9. Starting XGBoost parameters

The FL defaults now start from the best CADT-required centralized XGBoost configuration:

- `eta = 0.023475384196308638`
- `max_depth = 7`
- `subsample = 0.8071995413729056`
- `colsample_bytree = 0.6769429684400776`
- `min_child_weight = 3`
- `gamma = 0.32244257450800884`
- `reg_alpha = 0.996913528597045`
- `reg_lambda = 1.5173740912703604`
- `max_delta_step = 2`
- `tree_method = hist`
- `objective = multi:softprob`
- `num_class = 3`

## 10. Final recommended FL starting point

Use:

- partition mode: `agency`
- active agencies: `all`
- CADT included as a dedicated source
- human-only validation
- human-only final test
- fixed 50-trial comparison plan across node counts

This is the cleanest way to compare whether CADT helps the federated model.
