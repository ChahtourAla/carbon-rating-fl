# Diagnostic experiments: Windows PowerShell run guide

This suite adds exploratory follow-up analyses to the existing study. It does not change the paper or overwrite the reference experiment. The old test pool has already been examined: new test results are follow-up evidence, not a new untouched confirmation set.

The commands below run from `carbon_fl_xgboost_app`. The wrapper resolves its own paths, checks Python exit codes, stops on failures, and saves transcripts. No administrator terminal is needed. Do not run simultaneous stages against the same run name.

## 1. Open the project and check Python

```powershell
Set-Location 'C:\Users\AV11150\Desktop\RESEARCH\DATA\carbon_fl_xgboost_app'
$ErrorActionPreference = 'Stop'
Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass
$Python = Join-Path (Get-Location) '.venv\Scripts\python.exe'
if (-not (Test-Path -LiteralPath $Python)) { throw 'The existing project .venv is missing; see setup below.' }
& $Python --version
if ($LASTEXITCODE -ne 0) { throw 'Python check failed' }
& $Python -c "import xgboost, pandas, numpy, scipy, sklearn, joblib, matplotlib, flwr, pytest, tabulate; print('Required imports OK')"
if ($LASTEXITCODE -ne 0) { throw 'Dependency check failed; see setup below.' }
```

Using the environment's executable directly avoids activation problems. The execution-policy change lasts only for this terminal session. If your organization enforces a policy that blocks scripts, invoke the Python entry point directly; do not change organizational policy.

Only if the environment is missing, create it using the same Python major/minor version as the original environment (Python 3.10 in this workspace):

```powershell
py -3.10 -m venv .venv
if ($LASTEXITCODE -ne 0) { throw 'Environment creation failed' }
$Python = Join-Path (Get-Location) '.venv\Scripts\python.exe'
& $Python -m pip install -e '.[baselines]' pytest
if ($LASTEXITCODE -ne 0) { throw 'Dependency installation failed' }
```

If the existing environment only lacks dependencies, run the install command without recreating it. Do not upgrade a working reference-model environment unnecessarily. Frozen joblib models require compatible library versions. The run manifest records the current environment; it is not a historical training lockfile. The suite adds no new runtime package beyond the project's declared dependencies.

## 2. Check tests and run the small smoke suite

```powershell
& $Python -m pytest tests/test_diagnostics.py -q
if ($LASTEXITCODE -ne 0) { throw 'Diagnostic tests failed' }
$SmokeRun = 'diag_smoke_' + (Get-Date -Format 'yyyyMMdd_HHmmss')
& .\scripts\run_diagnostics.ps1 -Stage smoke -RunName $SmokeRun
```

This checks all 40 diagnostic configurations on seed 42 with two training cycles, up to 180 CADT rows, and 30 bootstrap draws. Human training/validation pools retain their original memberships. It runs preparation, source audits, teacher diagnostics, training, validation prediction, analysis, and report generation. It does not evaluate the real test set. These reduced outputs are **not scientific results**.

Success: the command prints the report path and returns without an exception. Inspect it:

```powershell
$SmokeReport = Get-Content "artifacts\diagnostics\$SmokeRun\latest_report.json" -Raw | ConvertFrom-Json
Invoke-Item (Join-Path $SmokeReport.directory 'report.md')
```

For a quicker targeted smoke during development:

```powershell
& .\scripts\run_diagnostics.ps1 -Stage smoke -RunName ('diag_smoke_small_' + (Get-Date -Format 'yyyyMMdd_HHmmss')) -Experiments 'agency_all,cadt_central_teacher,binary_bagging,hash_local_bagging,drop_combined_central'
```

Baseline dependencies are automatically included. A reduced selection intentionally leaves the other rows marked missing.

## 3. Create the full run and inspect the plan

```powershell
$Run = 'diag_full_' + (Get-Date -Format 'yyyyMMdd_HHmmss')
New-Item -ItemType Directory -Force -Path artifacts | Out-Null
$Run | Set-Content -LiteralPath 'artifacts\diagnostic_current_run.txt'
& .\scripts\run_diagnostics.ps1 -Stage plan -RunName $Run
& .\scripts\run_diagnostics.ps1 -Stage prepare -RunName $Run
```

`plan` performs no training and lists configurations/dependencies. `prepare` checks source availability and records hashes of data, split assignments, configurations, reference models, preprocessors, and implementation sources. Full scope is 40 configurations × 5 seeds = 200 diagnostic training jobs. Reference prediction export is additional inference, not training. No runtime estimate is promised.

If a required reference artifact is missing, restore the original artifact identified by the error. The suite does not regenerate or modify the reference experiment automatically.

Configuration: `..\configs\diagnostics_v1.json`. To use a custom configuration, copy it before preparing a run, edit the copy, and pass `-Config <path>` to every stage. Changing source/configuration hashes after preparation intentionally prevents resume; use a new run name for a different design.

## 4. Analyze existing data and teacher artifacts

```powershell
& .\scripts\run_diagnostics.ps1 -Stage audit -RunName $Run
```

No new model training or test evaluation occurs. Outputs include:
- Pre-consensus pairwise agreement, linear-weighted kappa, confusion matrices, and complete-three-agency Fleiss' kappa.
- Same-agency conflict exclusions.
- Source-field inventory and missingness for all predictive features.
- Exact reference candidate catalogues and selected settings.
- Reference means, teacher validation diagnostics, raw/scaled CADT entropy/confidence/margins, and retention/rejection summaries.

## 5. Run the practical minimum diagnostic suite

Run these stages one at a time. Each trains models and freezes the best validation cycle. Completed compatible jobs are verified and skipped on rerun.

```powershell
& .\scripts\run_diagnostics.ps1 -Stage train -RunName $Run -Group clients
& .\scripts\run_diagnostics.ps1 -Stage train -RunName $Run -Group matched
& .\scripts\run_diagnostics.ps1 -Stage train -RunName $Run -Group cadt
```

- `clients`: all agencies, cyclic reference, removal of each agency with fixed preparation, and included-client imputer/vocabulary refitting.
- `matched`: centralized training on identical agency rows/weights, centralized/federated resolved-label allocation, and the refitted-preprocessing centralized control.
- `cadt`: matched human-only, raw auxiliary data, confidence-only, equal/configured reliability, and centralized teacher.

This minimum suite has 19 configurations, including dependencies, or 95 jobs over five seeds. It is useful for a first review but does not complete the extended suite.

## 6. Run the extended robustness suite

```powershell
& .\scripts\run_diagnostics.ps1 -Stage train -RunName $Run -Group extended_clients
& .\scripts\run_diagnostics.ps1 -Stage train -RunName $Run -Group preprocessing
& .\scripts\run_diagnostics.ps1 -Stage train -RunName $Run -Group volume
& .\scripts\run_diagnostics.ps1 -Stage train -RunName $Run -Group mapping
& .\scripts\run_diagnostics.ps1 -Stage train -RunName $Run -Group features
```

- `extended_clients`: exact reduced-row-budget sampling controls using all agencies.
- `preprocessing`: fixed per-field hash encoding with pooled versus local numeric medians, no numeric scaling; centralized counterparts use the same representation.
- `volume`: 25% and 50% retained-CADT samples with natural weights and with fixed total auxiliary weight.
- `mapping`: upper original tier versus original tiers 2/3, remapped before voting, retaining the original split cohort.
- `features`: remove dates, status, credit hints, or their combination; refit feature preprocessing for centralized and federated controls.

To run all training groups in one stopped-on-error stage instead:

```powershell
& .\scripts\run_diagnostics.ps1 -Stage train -RunName $Run -Group all
```

## 7. Generate validation analysis before test access

```powershell
& .\scripts\run_diagnostics.ps1 -Stage analyze -RunName $Run -Split validation
& .\scripts\run_diagnostics.ps1 -Stage report -RunName $Run
& .\scripts\run_diagnostics.ps1 -Stage status -RunName $Run
```

Analysis uses 1,000 paired project-bootstrap repetitions per seed by default. All true classes remain represented in the resampling population, including possible Tier 1 false positives. Aggregate means are withheld if expected seeds are missing. No pooled cross-seed confidence interval is manufactured.

The report shows missing jobs explicitly. `evaluation=missing` is expected before the next stage. Do not use test results to choose which new configurations to report as winners.

## 8. Explicit exploratory test evaluation and reference prediction export

These commands read the already examined human test holdouts. Run after the diagnostic configurations are frozen. They do not modify the original final-evaluation records.

```powershell
& .\scripts\run_diagnostics.ps1 -Stage export-reference -RunName $Run -AllowFollowupTest
& .\scripts\run_diagnostics.ps1 -Stage evaluate -RunName $Run -Group all -AllowFollowupTest
```

`export-reference` reconstructs missing per-project predictions from existing frozen XGBoost/local/agency/CADT models, verifies model/preprocessor hashes, and reconciles Macro-F1 against the original saved result. It does not retrain models.

`evaluate` first verifies that every selected model has completed training. It then records an access log, predicts, and saves metrics. Completed verified evaluations are reused; partial attempts are preserved separately and retried. A failed partial inference may be repeated, with its attempt history retained.

If you only ran the minimum suite, evaluate those groups separately instead of `all`:

```powershell
& .\scripts\run_diagnostics.ps1 -Stage evaluate -RunName $Run -Group clients -AllowFollowupTest
& .\scripts\run_diagnostics.ps1 -Stage evaluate -RunName $Run -Group matched -AllowFollowupTest
& .\scripts\run_diagnostics.ps1 -Stage evaluate -RunName $Run -Group cadt -AllowFollowupTest
```

## 9. Generate final tables and plots, then check completion

```powershell
& .\scripts\run_diagnostics.ps1 -Stage analyze -RunName $Run -Split test
& .\scripts\run_diagnostics.ps1 -Stage report -RunName $Run
& .\scripts\run_diagnostics.ps1 -Stage status -RunName $Run -Group all -RequireComplete
$Report = Get-Content "artifacts\diagnostics\$Run\latest_report.json" -Raw | ConvertFrom-Json
Invoke-Item (Join-Path $Report.directory 'report.md')
Invoke-Item $Report.directory
```

Success: `status -RequireComplete` exits successfully for all selected model/seed training and evaluation jobs. For the minimum suite, run that check separately with `clients`, `matched`, and `cadt`; missing extended groups remain visible and are not claimed complete. Also check the audit/teacher coverage and missing-pairing tables in the report.

Reports contain CSV/JSON, Markdown, PNG/PDF score plots, agreement matrices, and per-seed paired-interval plots. Binary and three-tier aggregate score plots are separated. Source audits and models remain in their original stage directories. If new predictions appear after an analysis, the report marks that analysis stale; rerun `analyze` for that split.

## 10. Resume in a new terminal

```powershell
Set-Location 'C:\Users\AV11150\Desktop\RESEARCH\DATA\carbon_fl_xgboost_app'
$ErrorActionPreference = 'Stop'
Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass
$Python = Join-Path (Get-Location) '.venv\Scripts\python.exe'
$Run = (Get-Content -LiteralPath 'artifacts\diagnostic_current_run.txt' -Raw).Trim()
& .\scripts\run_diagnostics.ps1 -Stage status -RunName $Run
```

Rerun the interrupted stage with the same group/configuration. Resume checks hashes, not just directory existence. Failed attempts are retained under `attempts/`; do not delete result folders to recover a run. Smoke runs require `-SmokeMode` on later stages, or rerun the `smoke` stage itself.

## Output layout and troubleshooting

Root: `artifacts/diagnostics/<run>/`

| Path | Content |
|---|---|
| `manifest.json` | configuration, source hashes, environment, exploratory scope |
| `audit/` | agreement, feature inventory, exact candidate grids |
| `teachers/seed_*/` | teacher quality, distributions, retention |
| `models/<experiment>/seed_*/` | frozen model/encoder, training IDs/weights, validation predictions |
| `evaluation/<experiment>/seed_*/` | explicit test-access record, predictions, metrics |
| `reference/` | separately regenerated reference predictions and reconciliation |
| `analyses/<split>/` | bootstrap intervals and paired comparisons |
| `reports/` | timestamped tables, figures, Markdown/JSON report |
| `latest_report.json` | path of latest generated report |

Every stage task has `status.json`, an attempt path, and output hashes. PowerShell transcripts are in `artifacts/diagnostic_logs/`.

- **Missing input:** restore the named original file; do not substitute a different experiment.
- **Changed source/configuration:** create a new run. The old run remains preserved.
- **Changed completed output:** investigate the named file; do not edit status hashes to bypass verification.
- **No predictions:** complete the corresponding train/evaluate/export stage first.
- **Different paired project IDs/targets:** investigate the target/cohort definition; do not silently intersect mismatched evaluations.
- **Run locked:** read `<run>/.running`, which contains a process ID. Check `Get-Process -Id <PID>` and confirm no stage is using the run. Only after confirming the process is gone, remove that specific `.running` file and resume. Never remove an active lock.
- **Script policy blocked:** run `& $Python .\scripts\run_diagnostics.py <stage> --run $Run` instead. Use `--group`, `--split`, `--allow-followup-test`, or `--require-complete` as needed, and check `$LASTEXITCODE` after each command.
- **Full dependency or frozen-model incompatibility:** retain the error log and restore a compatible environment. Do not reinterpret failed jobs as scientific results.

## Interpretation boundaries

- The baseline for new training is a fixed, per-client class-balanced diagnostic policy, not the separately tuned agency baseline from the paper. Reference exports retain original tuned results.
- Centralized controls use three rounds per cycle versus one per client in three-client federation, matching the maximum boosting-step budget. Early stopping and the parallel/sequential update semantics can still differ. Two-client removals necessarily change the number of updates per cycle.
- Client refit excludes the removed agency's rows from imputer/vocabulary fitting. Identity matching, canonical project metadata, and target construction still use the historical shared registry. This is not a full re-creation of the dataset without that agency.
- Local hash preprocessing uses local training medians but fixed zero numeric imputation at shared evaluation. This is an explicit deployment-policy difference, not a perfect one-factor experiment. Hash collisions are possible. No secure preparation or privacy guarantee is implemented.
- Fixed-mass volume diagnostics deliberately rescale post-allocation auxiliary weights; they can exceed the original per-row relative-weight cap. The override and factor are saved separately.
- Two-tier results are conditional on the original split cohort. Newly resolvable excluded projects are counted but not added. No invented six-class task, alternative finer raw scale, new temporal cohort, or statistical equivalence claim is provided.
- Bootstrap intervals condition on fitted predictions; they do not include uncertainty from retraining or establish external generalization.
