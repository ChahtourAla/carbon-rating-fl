# V7: 70% training / 13% validation / 17% test

V7 uses the same approved inputs, seeds, model-selection settings, and CADT
teacher v4 warning policy as v6. It rebuilds splits, preprocessors, models,
teachers and predictions under separate v7 paths. V5/v6 outputs are preserved.

Seeds: 42, 123, 2026, 777, 1001. In-memory split verification produced 2,095
training, 390 validation and 510 test projects per seed. All tiers were present
in every split, with no project-group overlap within a seed. Protocol validation,
Python compilation and PowerShell syntax checks passed. Full training is not yet run.

## Run everything

In PowerShell:

```powershell
Set-Location "C:\Users\AV11150\Desktop\RESEARCH\DATA\carbon_fl_xgboost_app"
$Run = "complete_v7_$(Get-Date -Format 'yyyyMMdd_HHmmss')"
$Run | Set-Content artifacts\v7_current_run.txt
powershell.exe -NoProfile -ExecutionPolicy Bypass -File .\scripts\run_v7.ps1 -Stage All -RunName $Run
```

The runner uses `.venv/Scripts/python.exe`, runs tests and audits before training,
and stops at any Python failure. Final evaluation occurs after validation choices
are frozen. Reports and plots are generated last.

## Alternatively, execute separate stages

After the directory and run-name setup above, run these one at a time, waiting
for success before proceeding. Do not run these in addition to `All`.

```powershell
powershell.exe -NoProfile -ExecutionPolicy Bypass -File .\scripts\run_v7.ps1 -Stage Prepare -RunName $Run
powershell.exe -NoProfile -ExecutionPolicy Bypass -File .\scripts\run_v7.ps1 -Stage Train -RunName $Run
powershell.exe -NoProfile -ExecutionPolicy Bypass -File .\scripts\run_v7.ps1 -Stage Final -RunName $Run
powershell.exe -NoProfile -ExecutionPolicy Bypass -File .\scripts\run_v7.ps1 -Stage Reports -RunName $Run
```

Train includes reliability studies. `Reliability` is available as a targeted
recovery stage only when earlier training finished and those studies have not
started. This runner is not a universal resume mechanism: inspect partial outputs
after failure rather than rerunning all stages or deleting successful results.

## Outputs

Under `artifacts/experiments_v7/<run-name>/`:

- `validation_report_v7/`: validation tables and 19 plots.
- `reports/`: final-test and validation-study tables, kept separately.
- `paper_results_v7/`: report package and comparison figures.
- `paper_results_v7.zip`: packaged results.
- `COMPLETED.json`: written after 120 final results and report checks pass.

Logs are in `artifacts/v7_run_logs/`. Restore your run name in a new terminal with
`$Run = Get-Content artifacts\v7_current_run.txt`.

Missing predicted CADT tiers remain recorded warnings, not fabricated labels.
Invalid probabilities, lineage failures and missing human validation tiers still
stop execution. Treat v7 as an additional split-sensitivity experiment when
comparing with already observed v5/v6 results; differences do not isolate model
improvements because evaluation sets change.
