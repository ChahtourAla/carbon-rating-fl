# V6 rerun preparation checks

Checked September 25, 2026. Full experiment training remains for the user to launch.

- Project virtual environment: Python 3.10.8. System Python lacked pytest.
- Repository suite: 343 passed, 1 skipped, 33 subtests passed.
- Protocol v3 validation passed; Python compilation and PowerShell parsing passed.
- Before deleting the previous v6 outputs, all five seed registries passed checks
  for disjoint project groups and all three human tiers in train/validation/test.
  Each seed contained 2,245 train, 300 validation and 450 test projects.
- Before deletion, built all 25 CADT ablation frame combinations using the old
  run's v4 predictions solely as a compatibility check. All succeeded, including
  seeds 2026 and 777 with zero predicted Tier 1 rows. No new training or final
  evaluation was performed by this check.
- Final plotting smoke test used existing v5 aggregate tables in a temporary
  directory solely to test software compatibility: 16 PNG plots and 6 PDFs
  generated successfully. These are not v6 results and were not retained.
- Threshold and final-CADT scripts now use the execution configuration's
  preprocessing root, instead of hardcoded preprocessing_v2.
- Execution v6 and the runner use the existing warning-mode teacher v4 config.
- Dirichlet alpha names preserve one decimal place in PowerShell.
- Validation CADT distribution plotting accepts absent tier keys as zero.

Deleted the previous experiments_v6 directory and these v6-specific generated
directories: project_group_splits_v3_75_10_15,
real_agency_human_only_partitions_v3_75_10_15,
preprocessing_v3_75_10_15, and project_group_split_audit_v3_75_10_15.
The approved human dataset, source CADT input and v5 outputs remain available.

Limits: the new full training, 120 final evaluations, and complete packaging
pipeline have not yet been executed together. Successful checks do not guarantee
every runtime stage will succeed. Missing predicted tiers remain scientific
findings; the workflow does not guarantee three predicted tiers for every seed.
