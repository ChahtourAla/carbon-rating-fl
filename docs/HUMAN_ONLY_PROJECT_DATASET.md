# Human-only project dataset

The versioned build configuration is [`configs/human_only_project_dataset_v1.json`](../configs/human_only_project_dataset_v1.json). The builder reads only the raw Calyx, BeZero, and Sylvera files, applies the validated label harmonizer in memory, and applies project matching v2. It never writes over the legacy Step-1 or Step-2 files.

No primary conflicting-rating policy has been scientifically approved. Consequently, `human_projects_audit.csv` deliberately has an unset target and records `conflict_resolution_policy=UNSELECTED`. `conflict_policy_outcomes.csv` provides deterministic outcomes for every named policy so the research team can choose one without rebuilding or silently inheriting the historical weighted rule.

All source, rating, mapping, matching, and resolution columns are audit fields. They are not automatically model inputs; a later feature-schema step must explicitly select predictive project metadata.

Build once into a new version directory:

```powershell
.\carbon_fl_xgboost_app\.venv\Scripts\python.exe .\carbon_fl_xgboost_app\scripts\build_human_only_project_dataset.py --version human_only_project_dataset_v1
```

The command refuses to use an existing output directory.
