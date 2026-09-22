# Project-group train/validation/test splits

The versioned configuration is [`configs/project_group_splits_v1.json`](../configs/project_group_splits_v1.json). It defines seeds 42, 123, 2026, 777, and 1001; 64%/16%/20% train/validation/test fractions; project-group isolation; tier stratification; and reuse of one registry by centralized, local, federated, and CADT experiments within each seed.

The deterministic splitter and reporting implementation is complete. Actual repository split files are intentionally blocked because the human-only dataset has no approved project-level conflict-resolution policy. Selecting a policy here would silently alter targets and, for policies with unresolved outcomes, potentially alter the eligible project population.

After the research team records both `approved_conflict_resolution_policy` and `unresolved_target_action` (`exclude` or `fail`) in the configuration, generate a new versioned registry with:

```powershell
.\carbon_fl_xgboost_app\.venv\Scripts\python.exe .\carbon_fl_xgboost_app\scripts\generate_project_group_splits.py --version project_group_splits_v1
```

The command refuses to overwrite an existing directory. Its outputs include the complete assignment registry, split/tier counts and proportions, a summary, and a configuration snapshot.
