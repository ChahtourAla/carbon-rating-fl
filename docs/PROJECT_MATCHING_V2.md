# Project matching policy v2

The approved policy is machine-readable at [`configs/project_matching_v2.json`](../configs/project_matching_v2.json). It implements four ordered outcomes: exact normalized registry/ID, approved registry-alias/normalized-ID, constrained exact name-country fallback, and manual review.

Name-country fallback is automatic only for 2–3 rows from distinct agencies, with no invalid identifier, no conflicting nonblank canonical IDs, at least one missing identifier, and no attempt to extend an existing multi-row strong-ID component. Ambiguous candidates remain separate and are written to `manual_review.csv`.

Run the versioned branch without overwriting historical outputs:

```powershell
.\carbon_fl_xgboost_app\.venv\Scripts\python.exe .\carbon_fl_xgboost_app\scripts\run_project_matching_v2.py --version project_matching_v2
```

Outputs are placed in `derived_data/project_matching/project_matching_v2/`. Each consolidated group records its method, compared fields, original keys, confidence, status, and ambiguity reason. Pair-level evidence is also retained.

This policy does not adjudicate the manual-review file. Those records must not be automatically merged until evidence is reviewed and a versioned decision file exists.
