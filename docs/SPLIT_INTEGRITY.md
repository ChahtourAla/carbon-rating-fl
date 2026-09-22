# Split overlap and contamination checks

The versioned family catalog is [`configs/split_integrity_v1.json`](../configs/split_integrity_v1.json). New split outputs use fail-fast validation for record overlap, canonical project-key overlap, normalized registry/project-ID overlap, matched-group overlap, and CADT or pseudo-labeled rows in human validation/test data.

The legacy audit is intentionally read-only. A `not_checkable` result means a historical file omitted the identifiers needed to prove isolation; it must not be interpreted as a pass.

Run the versioned audit once with:

```powershell
.\carbon_fl_xgboost_app\.venv\Scripts\python.exe .\carbon_fl_xgboost_app\scripts\audit_split_integrity.py --version split_integrity_v1
```

Historical artifact snapshots are catalogued as exclusions rather than counted as separate scientific split families. The separate blockchain subproject copies are audited and labeled as copies.
