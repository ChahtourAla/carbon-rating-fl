# Dataset input manifest

The reproducible input catalog is [`configs/dataset_inputs_v1.json`](../configs/dataset_inputs_v1.json). It lists the four upstream tabular files read by the current human and CADT dataset-preparation entry points. Downstream Step 1/2/3 files are derived artifacts and are not presented as independent sources.

Each generated manifest records supported source metadata, file size, SHA-256 digest, modification time, table dimensions, column names and pandas data types, target/rating fields, and per-column missingness. Unknown source URLs and collection dates remain explicitly `null`; modification time is not treated as collection time. CADT predictions are classified as `generated` because they contain model-produced labels.

Generate a new, non-overwriting snapshot from the repository root:

```powershell
.\carbon_fl_xgboost_app\.venv\Scripts\python.exe .\carbon_fl_xgboost_app\scripts\dataset_manifest.py generate --version dataset_inputs_v1
```

This creates `metadata/dataset_manifests/dataset_inputs_v1/manifest.json` and `manifest.csv`. The command refuses to reuse an existing version directory.

Verify it before an experiment:

```powershell
.\carbon_fl_xgboost_app\.venv\Scripts\python.exe .\carbon_fl_xgboost_app\scripts\dataset_manifest.py verify --manifest .\metadata\dataset_manifests\dataset_inputs_v1\manifest.json
```

Verification exits nonzero if an expected file is missing, its content or tabular schema changed, or the saved manifest is malformed. Modification timestamps are recorded for audit purposes but do not alone signal content drift.

Source provenance is intentionally conservative. A URL appears only when evidenced by an existing scraper. The repository currently provides no trustworthy collection date for these snapshots and no authoritative CADT source URL in the active preparation pipeline, so those values remain unknown pending evidence.
