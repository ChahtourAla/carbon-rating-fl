# Reproducible feature report

`configs/feature_report_v1.json` records the input dataset, evidenced raw-field lineage, seed set, schema and preprocessing references, and output location. `scripts/generate_feature_report.py` is read-only: it never fits preprocessing and refuses to overwrite an existing report version.

The JSON, CSV, and Markdown outputs cover every original dataset field plus approved derived model fields. They report types, missingness, examples, inclusion decisions, reasons, transformations, and per-seed encoded names/counts. The generator checks configured, fitted, and encoded names with the forbidden-feature detector.

When approved preprocessing artifacts exist, the report discovers their saved metadata and compares vocabularies by seed. Until canonical conflict resolution, splits, and artifacts exist, categorical encoded fields are explicitly marked `pending_approved_training_artifact`; the generator does not fit against the full dataset to fill this gap.

When more than one historical preprocessing version exists, set `preprocessing_artifact_version` explicitly in a new report-configuration version. The generator rejects ambiguous duplicate metadata for the same seed.
