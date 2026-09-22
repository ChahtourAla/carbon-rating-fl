# Leakage-safe feature schema

The positive allowlist is stored in [`configs/feature_schema_v1.json`](../configs/feature_schema_v1.json). Only configured included numeric and categorical project metadata can enter preprocessing. Every known field has one mutually exclusive role. Legacy agency/rating counts and source-agency fields remain available for audit and ablation design but are excluded from the primary model.

Methodology is categorical because no ordinal scientific ordering is documented. Project/proponent names are excluded as high-cardinality identity proxies. Historical model tables are expected to fail compatibility until rebuilt from the approved schema.

The generated stage-aware validation report is under `metadata/feature_schema_reports/feature_schema_v1_stage_aware/`. A pre-feature-engineering dataset may omit only the configured deterministic derived fields. A model-ready dataset must contain the complete allowlist.
