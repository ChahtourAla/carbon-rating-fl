# Configurable CADT filtering

`configs/cadt_filtering_v1.json` defines the filtering contract. Thresholds are disabled with `null`; therefore the default configuration performs no threshold filtering, uses no row cap, retains 100% participation, and does not rebalance pseudo-labels.

Enabled minimum thresholds are inclusive: a value exactly equal to its threshold is retained. A missing or malformed value is rejected only when its corresponding threshold is enabled. Operations run in this fixed order:

1. teacher-confidence, prediction-margin, domain-similarity, and reliability thresholds;
2. maximum row count, optionally using deterministic round-robin pseudo-label class selection;
3. deterministic participation sampling.

Class balancing affects selection only when a maximum row count removes rows. It does not synthesize records, duplicate minority classes, or silently change pseudo-labels. Participation keeps `ceil(eligible rows × rate)` for rates between zero and one. A zero rate retains no CADT rows.

Every input row is preserved in the audit file with its status, ordered rejection reason, filter values, policy version, and seed. Retained rows are written separately. Existing input files are read-only and output directories cannot be overwritten.
