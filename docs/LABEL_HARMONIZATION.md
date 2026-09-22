# Agency label harmonization v1

The authoritative machine-readable mapping is [`configs/label_harmonization_v1.json`](../configs/label_harmonization_v1.json). The preparation code loads this file through `Full_process/label_harmonization.py`; rating dictionaries are no longer embedded in the preparation script.

The preserved rules are:

- Calyx: `Tier 1`, `Tier 2`, and `Tier 3` map directly. `Analyzed, not rated` is a documented exclusion.
- BeZero: `AAA/AA/A` map to Tier 1; `BBB/BB/B` to Tier 2; `C/D` to Tier 3.
- Sylvera: the same letter grouping is applied first to `latest_rating_score`; if it is blank, `latest_rating_range_min` is used. `latest_rating_range_max` remains unused because the existing implementation did not use it.

Every configuration entry records the agency, field, original and normalized values, tier, rule identifier, evidence, and exclusion information. Blank ratings are explicit exclusions. An unknown nonblank rating causes failure instead of being silently removed.

Exact raw spellings are enforced. A value that normalizes to a known label but differs in capitalization or surrounding whitespace is rejected until that exact variant is reviewed and explicitly added to a new mapping configuration. Prepared rows are also checked so that the selected field, preserved original value, normalized value, tier, exclusion status, and rule identifier cannot disagree silently.

Step 1 retains its existing columns and adds mapping provenance. For Sylvera fallback records, `source_tier_raw` now contains the range-minimum rating actually used; historical generated CSVs are not rewritten by this change.

The range-minimum fallback is preserved existing behavior. Its scientific suitability remains an explicit review item; changing it requires a new mapping version.

## Generated report

Generate the mapping audit from configuration and current raw data:

```powershell
.\carbon_fl_xgboost_app\.venv\Scripts\python.exe .\carbon_fl_xgboost_app\scripts\generate_label_mapping_report.py --version label_harmonization_v1
```

The command creates deterministic JSON, CSV, and Markdown files under `metadata/label_mapping_reports/<version>/`, refuses to overwrite an existing directory, and exits nonzero if any selected raw rating is unmapped. It reports all configured mappings, including mappings with zero current observations, along with raw-field counts and final selected-label counts.
