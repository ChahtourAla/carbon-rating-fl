# Master architecture recommendation

This is the selected feature architecture for Step 2.

## Mandatory features
- `project_key`
- `agency`
- `project_name`
- `registry_name`
- `registry_project_id`
- `country`
- `project_type`
- `project_subtype`
- `status`
- `start_date_like`
- `target_tier`

## Optional features
- `source_tier_raw`
- `methodology`
- `proponent`
- `credits_amount_hint`

## Derived/extra features
- `source_range_min`
- `source_range_max`
- `region`
- `risk_score_like`

Decision rule used:
- Mandatory: available in all 3 agencies and non-null coverage >= 85% each
- Optional: available in at least 2 agencies (or all 3 but coverage lower)
- Derived/extra: single-source or very sparse fields
