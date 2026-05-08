# Centralized Agency-Specific CADT Comparison v1

This comparison keeps human-only validation and human-only test for every branch.
The same fixed centralized XGBoost setup is reused across the three comparison groups so the main change is the training data design.

## Compared groups

- `human_only_baseline`: train on trusted human rows only.
- `old_global_cadt_augmentation`: train on trusted human rows plus the old globally-labeled CADT branch.
- `new_agency_specific_cadt_augmentation`: train on trusted human rows plus the new agency-specific CADT branch.

## Overall reading

- Best mean selection score across agencies: `new_agency_specific_cadt_augmentation`.
- Mean test accuracy for that group: `0.7305`.
- Mean test F1-macro for that group: `0.6527`.

## Best group by agency

- `bezero`: `new_agency_specific_cadt_augmentation` (val acc `0.6640`, val F1 `0.5596`, test acc `0.6560`, test F1 `0.6052`)
- `calyx`: `new_agency_specific_cadt_augmentation` (val acc `0.7371`, val F1 `0.7100`, test acc `0.7955`, test F1 `0.7954`)
- `sylvera`: `new_agency_specific_cadt_augmentation` (val acc `0.6252`, val F1 `0.4335`, test acc `0.7401`, test F1 `0.5575`)

## Important note

The evaluation policy is safe in this comparison because validation and test are human-only.
For the strictest end-to-end pseudo-labeling discipline, the agency-specific CADT labelers can later be regenerated using the exact saved human train holdouts before the final thesis run.
