# CADT reliability components

The machine-readable policy is `configs/cadt_reliability_v1.json`. Reliability is an integration heuristic for pseudo-labeled CADT rows, not a measurement of environmental integrity.

| Component | Formula and range | Required columns | Missing and edge behavior |
| --- | --- | --- | --- |
| Domain similarity | clipped `domain_score`, `[0,1]` | `domain_score` | missing/malformed → 0; out-of-range values are clipped |
| Metadata completeness | mean of seven binary presence checks, `[0,1]` | registry, country, type, subtype, status, methodology ordinal, start year | absent/missing text, non-positive or malformed numeric values → 0 |
| Registry recognition | 1 when normalized registry is in the existing registry-alias vocabulary, otherwise 0 | `registry_name` | missing or unknown registry → 0; this does **not** assess registry quality |
| Methodology availability/recognition | 1 when `methodology_ordinal > 0` and `methodology_missing == 0`, otherwise 0 | both methodology fields | either field absent/malformed → 0; this does **not** assess methodology quality |
| Date availability/validity | 1 when `start_year > 0` and `start_date_missing == 0`, otherwise 0 | both date fields | either field absent/malformed → 0; validity is limited to successful parsing and a positive year |

The configured raw weighted sum is:

`0.40 × domain similarity + 0.25 × metadata completeness + 0.15 × registry recognition + 0.10 × methodology availability/recognition + 0.10 × date availability/validity`.

The raw score lies in `[0,1]`. For backward compatibility, the existing implementation floor of `0.05` is then applied, producing the stored `cadt_reliability_score` in `[0.05,1]`. This floor is an existing engineering convention, not a validated scientific coefficient. Both raw and final values, plus all five components, are retained for audit. These fields are excluded from predictive inputs.
