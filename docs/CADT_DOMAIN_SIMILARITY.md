# CADT domain similarity policy

The active policy is defined in `configs/cadt_domain_similarity_v1.json`. It compares five project-metadata fields between each CADT row and the human **training** reference data:

| Field | Normalization | Match rule |
| --- | --- | --- |
| `registry_name` | established registry normalization and aliases | 1 only when the non-missing normalized value occurs in the human-training registry field |
| `country` | uppercase letters-only country normalization | same-field exact membership |
| `project_type` | established text and project-label aliases | same-field exact membership |
| `project_subtype` | established text and project-label aliases | same-field exact membership |
| `status` | established text and status aliases | same-field exact membership |

Each component is binary and saved as `domain_similarity_match_<field>`. The final `domain_score` is the configured weighted sum. Version 1 preserves the historical equal weights, so the score is the arithmetic mean of the five components and lies in `[0, 1]`.

Missing values, normalized missing tokens, and values absent from the human-training vocabulary receive zero for that field. Missing values are removed from the human reference sets, so two missing values never count as a match. When the human reference frame is empty, every component and the final score are zero. Unknown but present categories also receive zero; they are not treated as missing and are not matched approximately.

The calculation is for CADT filtering and reliability auditing only. The component columns and `domain_score` are prohibited predictive features.
