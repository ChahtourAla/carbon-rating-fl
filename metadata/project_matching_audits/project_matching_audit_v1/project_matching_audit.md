# Project matching audit

This report mirrors the current matcher; it does not change or approve any match.

## Summary

| Metric | Count |
|---|---:|
| input rows | 4804 |
| final groups | 3240 |
| multi row groups | 1133 |
| exact id match pairs | 724 |
| canonical id match pairs | 2059 |
| name country match pairs | 158 |
| transitive groups | 3 |
| missing identifier rows | 2 |
| review issue count | 24 |
| possible false match flags | 22 |

## Group sizes

| Group size | Groups |
|---:|---:|
| 1 | 2107 |
| 2 | 787 |
| 3 | 279 |
| 4 | 58 |
| 5 | 7 |
| 6 | 1 |
| 13 | 1 |

## Review examples

| Issue | Group | Agencies | Match key/details |
|---|---|---|---|
| large_name_country_bucket_not_matched | - | bezero;calyx | burn stoves project in kenya\|\|KEN 4 rows exceed the current fallback maximum of 3. |
| large_name_country_bucket_not_matched | - | bezero;calyx | reducing gas leakages within the titas gas distribution network in bangladesh\|\|BGD 4 rows exceed the current fallback maximum of 3. |
| multiple_ids_same_registry_family | audit_group_00190 | bezero;calyx | {"puro": ["6.43E+17", "PE175613", "PE226049", "PE432524", "PE631817"]} |
| multiple_ids_same_registry_family | audit_group_00306 | bezero;calyx;sylvera | {"verra": ["2410", "987"]} |
| multiple_ids_same_registry_family | audit_group_00676 | bezero;calyx;sylvera | {"puro": ["292788", "PE292788"]} |
| multiple_ids_same_registry_family | audit_group_00680 | bezero;calyx | {"cdm": ["5461", "CDM5461"]} |
| name_country_conflicting_canonical_ids | audit_group_00063 | bezero | reducing gas leakages within the bakhrabad gas distribution network in bangladesh\|\|BGD cdm\|10559 != verra\|2736 |
| name_country_conflicting_canonical_ids | audit_group_00063 | bezero;calyx | reducing gas leakages within the bakhrabad gas distribution network in bangladesh\|\|BGD verra\|2736 != cdm\|10559 |
| name_country_conflicting_canonical_ids | audit_group_00190 | bezero;calyx | aperam bioenergia\|\|BRA puro\|PE175613 != puro\|6.43E+17 |
| name_country_conflicting_canonical_ids | audit_group_00190 | bezero;calyx | aperam bioenergia\|\|BRA puro\|PE175613 != puro\|6.43E+17 |
| name_country_conflicting_canonical_ids | audit_group_00190 | bezero;calyx | exomad green concepcion\|\|BOL puro\|PE432524 != puro\|6.43E+17 |
| name_country_conflicting_canonical_ids | audit_group_00190 | bezero;calyx | exomad green concepcion\|\|BOL puro\|PE432524 != puro\|6.43E+17 |
| name_country_conflicting_canonical_ids | audit_group_00190 | bezero;calyx | farm gai kaisa 159\|\|NAM puro\|PE226049 != puro\|6.43E+17 |
| name_country_conflicting_canonical_ids | audit_group_00190 | bezero;calyx | farm gai kaisa 159\|\|NAM puro\|PE226049 != puro\|6.43E+17 |
| name_country_conflicting_canonical_ids | audit_group_00190 | bezero;calyx | orca plant\|\|ISL puro\|PE631817 != puro\|6.43E+17 |
| name_country_conflicting_canonical_ids | audit_group_00306 | calyx | reforestation of degraded forest reserves in ghana\|\|GHA verra\|987 != verra\|2410 |
| name_country_conflicting_canonical_ids | audit_group_00306 | bezero;calyx | reforestation of degraded forest reserves in ghana\|\|GHA verra\|2410 != verra\|987 |
| name_country_conflicting_canonical_ids | audit_group_00489 | bezero | reducing gas leakages within the jalalabad gas distribution network in bangladesh\|\|BGD cdm\|10561 != verra\|2737 |
| name_country_conflicting_canonical_ids | audit_group_00489 | bezero;calyx | reducing gas leakages within the jalalabad gas distribution network in bangladesh\|\|BGD verra\|2737 != cdm\|10561 |
| name_country_conflicting_canonical_ids | audit_group_00676 | bezero;calyx | exomad green riberalta\|\|BOL puro\|PE292788 != puro\|292788 |
| name_country_conflicting_canonical_ids | audit_group_00680 | bezero;calyx | fatima n2o abatement project\|\|PAK cdm\|CDM5461 != cdm\|5461 |
| transitive_component | audit_group_00190 | bezero;calyx | 53 row pairs have no direct matching evidence. |
| transitive_component | audit_group_00306 | bezero;calyx;sylvera | 7 row pairs have no direct matching evidence. |
| transitive_component | audit_group_00676 | bezero;calyx;sylvera | 1 row pairs have no direct matching evidence. |

## Recommended safer policy (not implemented)

- Use versioned registry aliases and canonical IDs as primary automatic evidence.
- Treat name-country similarity as a candidate requiring corroborating metadata or manual review, not automatic union.
- Do not allow weak fallback edges to create unchecked transitive merges.
- Flag multiple IDs within one registry family and multiple records from one agency before consolidation.
- Persist pair-level evidence and an adjudication status for every accepted cross-agency match.
