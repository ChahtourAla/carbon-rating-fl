# Conflicting rating policy comparison

No primary policy is selected.

## Data summary

| Multi-rating groups | Agreement groups | Disagreement groups |
|---:|---:|---:|
| 1134 | 748 | 386 |

## Policy outcomes

| Policy | Resolved | Unresolved/excluded | Tier 1 | Tier 2 | Tier 3 |
|---|---:|---:|---:|---:|---:|
| keep_agency_records_separate | 0 | 1134 | 0 | 0 | 0 |
| majority_vote | 943 | 191 | 24 | 566 | 353 |
| unweighted_average | 1134 | 0 | 22 | 764 | 348 |
| existing_weighted_rule | 1134 | 0 | 99 | 590 | 445 |
| conservative_worst_tier | 1134 | 0 | 15 | 515 | 604 |
| mark_disagreement_and_exclude | 748 | 386 | 15 | 463 | 270 |

## Disagreement examples

| Group | Agencies | Ratings | Majority | Unweighted | Historical weighted | Worst tier | Exclude disagreement |
|---|---|---|---|---|---|---|---|
| pmv2::00001 | calyx;sylvera | [{"agency": "calyx", "source_rating": "Tier 3", "tier": 3}, {"agency": "sylvera", "source_rating": NaN, "tier": 2}] | tie_unresolved | 2 | 3 | 3 | excluded_disagreement |
| pmv2::00004 | calyx;sylvera | [{"agency": "calyx", "source_rating": "Tier 2", "tier": 2}, {"agency": "sylvera", "source_rating": "C", "tier": 3}] | tie_unresolved | 2 | 2 | 3 | excluded_disagreement |
| pmv2::00005 | calyx;sylvera | [{"agency": "calyx", "source_rating": "Tier 3", "tier": 3}, {"agency": "sylvera", "source_rating": "BB", "tier": 2}] | tie_unresolved | 2 | 3 | 3 | excluded_disagreement |
| pmv2::00008 | bezero;calyx;sylvera | [{"agency": "bezero", "source_rating": "BB", "tier": 2}, {"agency": "calyx", "source_rating": "Tier 1", "tier": 1}, {"agency": "calyx", "source_rating": "Tier 3", "tier": 3}, {"agency": "sylvera", "source_rating": NaN, "tier": 2}] | 2 | 2 | 1 | 3 | excluded_disagreement |
| pmv2::00009 | bezero;calyx;sylvera | [{"agency": "bezero", "source_rating": "BBB", "tier": 2}, {"agency": "calyx", "source_rating": "Tier 2", "tier": 2}, {"agency": "sylvera", "source_rating": "A", "tier": 1}] | 2 | 2 | 1 | 2 | excluded_disagreement |
| pmv2::00013 | calyx;sylvera | [{"agency": "calyx", "source_rating": "Tier 3", "tier": 3}, {"agency": "sylvera", "source_rating": NaN, "tier": 2}] | tie_unresolved | 2 | 3 | 3 | excluded_disagreement |
| pmv2::00014 | bezero;calyx;sylvera | [{"agency": "bezero", "source_rating": "B", "tier": 2}, {"agency": "calyx", "source_rating": "Tier 3", "tier": 3}, {"agency": "sylvera", "source_rating": "D", "tier": 3}] | 3 | 3 | 3 | 3 | excluded_disagreement |
| pmv2::00015 | bezero;calyx | [{"agency": "bezero", "source_rating": "BBB", "tier": 2}, {"agency": "calyx", "source_rating": "Tier 3", "tier": 3}] | tie_unresolved | 2 | 3 | 3 | excluded_disagreement |
| pmv2::00016 | bezero;calyx;sylvera | [{"agency": "bezero", "source_rating": "A", "tier": 1}, {"agency": "calyx", "source_rating": "Tier 1", "tier": 1}, {"agency": "sylvera", "source_rating": NaN, "tier": 2}] | 1 | 1 | 1 | 2 | excluded_disagreement |
| pmv2::00019 | bezero;calyx;sylvera | [{"agency": "bezero", "source_rating": "BB", "tier": 2}, {"agency": "calyx", "source_rating": "Tier 1", "tier": 1}, {"agency": "sylvera", "source_rating": NaN, "tier": 2}] | 2 | 2 | 1 | 2 | excluded_disagreement |
| pmv2::00022 | bezero;calyx;sylvera | [{"agency": "bezero", "source_rating": "BBB", "tier": 2}, {"agency": "calyx", "source_rating": "Tier 3", "tier": 3}, {"agency": "calyx", "source_rating": "Tier 3", "tier": 3}, {"agency": "sylvera", "source_rating": "BBB", "tier": 2}] | tie_unresolved | 2 | 3 | 3 | excluded_disagreement |
| pmv2::00025 | bezero;calyx;sylvera | [{"agency": "bezero", "source_rating": "B", "tier": 2}, {"agency": "calyx", "source_rating": "Tier 2", "tier": 2}, {"agency": "calyx", "source_rating": "Tier 3", "tier": 3}, {"agency": "sylvera", "source_rating": NaN, "tier": 3}, {"agency": "sylvera", "source_rating": NaN, "tier": 3}] | 3 | 3 | 3 | 3 | excluded_disagreement |
| pmv2::00030 | calyx;sylvera | [{"agency": "calyx", "source_rating": "Tier 2", "tier": 2}, {"agency": "calyx", "source_rating": "Tier 3", "tier": 3}, {"agency": "sylvera", "source_rating": NaN, "tier": 3}, {"agency": "sylvera", "source_rating": NaN, "tier": 3}] | 3 | 3 | 3 | 3 | excluded_disagreement |
| pmv2::00032 | bezero;calyx;sylvera | [{"agency": "bezero", "source_rating": "B", "tier": 2}, {"agency": "calyx", "source_rating": "Tier 3", "tier": 3}, {"agency": "calyx", "source_rating": "Tier 3", "tier": 3}, {"agency": "sylvera", "source_rating": "D", "tier": 3}] | 3 | 3 | 3 | 3 | excluded_disagreement |
| pmv2::00037 | calyx;sylvera | [{"agency": "calyx", "source_rating": "Tier 3", "tier": 3}, {"agency": "sylvera", "source_rating": NaN, "tier": 2}] | tie_unresolved | 2 | 3 | 3 | excluded_disagreement |
| pmv2::00038 | bezero;calyx | [{"agency": "bezero", "source_rating": "B", "tier": 2}, {"agency": "calyx", "source_rating": "Tier 3", "tier": 3}] | tie_unresolved | 2 | 3 | 3 | excluded_disagreement |
| pmv2::00039 | calyx;sylvera | [{"agency": "calyx", "source_rating": "Tier 3", "tier": 3}, {"agency": "calyx", "source_rating": "Tier 3", "tier": 3}, {"agency": "sylvera", "source_rating": NaN, "tier": 2}] | 3 | 3 | 3 | 3 | excluded_disagreement |
| pmv2::00043 | calyx;sylvera | [{"agency": "calyx", "source_rating": "Tier 2", "tier": 2}, {"agency": "calyx", "source_rating": "Tier 2", "tier": 2}, {"agency": "sylvera", "source_rating": NaN, "tier": 3}] | 2 | 2 | 2 | 3 | excluded_disagreement |
| pmv2::00044 | calyx;sylvera | [{"agency": "calyx", "source_rating": "Tier 3", "tier": 3}, {"agency": "sylvera", "source_rating": NaN, "tier": 2}] | tie_unresolved | 2 | 3 | 3 | excluded_disagreement |
| pmv2::00046 | calyx;sylvera | [{"agency": "calyx", "source_rating": "Tier 3", "tier": 3}, {"agency": "sylvera", "source_rating": NaN, "tier": 2}] | tie_unresolved | 2 | 3 | 3 | excluded_disagreement |
| pmv2::00047 | bezero;calyx | [{"agency": "bezero", "source_rating": "BB", "tier": 2}, {"agency": "calyx", "source_rating": "Tier 3", "tier": 3}, {"agency": "calyx", "source_rating": "Tier 3", "tier": 3}] | 3 | 3 | 3 | 3 | excluded_disagreement |
| pmv2::00048 | calyx;sylvera | [{"agency": "calyx", "source_rating": "Tier 3", "tier": 3}, {"agency": "calyx", "source_rating": "Tier 3", "tier": 3}, {"agency": "sylvera", "source_rating": "B", "tier": 2}] | 3 | 3 | 3 | 3 | excluded_disagreement |
| pmv2::00049 | calyx;sylvera | [{"agency": "calyx", "source_rating": "Tier 3", "tier": 3}, {"agency": "sylvera", "source_rating": "BB", "tier": 2}] | tie_unresolved | 2 | 3 | 3 | excluded_disagreement |
| pmv2::00050 | calyx;sylvera | [{"agency": "calyx", "source_rating": "Tier 2", "tier": 2}, {"agency": "calyx", "source_rating": "Tier 3", "tier": 3}, {"agency": "sylvera", "source_rating": NaN, "tier": 3}] | 3 | 3 | 3 | 3 | excluded_disagreement |
| pmv2::00059 | bezero;calyx;sylvera | [{"agency": "bezero", "source_rating": "BBB", "tier": 2}, {"agency": "calyx", "source_rating": "Tier 2", "tier": 2}, {"agency": "calyx", "source_rating": "Tier 2", "tier": 2}, {"agency": "sylvera", "source_rating": "C", "tier": 3}] | 2 | 2 | 2 | 3 | excluded_disagreement |
