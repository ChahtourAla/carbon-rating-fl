# Label mapping report

Mapping version: `label_harmonization_v1`

## Agency summary

| Agency | Raw | Retained | Excluded | Unmapped | Tier 1 | Tier 2 | Tier 3 |
|---|---:|---:|---:|---:|---:|---:|---:|
| bezero | 629 | 629 | 0 | 0 | 73 | 409 | 147 |
| calyx | 1027 | 1007 | 20 | 0 | 119 | 386 | 502 |
| sylvera | 3412 | 3168 | 244 | 0 | 52 | 2012 | 1104 |

## Mapping details

| Agency | Field | Original rating | Normalized rating | Common tier | Rule | Status | Raw field count | Selected count |
|---|---|---|---|---|---|---|---:|---:|
| bezero | rating_headline | A | A | Tier 1 | letter_scale_grouping_v1 | retained | 55 | 55 |
| bezero | rating_headline | AA | AA | Tier 1 | letter_scale_grouping_v1 | retained | 16 | 16 |
| bezero | rating_headline | AAA | AAA | Tier 1 | letter_scale_grouping_v1 | retained | 2 | 2 |
| bezero | rating_headline | B | B | Tier 2 | letter_scale_grouping_v1 | retained | 237 | 237 |
| bezero | rating_headline | BB | BB | Tier 2 | letter_scale_grouping_v1 | retained | 99 | 99 |
| bezero | rating_headline | BBB | BBB | Tier 2 | letter_scale_grouping_v1 | retained | 73 | 73 |
| bezero | rating_headline | C | C | Tier 3 | letter_scale_grouping_v1 | retained | 125 | 125 |
| bezero | rating_headline | D | D | Tier 3 | letter_scale_grouping_v1 | retained | 22 | 22 |
| bezero | rating_headline | <MISSING> | __MISSING__ | — | missing_rating_exclusion_v1 | excluded | 0 | 0 |
| calyx | ghg_rating | Analyzed, not rated | ANALYZED, NOT RATED | — | calyx_unrated_exclusion_v1 | excluded | 20 | 20 |
| calyx | ghg_rating | Tier 1 | TIER 1 | Tier 1 | calyx_direct_tier_v1 | retained | 119 | 119 |
| calyx | ghg_rating | Tier 2 | TIER 2 | Tier 2 | calyx_direct_tier_v1 | retained | 386 | 386 |
| calyx | ghg_rating | Tier 3 | TIER 3 | Tier 3 | calyx_direct_tier_v1 | retained | 502 | 502 |
| calyx | ghg_rating | <MISSING> | __MISSING__ | — | missing_rating_exclusion_v1 | excluded | 0 | 0 |
| sylvera | latest_rating_range_min | A | A | Tier 1 | sylvera_range_min_fallback_v1 | retained | 0 | 0 |
| sylvera | latest_rating_range_min | AA | AA | Tier 1 | sylvera_range_min_fallback_v1 | retained | 0 | 0 |
| sylvera | latest_rating_range_min | AAA | AAA | Tier 1 | sylvera_range_min_fallback_v1 | retained | 0 | 0 |
| sylvera | latest_rating_range_min | B | B | Tier 2 | sylvera_range_min_fallback_v1 | retained | 823 | 823 |
| sylvera | latest_rating_range_min | BB | BB | Tier 2 | sylvera_range_min_fallback_v1 | retained | 787 | 787 |
| sylvera | latest_rating_range_min | BBB | BBB | Tier 2 | sylvera_range_min_fallback_v1 | retained | 69 | 69 |
| sylvera | latest_rating_range_min | C | C | Tier 3 | sylvera_range_min_fallback_v1 | retained | 417 | 417 |
| sylvera | latest_rating_range_min | D | D | Tier 3 | sylvera_range_min_fallback_v1 | retained | 398 | 398 |
| sylvera | latest_rating_range_min | <MISSING> | __MISSING__ | — | missing_rating_exclusion_v1 | excluded | 918 | 244 |
| sylvera | latest_rating_score | A | A | Tier 1 | sylvera_score_letter_grouping_v1 | retained | 46 | 46 |
| sylvera | latest_rating_score | AA | AA | Tier 1 | sylvera_score_letter_grouping_v1 | retained | 6 | 6 |
| sylvera | latest_rating_score | AAA | AAA | Tier 1 | sylvera_score_letter_grouping_v1 | retained | 0 | 0 |
| sylvera | latest_rating_score | B | B | Tier 2 | sylvera_score_letter_grouping_v1 | retained | 125 | 125 |
| sylvera | latest_rating_score | BB | BB | Tier 2 | sylvera_score_letter_grouping_v1 | retained | 90 | 90 |
| sylvera | latest_rating_score | BBB | BBB | Tier 2 | sylvera_score_letter_grouping_v1 | retained | 118 | 118 |
| sylvera | latest_rating_score | C | C | Tier 3 | sylvera_score_letter_grouping_v1 | retained | 167 | 167 |
| sylvera | latest_rating_score | D | D | Tier 3 | sylvera_score_letter_grouping_v1 | retained | 122 | 122 |
| sylvera | latest_rating_score | <MISSING> | __MISSING__ | — | sylvera_try_range_min_v1 | excluded | 2738 | 0 |
