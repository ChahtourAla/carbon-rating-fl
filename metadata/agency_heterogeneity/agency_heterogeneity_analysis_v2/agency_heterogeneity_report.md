# Agency heterogeneity analysis: agency_heterogeneity_analysis_v2

Missing values are reported separately and are never converted to zero.

## Agency counts

| agency | raw_rows | mapped_rows | unique_projects | training_rows | training_rows_status |
| --- | --- | --- | --- | --- | --- |
| calyx | 1027 | 1007 | 876 | NA | available_in_training_by_seed_table |
| bezero | 629 | 629 | 629 | NA | available_in_training_by_seed_table |
| sylvera | 3412 | 3168 | 2655 | NA | available_in_training_by_seed_table |

## Date coverage

| agency | total_rows | date_present_rows | date_valid_rows | date_invalid_rows | date_missing_rows | valid_date_coverage |
| --- | --- | --- | --- | --- | --- | --- |
| calyx | 1007 | 1007 | 1007 | 0 | 0 | 1.0 |
| bezero | 629 | 629 | 629 | 0 | 0 | 1.0 |
| sylvera | 3168 | 3168 | 3168 | 0 | 0 | 1.0 |

## Shared projects and rating disagreement

| agency_a | agency_b | shared_projects | rating_disagreements | disagreement_rate |
| --- | --- | --- | --- | --- |
| bezero | calyx | 271 | 171 | 0.6309963099630996 |
| bezero | sylvera | 300 | 195 | 0.65 |
| calyx | sylvera | 539 | 304 | 0.5640074211502782 |

## Agency training counts by seed

| seed | agency | training_rows | training_projects |
| --- | --- | --- | --- |
| 42 | calyx | 447 | 447 |
| 42 | bezero | 344 | 344 |
| 42 | sylvera | 1552 | 1552 |
| 123 | calyx | 416 | 416 |
| 123 | bezero | 331 | 331 |
| 123 | sylvera | 1575 | 1575 |
| 2026 | calyx | 440 | 440 |
| 2026 | bezero | 350 | 350 |
| 2026 | sylvera | 1544 | 1544 |
| 777 | calyx | 438 | 438 |
| 777 | bezero | 360 | 360 |
| 777 | sylvera | 1545 | 1545 |
| 1001 | calyx | 408 | 408 |
| 1001 | bezero | 336 | 336 |
| 1001 | sylvera | 1554 | 1554 |

## Agency training Tier distributions

| seed | agency | tier | count | proportion |
| --- | --- | --- | --- | --- |
| 42 | calyx | Tier 1 | 57 | 0.1275167785234899 |
| 42 | calyx | Tier 2 | 214 | 0.4787472035794183 |
| 42 | calyx | Tier 3 | 176 | 0.3937360178970917 |
| 42 | bezero | Tier 1 | 37 | 0.1075581395348837 |
| 42 | bezero | Tier 2 | 218 | 0.6337209302325582 |
| 42 | bezero | Tier 3 | 89 | 0.2587209302325581 |
| 42 | sylvera | Tier 1 | 21 | 0.0135309278350515 |
| 42 | sylvera | Tier 2 | 981 | 0.6320876288659794 |
| 42 | sylvera | Tier 3 | 550 | 0.3543814432989691 |
| 123 | calyx | Tier 1 | 55 | 0.1322115384615384 |
| 123 | calyx | Tier 2 | 202 | 0.4855769230769231 |
| 123 | calyx | Tier 3 | 159 | 0.3822115384615384 |
| 123 | bezero | Tier 1 | 39 | 0.1178247734138972 |
| 123 | bezero | Tier 2 | 204 | 0.6163141993957704 |
| 123 | bezero | Tier 3 | 88 | 0.2658610271903323 |
| 123 | sylvera | Tier 1 | 22 | 0.0139682539682539 |
| 123 | sylvera | Tier 2 | 1011 | 0.6419047619047619 |
| 123 | sylvera | Tier 3 | 542 | 0.3441269841269841 |
| 2026 | calyx | Tier 1 | 54 | 0.1227272727272727 |
| 2026 | calyx | Tier 2 | 202 | 0.4590909090909091 |
| 2026 | calyx | Tier 3 | 184 | 0.4181818181818181 |
| 2026 | bezero | Tier 1 | 41 | 0.1171428571428571 |
| 2026 | bezero | Tier 2 | 215 | 0.6142857142857143 |
| 2026 | bezero | Tier 3 | 94 | 0.2685714285714285 |
| 2026 | sylvera | Tier 1 | 22 | 0.0142487046632124 |
| 2026 | sylvera | Tier 2 | 991 | 0.6418393782383419 |
| 2026 | sylvera | Tier 3 | 531 | 0.3439119170984456 |
| 777 | calyx | Tier 1 | 54 | 0.1232876712328767 |
| 777 | calyx | Tier 2 | 202 | 0.4611872146118721 |
| 777 | calyx | Tier 3 | 182 | 0.4155251141552511 |
| 777 | bezero | Tier 1 | 40 | 0.1111111111111111 |
| 777 | bezero | Tier 2 | 222 | 0.6166666666666667 |
| 777 | bezero | Tier 3 | 98 | 0.2722222222222222 |
| 777 | sylvera | Tier 1 | 21 | 0.0135922330097087 |
| 777 | sylvera | Tier 2 | 991 | 0.6414239482200648 |
| 777 | sylvera | Tier 3 | 533 | 0.3449838187702265 |
| 1001 | calyx | Tier 1 | 53 | 0.1299019607843137 |
| 1001 | calyx | Tier 2 | 183 | 0.4485294117647059 |
| 1001 | calyx | Tier 3 | 172 | 0.4215686274509804 |
| 1001 | bezero | Tier 1 | 39 | 0.1160714285714285 |
| 1001 | bezero | Tier 2 | 198 | 0.5892857142857143 |
| 1001 | bezero | Tier 3 | 99 | 0.2946428571428571 |
| 1001 | sylvera | Tier 1 | 20 | 0.0128700128700128 |
| 1001 | sylvera | Tier 2 | 1009 | 0.6492921492921493 |
| 1001 | sylvera | Tier 3 | 525 | 0.3378378378378378 |

## Raw tables

All distributions and missingness values are available in the paired CSV and JSON files in this directory.
