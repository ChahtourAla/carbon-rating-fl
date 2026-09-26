# V6 versus V5: descriptive final-test comparison

V5 uses 64/16/20 splits; V6 uses 75/10/15. Different test sets and teacher policies mean these differences do not isolate the effect of training size or establish statistical significance. Both aggregate five seeds; +/- denotes sample standard deviation across seeds. Reliability studies are validation-only and are excluded here.

| experiment_family     | method                             | partition           | v5 macro-F1       | v6 macro-F1       |   change (pp) |
|:----------------------|:-----------------------------------|:--------------------|:------------------|:------------------|--------------:|
| agency_federation     | fedxgb_bagging                     | agency              | 0.5485 +/- 0.0634 | 0.5273 +/- 0.0470 |         -2.13 |
| agency_federation     | fedxgb_cyclic                      | agency              | 0.5635 +/- 0.0542 | 0.5276 +/- 0.0404 |         -3.59 |
| cadt                  | final_confidence_reliability_aware | agency_with_cadt    | 0.5841 +/- 0.0218 | 0.5562 +/- 0.0371 |         -2.78 |
| cadt                  | human_filtered_cadt                | agency_with_cadt    | 0.4730 +/- 0.0421 | 0.5191 +/- 0.0539 |          4.61 |
| cadt                  | human_filtered_weighted_cadt       | agency_with_cadt    | 0.5110 +/- 0.0438 | 0.5409 +/- 0.0643 |          2.99 |
| cadt                  | human_only                         | agency_with_cadt    | 0.5796 +/- 0.0084 | 0.5870 +/- 0.0401 |          0.74 |
| cadt                  | human_raw_cadt                     | agency_with_cadt    | 0.5172 +/- 0.0294 | 0.5121 +/- 0.0268 |         -0.51 |
| cadt                  | human_weighted_cadt                | agency_with_cadt    | 0.5139 +/- 0.0486 | 0.5346 +/- 0.0595 |          2.06 |
| centralized           | catboost                           | centralized         | 0.6332 +/- 0.0705 | 0.6581 +/- 0.0540 |          2.49 |
| centralized           | lightgbm                           | centralized         | 0.6790 +/- 0.0198 | 0.6838 +/- 0.0309 |          0.48 |
| centralized           | logistic_regression                | centralized         | 0.6962 +/- 0.0310 | 0.7022 +/- 0.0437 |          0.6  |
| centralized           | random_forest                      | centralized         | 0.6960 +/- 0.0145 | 0.6954 +/- 0.0350 |         -0.06 |
| centralized           | xgboost                            | centralized         | 0.7009 +/- 0.0270 | 0.7279 +/- 0.0179 |          2.7  |
| controlled_federation | fedxgb_bagging                     | dirichlet_alpha_0_1 | 0.4334 +/- 0.1163 | 0.3803 +/- 0.2022 |         -5.3  |
| controlled_federation | fedxgb_bagging                     | dirichlet_alpha_0_5 | 0.5330 +/- 0.0902 | 0.5497 +/- 0.0642 |          1.67 |
| controlled_federation | fedxgb_bagging                     | dirichlet_alpha_1_0 | 0.5239 +/- 0.0638 | 0.5718 +/- 0.0570 |          4.8  |
| controlled_federation | fedxgb_bagging                     | iid                 | 0.6155 +/- 0.0413 | 0.6119 +/- 0.0322 |         -0.37 |
| controlled_federation | fedxgb_cyclic                      | dirichlet_alpha_0_1 | 0.4251 +/- 0.1267 | 0.3524 +/- 0.1854 |         -7.27 |
| controlled_federation | fedxgb_cyclic                      | dirichlet_alpha_0_5 | 0.5421 +/- 0.0858 | 0.5954 +/- 0.0505 |          5.33 |
| controlled_federation | fedxgb_cyclic                      | dirichlet_alpha_1_0 | 0.5152 +/- 0.0842 | 0.5866 +/- 0.0543 |          7.14 |
| controlled_federation | fedxgb_cyclic                      | iid                 | 0.6161 +/- 0.0322 | 0.6146 +/- 0.0468 |         -0.15 |
| local                 | bezero_local_xgboost               | agency_local        | 0.3927 +/- 0.0522 | 0.3888 +/- 0.0360 |         -0.39 |
| local                 | calyx_local_xgboost                | agency_local        | 0.5302 +/- 0.0419 | 0.5412 +/- 0.0392 |          1.1  |
| local                 | sylvera_local_xgboost              | agency_local        | 0.4745 +/- 0.0171 | 0.4742 +/- 0.0191 |         -0.03 |

Sources: artifacts\experiments_v5\missing_outputs_completion_20260923_194542\reports\final_test_mean_std.csv and artifacts\experiments_v6\complete_v6_20260925_200709\reports\final_test_mean_std.csv
