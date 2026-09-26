# V5, V6 and V7 final-test results

Each version has 120 evaluations across five seeds. V5: 64/16/20; V6: 75/10/15; V7: 70/13/17. Different test sets and v5 teacher policy mean cross-version differences are descriptive, not controlled improvements.

| experiment_family     | method                             | partition           | v5 macro-F1 (mean +/- SD)   | v6 macro-F1 (mean +/- SD)   | v7 macro-F1 (mean +/- SD)   |
|:----------------------|:-----------------------------------|:--------------------|:----------------------------|:----------------------------|:----------------------------|
| agency_federation     | fedxgb_bagging                     | agency              | 0.5485 +/- 0.0634           | 0.5273 +/- 0.0470           | 0.5529 +/- 0.0750           |
| agency_federation     | fedxgb_cyclic                      | agency              | 0.5635 +/- 0.0542           | 0.5276 +/- 0.0404           | 0.5542 +/- 0.0533           |
| cadt                  | final_confidence_reliability_aware | agency_with_cadt    | 0.5841 +/- 0.0218           | 0.5562 +/- 0.0371           | 0.5844 +/- 0.0197           |
| cadt                  | human_filtered_cadt                | agency_with_cadt    | 0.4730 +/- 0.0421           | 0.5191 +/- 0.0539           | 0.5111 +/- 0.0816           |
| cadt                  | human_filtered_weighted_cadt       | agency_with_cadt    | 0.5110 +/- 0.0438           | 0.5409 +/- 0.0643           | 0.5610 +/- 0.0736           |
| cadt                  | human_only                         | agency_with_cadt    | 0.5796 +/- 0.0084           | 0.5870 +/- 0.0401           | 0.5839 +/- 0.0223           |
| cadt                  | human_raw_cadt                     | agency_with_cadt    | 0.5172 +/- 0.0294           | 0.5121 +/- 0.0268           | 0.5303 +/- 0.0681           |
| cadt                  | human_weighted_cadt                | agency_with_cadt    | 0.5139 +/- 0.0486           | 0.5346 +/- 0.0595           | 0.5623 +/- 0.0276           |
| centralized           | catboost                           | centralized         | 0.6332 +/- 0.0705           | 0.6581 +/- 0.0540           | 0.6606 +/- 0.0421           |
| centralized           | lightgbm                           | centralized         | 0.6790 +/- 0.0198           | 0.6838 +/- 0.0309           | 0.6780 +/- 0.0401           |
| centralized           | logistic_regression                | centralized         | 0.6962 +/- 0.0310           | 0.7022 +/- 0.0437           | 0.6911 +/- 0.0450           |
| centralized           | random_forest                      | centralized         | 0.6960 +/- 0.0145           | 0.6954 +/- 0.0350           | 0.6863 +/- 0.0350           |
| centralized           | xgboost                            | centralized         | 0.7009 +/- 0.0270           | 0.7279 +/- 0.0179           | 0.7036 +/- 0.0351           |
| controlled_federation | fedxgb_bagging                     | dirichlet_alpha_0_1 | 0.4334 +/- 0.1163           | 0.3803 +/- 0.2022           | 0.3994 +/- 0.1355           |
| controlled_federation | fedxgb_bagging                     | dirichlet_alpha_0_5 | 0.5330 +/- 0.0902           | 0.5497 +/- 0.0642           | 0.6181 +/- 0.0749           |
| controlled_federation | fedxgb_bagging                     | dirichlet_alpha_1_0 | 0.5239 +/- 0.0638           | 0.5718 +/- 0.0570           | 0.5638 +/- 0.0558           |
| controlled_federation | fedxgb_bagging                     | iid                 | 0.6155 +/- 0.0413           | 0.6119 +/- 0.0322           | 0.6125 +/- 0.0296           |
| controlled_federation | fedxgb_cyclic                      | dirichlet_alpha_0_1 | 0.4251 +/- 0.1267           | 0.3524 +/- 0.1854           | 0.3816 +/- 0.1500           |
| controlled_federation | fedxgb_cyclic                      | dirichlet_alpha_0_5 | 0.5421 +/- 0.0858           | 0.5954 +/- 0.0505           | 0.5895 +/- 0.0802           |
| controlled_federation | fedxgb_cyclic                      | dirichlet_alpha_1_0 | 0.5152 +/- 0.0842           | 0.5866 +/- 0.0543           | 0.5569 +/- 0.0701           |
| controlled_federation | fedxgb_cyclic                      | iid                 | 0.6161 +/- 0.0322           | 0.6146 +/- 0.0468           | 0.6141 +/- 0.0266           |
| local                 | bezero_local_xgboost               | agency_local        | 0.3927 +/- 0.0522           | 0.3888 +/- 0.0360           | 0.3967 +/- 0.0672           |
| local                 | calyx_local_xgboost                | agency_local        | 0.5302 +/- 0.0419           | 0.5412 +/- 0.0392           | 0.5586 +/- 0.0323           |
| local                 | sylvera_local_xgboost              | agency_local        | 0.4745 +/- 0.0171           | 0.4742 +/- 0.0191           | 0.4753 +/- 0.0076           |

Recommendation: use v7 as the single main reporting protocol if adopting the final 70/13/17 design, not because it wins the test comparison. State that split ratios were explored after earlier results were observed. Do not claim independent confirmation or superior CADT performance over human-only: the v7 mean gap is only 0.000465, with lower accuracy for CADT. Centralized XGBoost remains the strongest v7 baseline. V6 has the highest observed centralized XGBoost score across versions; that does not establish the best experimental protocol.
