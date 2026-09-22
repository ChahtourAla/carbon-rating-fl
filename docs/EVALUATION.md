# Common multiclass evaluation

`configs/evaluation_v1.json` fixes the order `Tier 1`, `Tier 2`, `Tier 3`, the zero-division policy, and three explicit input formats. `carbon_fl_xgboost.evaluation.evaluate_multiclass` computes the common metrics for every model family without loading data or fitting anything.

Callers must declare `encoded` (`0/1/2`), `tier_name`, or `tier_number` (`1/2/3`). This prevents the overlapping numbers 1 and 2 from being silently interpreted under the wrong convention. Macro and per-tier metrics always include all three tiers. Balanced accuracy follows scikit-learn's standard definition: mean recall across classes present in the true labels.

The structured result is JSON-native. `flatten_evaluation_metrics` creates a single CSV-compatible row, storing the confusion matrix and absent-class conditions as JSON strings. Missing true or predicted classes are listed explicitly and receive zero precision/recall/F1 where the configured zero-division rule applies.
