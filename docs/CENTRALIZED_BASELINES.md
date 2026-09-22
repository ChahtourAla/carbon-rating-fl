# Common centralized baselines

`carbon_fl_xgboost.centralized_baselines` provides Logistic Regression, Random Forest, LightGBM, CatBoost, and XGBoost through one validation-only interface. Every candidate consumes the same Step 15 features transformed by the same already-fitted Step 16 human-training preprocessor and uses the Step 18 evaluator. Selection is validation Macro-F1, followed by validation accuracy and stable candidate ID. No test dataframe is accepted by the selection API.

`configs/centralized_baselines_smoke_v1.json` is deliberately small and cannot be used as a scientific result configuration. It uses seed 42, small estimator counts, no final-test access, and no preprocessing refit. CatBoost dense conversion uses float32 and fails before allocation above the configured element limit; other models preserve sparse matrices.

LightGBM and CatBoost are optional dependencies declared by the `baselines` package extra. Missing packages cause explicit errors instead of silently skipping a requested model. They were not installed during Step 20.

Completed validation runs can be persisted through the common Step 19 schema in a unique run directory. Full tuning and final-test evaluation remain blocked until the conflict policy, canonical splits, and per-seed preprocessing artifacts are approved.

## Validation-only model selection

`configs/centralized_model_selection_v1.json` defines four ordered candidates for every model family. Equal candidate counts prevent one family from receiving a larger search budget. Estimator and iteration counts remain between 100 and 200 for the tree ensembles; Logistic Regression is naturally cheaper per trial, and that runtime difference is explicitly accepted rather than hidden.

`run_validation_model_search` trains candidates in configuration order for a fixed seed. Every successful or failed trial receives its own non-overwriting directory, configuration, and Step 19 result. Selection uses validation Macro-F1, validation accuracy, then candidate ID. The selected configuration is saved and its model hash is frozen immediately. The search API accepts no test dataframe and its summary contains no test metrics.
