# Leakage-safe preprocessing

`configs/preprocessing_v1.json` defines the single preprocessing policy used by centralized, local, federated, and CADT transformations. `carbon_fl_xgboost.preprocessing` uses the exact Step 15 feature order, median numeric imputation, standard scaling, most-frequent categorical imputation, and one-hot encoding. Unknown categories are ignored, producing an all-zero block for that field; validation, test, and CADT therefore cannot expand the vocabulary.

Only a human training split may call the fit API. Provenance columns are inspected before feature selection and fitting fails on validation, test, CADT, or pseudo-labeled input. All other datasets use `transform_with_fitted_preprocessor`.

The command `python scripts/fit_preprocessor.py --human-training-csv <path> --seed <seed> --artifact-version <version>` writes a non-overwriting bundle under `metadata/preprocessing_artifacts/<version>/seed_<seed>/`. It saves the fitted object, ordered input names, encoded output names, training-derived numeric statistics, categorical vocabularies, and artifact SHA-256.

Real artifacts are intentionally not generated until the conflict-resolution policy is approved and the canonical per-seed human splits exist.
