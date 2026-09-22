# Validation-only performance improvement track (v3)

This track is an opt-in extension. It does not overwrite or invalidate v2 artifacts, and it does not promise that a preferred model will win.

Changes:

- Eight predefined candidates are evaluated for every centralized model family, with equal candidate counts.
- XGBoost and LightGBM candidates cover conservative depth, learning-rate, regularization, row/column sampling, and training-only class weighting.
- Class-balanced sample weights are calculated only from human training labels.
- Federated XGBoost has eight predefined candidates selected using human validation Macro-F1.
- Federated clients use one class-weight map calculated from the combined human training labels. Validation labels are not used.
- Cyclic federation rotates the starting client deterministically, reducing fixed agency-order bias.
- Every candidate is frozen separately. The selected policy records validation metrics and explicitly records that final test data was not accessed.

Run centralized/local commands with `--config ..\configs\experiment_execution_v3.json`.
Run federated candidate selection with `scripts\run_federated_search_v3.py`. Do not evaluate v3 on the old final test after using knowledge of its v2 results to design this extension; use nested validation or a genuinely new locked test set for unbiased confirmatory claims.
