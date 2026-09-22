# Validation-only federated model selection

`configs/federated_model_selection_v1.json` defines the development-time selection contract. Centralized human-only validation may be evaluated after each federated round. Macro-F1 selects the best round; validation accuracy and then the earliest round are deterministic tie-breakers. Final-test fields are rejected from histories and selected configurations.

Best-model tracking starts at the first trained round. `minimum_rounds_before_stopping` controls only when patience may terminate training; it does not suppress earlier improvements. This prevents a strong early model from being replaced merely because it occurred before the stopping window.

Each completed run writes the per-round validation history as CSV and JSON, the exact resolved run configuration, a selected-configuration record, the best-round model, and a hash-protected frozen configuration. These files are create-only. The final-test loader remains unavailable until that frozen artifact is explicitly supplied to the separate final-evaluation stage.

The integration test performs a validation-only federated loop and freezes its best model in a temporary repository where no test file exists.
