# Development workflow and final-test gate

The workflow is separated into four stages configured by [`configs/development_workflow_v1.json`](../configs/development_workflow_v1.json):

1. `prepare_experiment_data.py` creates locked, integrity-checked data assignments. It currently stops because the project-level target policy is not approved.
2. `run_trial_plan.py` tunes using training and human-only validation. It saves candidate models and never loads or records final-test metrics.
3. `freeze_selected_configuration.py` selects by validation Macro-F1, then validation accuracy, then the lowest trial ID. It records hashes for the selected model and configuration.
4. `evaluate_frozen_final_test.py` is the only new command allowed to read the test loader. It requires the frozen artifact, verifies the model hash and frozen run settings, and writes a versioned access log with the final metrics.

The final test loader fails before reading data when the artifact is missing, malformed, changed, or inconsistent with the requested run configuration. Development summaries, recommendations, intermediate comparisons, and CADT parameter correlations use validation metrics only.

Final-test plotting and HTML-report commands also require `--frozen-config`; they cannot be used as unguarded development analysis commands.

Historical trial folders containing test metrics are preserved but must not be used for new tuning or selection.
