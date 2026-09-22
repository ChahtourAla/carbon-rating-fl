# Common experiment-result schema

`configs/experiment_result_schema_v1.json` defines the required record for every revised experiment run. `carbon_fl_xgboost.experiment_result` builds and validates strict JSON records, reuses the repository's Git provenance and versioned run-directory helpers, and refuses to overwrite an existing result.

Results contain dataset and protocol identity, resolved configuration, seed and scenario details, partition/CADT/teacher settings, hyperparameters, reconciled split and tier counts, common validation metrics, authorized final-test metrics when applicable, artifact paths, runtime, software versions, and success or failure details.

Final-test metrics are rejected unless the record contains a frozen-configuration path and authorization timestamp. A result directory must first be reserved so it contains `provenance.json`; the validated record is then written once as `experiment_result.json`.

Historical output files are preserved but do not conform automatically. Revised experiment runners must migrate to this writer before their results can be included in new comparisons.
