# Comparison Tables

## What These Tables Show

- `table_iid_node_comparison.csv`: one best-run row for each IID node count.
- `table_dirichlet_node_comparison.csv`: one best-run row for each Dirichlet node count.
- `table_agency_scenarios.csv`: all non-smoke agency scenario best runs, including human-only, raw CADT, CADT-lite, and refinement runs.
- `table_cadt_ablation.csv`: the main CADT comparison table. It shows the best representative rows for human-only agency, human + raw CADT, human + CADT-lite, and human + CADT-lite refinement.
- `table_final_recommended_runs.csv`: the strongest candidate runs across the main families, plus one overall recommended run.

## How To Read The Main Metrics

- `best_val_accuracy` and `best_val_f1_macro` show the best validation performance reached during FL rounds.
- `final_test_accuracy` and `final_test_f1_macro` show the final human-only test performance.
- `val_test_gap_accuracy` and `val_test_gap_f1_macro` show the difference between validation and final test. Smaller gaps usually mean less overfitting.

## Important Notes

- These tables use the current fixed-plan results only.
- Smoke runs are excluded from the main comparison tables.
- The recommended table prefers strong final test F1-macro with a smaller validation-test gap, not just the highest validation score alone.
