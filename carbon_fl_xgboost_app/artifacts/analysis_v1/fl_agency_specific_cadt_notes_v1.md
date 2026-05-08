# Agency-Specific CADT FL Comparison

## What This Comparison Covers

- human-only agency mode
- old global CADT augmentation mode
- current CADT-lite mode
- new agency-specific CADT augmentation mode

## Metric Policy

- model selection uses validation metrics only
- final test metrics remain human-only
- the same run summary fields are used across all compared modes

## Fairness Status

- structurally comparable across the selected runs: `True`
- all runs completed the requested `50`-trial fixed plan: `False`

## Important Note

- The comparison files were generated successfully, but at least one selected run is not yet a full fixed-plan run.
- This is still useful for workflow verification.
- For the final research comparison, rerun the incomplete mode(s) with the full fixed-plan commands below.

## Output Files

- `artifacts/analysis_v1/fl_agency_specific_cadt_results_v1.csv`
- `artifacts/analysis_v1/fl_agency_specific_cadt_summary_v1.csv`

## How To Read The Summary

- `rank_by_final_test_f1_macro` is the main ordering for final human-only test performance.
- `rank_by_best_val_f1_macro` shows which mode looked best during validation-based selection.
- `direct_comparison_ready=true` means the mode is ready for final side-by-side comparison under the requested fixed-plan settings.