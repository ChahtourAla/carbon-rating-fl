# README for paper writing

All final-test tables come from frozen configurations evaluated exactly once. Reliability-component and coefficient-sensitivity outputs are validation-only.

## Data and Problem Definition
Use the repository's versioned dataset manifest, label-mapping report, feature report, and agency-heterogeneity analysis. This package does not duplicate raw data.

## Experimental Protocol
Use `final_evaluation_manifest_v7.json`, `final_test_access_manifest.json`, and the completion report to document seeds, frozen configurations, hashes, and one-time test access.

## Methods
Use the comparison-table method names together with the maintained repository configurations. Do not infer methodology from metric tables alone.

## CADT Method
Use `reliability_component_ablations_*`, `coefficient_sensitivity_*`, and `comparison_tables/cadt_ablation_table.*`. Reliability studies are validation-only.

## Experimental Results
Use `final_test_mean_std.csv` as the authoritative aggregate table, `final_test_all_seed_results.csv` for raw seed results, and the files in `comparison_tables/` and `figures/` for paper presentation.

## Discussion
Interpret the actual v7 tables, uncertainty across seeds, and tier-coverage warnings. Do not assume a method improves performance before examining these results.

## Limitations
State that five seeds are used, final-test access is complete, small mean differences must not be overstated, agency labels are not environmental ground truth, and the reliability indicators are metadata heuristics.
