# Run Inventory

## Scope

This inventory covers the current CADT-aware fixed-plan FL result sources in this repository.
It focuses on `artifacts/plans`, `artifacts/trial_plan_runs`, current direct-run artifact files, and the current split summary files under `data`.

## Summary

- Plan JSON files found: `19`
- Trial-plan run folders found: `34`
- Run folders with `summary.csv`: `34`
- Run folders with `best_run.json`: `34`
- Run folders with `report.md`: `34`

## Result Families Available For Analysis

- IID fixed-plan runs: `8`
- Dirichlet fixed-plan runs: `8`
- Agency fixed-plan runs: `18`
- Agency family includes human-only, human+CADT, CADT-lite, and CADT-lite refinement runs.

## Current Standalone Result Files

- `metrics_history.csv`: not present
- `final_test_metrics.json`: not present
- `run_summary.json`: not present
- `split_summary.json`: present
- `agency_split_summary.json`: present

## Plan JSON Files

- `agency_all_human_50_trials_seed42_r50.json`
- `agency_all_human_cadt_50_trials_seed42_r50.json`
- `agency_all_human_cadt_lite_50_trials_seed42_r50.json`
- `agency_all_human_cadt_lite_reliability_participation_refine_v1_50_trials_seed123_r50.json`
- `agency_all_human_cadt_lite_reliability_participation_v1_50_trials_seed42_r50.json`
- `agency_bezero_50_trials_seed42_r50.json`
- `agency_bezero_cadt_50_trials_seed42_r50.json`
- `agency_bezero_sylvera_50_trials_seed42_r50.json`
- `agency_bezero_sylvera_cadt_50_trials_seed42_r50.json`
- `agency_calyx_50_trials_seed42_r50.json`
- `agency_calyx_bezero_50_trials_seed42_r50.json`
- `agency_calyx_bezero_cadt_50_trials_seed42_r50.json`
- `agency_calyx_cadt_50_trials_seed42_r50.json`
- `agency_calyx_sylvera_50_trials_seed42_r50.json`
- `agency_calyx_sylvera_cadt_50_trials_seed42_r50.json`
- `agency_sylvera_50_trials_seed42_r50.json`
- `agency_sylvera_cadt_50_trials_seed42_r50.json`
- `dirichlet_a1_50_trials_seed42_r50.json`
- `iid_50_trials_seed42_r50.json`

## Trial-Plan Run Folders

- `agency_all_human_3_nodes_r50` | summary.csv=true | best_run.json=true | report.md=true
- `agency_all_human_cadt_4_nodes_r50` | summary.csv=true | best_run.json=true | report.md=true
- `agency_all_human_cadt_lite_4_nodes_r50` | summary.csv=true | best_run.json=true | report.md=true
- `agency_all_human_cadt_lite_reliability_participation_refine_v1_4_nodes_seed123_r50` | summary.csv=true | best_run.json=true | report.md=true
- `agency_all_human_cadt_lite_reliability_participation_v1_4_nodes_seed42_r50` | summary.csv=true | best_run.json=true | report.md=true
- `agency_bezero_1_node_r50` | summary.csv=true | best_run.json=true | report.md=true
- `agency_bezero_cadt_2_nodes_r50` | summary.csv=true | best_run.json=true | report.md=true
- `agency_bezero_sylvera_2_nodes_r50` | summary.csv=true | best_run.json=true | report.md=true
- `agency_bezero_sylvera_cadt_3_nodes_r50` | summary.csv=true | best_run.json=true | report.md=true
- `agency_cadt_lite_reliability_smoke` | summary.csv=true | best_run.json=true | report.md=true
- `agency_calyx_1_node_r50` | summary.csv=true | best_run.json=true | report.md=true
- `agency_calyx_bezero_2_nodes_r50` | summary.csv=true | best_run.json=true | report.md=true
- `agency_calyx_bezero_cadt_3_nodes_r50` | summary.csv=true | best_run.json=true | report.md=true
- `agency_calyx_cadt_2_nodes_r50` | summary.csv=true | best_run.json=true | report.md=true
- `agency_calyx_sylvera_2_nodes_r50` | summary.csv=true | best_run.json=true | report.md=true
- `agency_calyx_sylvera_cadt_3_nodes_r50` | summary.csv=true | best_run.json=true | report.md=true
- `agency_sylvera_1_node_r50` | summary.csv=true | best_run.json=true | report.md=true
- `agency_sylvera_cadt_2_nodes_r50` | summary.csv=true | best_run.json=true | report.md=true
- `dirichlet_a1_1_node_r50` | summary.csv=true | best_run.json=true | report.md=true
- `dirichlet_a1_2_nodes_r50` | summary.csv=true | best_run.json=true | report.md=true
- `dirichlet_a1_3_nodes_r50` | summary.csv=true | best_run.json=true | report.md=true
- `dirichlet_a1_4_nodes_r50` | summary.csv=true | best_run.json=true | report.md=true
- `dirichlet_a1_5_nodes_r50` | summary.csv=true | best_run.json=true | report.md=true
- `dirichlet_a1_6_nodes_r50` | summary.csv=true | best_run.json=true | report.md=true
- `dirichlet_a1_7_nodes_r50` | summary.csv=true | best_run.json=true | report.md=true
- `dirichlet_a1_8_nodes_r50` | summary.csv=true | best_run.json=true | report.md=true
- `iid_1_node_r50` | summary.csv=true | best_run.json=true | report.md=true
- `iid_2_nodes_r50` | summary.csv=true | best_run.json=true | report.md=true
- `iid_3_nodes_r50` | summary.csv=true | best_run.json=true | report.md=true
- `iid_4_nodes_r50` | summary.csv=true | best_run.json=true | report.md=true
- `iid_5_nodes_r50` | summary.csv=true | best_run.json=true | report.md=true
- `iid_6_nodes_r50` | summary.csv=true | best_run.json=true | report.md=true
- `iid_7_nodes_r50` | summary.csv=true | best_run.json=true | report.md=true
- `iid_8_nodes_r50` | summary.csv=true | best_run.json=true | report.md=true

## Notes

- This audit ignores older deleted workflows and focuses only on the current fixed-plan CADT-aware structure that still exists in the repository.
- `data/split_summary.json` and `data/agency_split_summary.json` are available and can be used later for CADT reliability and participation analysis.
- Direct-run root artifact files are currently not present, so the available analysis set is centered on fixed trial-plan runs.
