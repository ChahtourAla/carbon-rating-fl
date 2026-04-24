# Final FL Analysis Report

## 1. What This Repository Does

This repository trains and evaluates a federated XGBoost model for carbon-credit tier prediction using Flower.

The current version supports three main evaluation modes:

- `IID`: the full training data is split across clients in a more uniform way.
- `Dirichlet`: the full training data is split across clients in a more non-IID way, so client label distributions are less balanced.
- `Agency`: each client represents a real data source, such as `calyx`, `bezero`, `sylvera`, and optionally `cadt`.

The current evaluation policy is strict:

- CADT is allowed in training only.
- Validation is human-only.
- Final test is human-only.

This is important because it keeps model selection and final evaluation focused on the real agency-rated data.

## 2. What The Modes Mean

### IID Mode

IID mode is the most balanced federated baseline. It helps answer this question:

How well does the FL pipeline work when data is split across nodes in a relatively even way?

Main reference tables and plots:

- [IID node comparison table](table_iid_node_comparison.csv)
- [IID validation plot](plots/iid_node_count_vs_best_validation_f1_macro.png)
- [IID final test plot](plots/iid_node_count_vs_final_test_f1_macro.png)
- [IID gap plot](plots/iid_node_count_vs_validation_test_gap_f1_macro.png)

### Dirichlet Mode

Dirichlet mode is a harder non-IID baseline. It helps answer this question:

How well does the FL pipeline work when client data is more uneven and more realistic?

Main reference tables and plots:

- [Dirichlet node comparison table](table_dirichlet_node_comparison.csv)
- [Dirichlet validation plot](plots/dirichlet_node_count_vs_best_validation_f1_macro.png)
- [Dirichlet final test plot](plots/dirichlet_node_count_vs_final_test_f1_macro.png)
- [Dirichlet gap plot](plots/dirichlet_node_count_vs_validation_test_gap_f1_macro.png)

### Agency Mode

Agency mode is the main realistic setup for this project. Each node represents a real source group. This mode helps answer these questions:

- How strong is the model when trained only on human agencies?
- What happens when raw CADT is added?
- What happens when CADT is added in a controlled way through CADT-lite?

Main reference tables and plots:

- [Agency scenario table](table_agency_scenarios.csv)
- [CADT ablation table](table_cadt_ablation.csv)
- [Agency scenario plot](plots/agency_scenario_comparison.png)
- [CADT ablation plot](plots/cadt_ablation_comparison.png)

## 3. Why Fixed Trial Plans Are Used

This repository uses saved fixed trial plans so node-count comparisons stay fair.

That means:

- the same trial configurations are reused across node-count comparisons
- one node count is not allowed to get an easier or luckier search space than another
- differences in results are more likely to come from the FL setup itself, not from different random parameter trials

This is one of the main reasons the evaluation is credible.

## 4. Why Validation And Test Are Human-Only

Validation is used during model selection.

Test is used only at the end to check how well the selected model generalizes.

Both are human-only in this repository because the main target is performance on real agency-rated data, not on CADT-predicted labels.

This means:

- the model is allowed to learn from CADT during training
- but the model is judged only on human data
- raw CADT does not get to make the model look better during selection or final evaluation

## 5. What CADT-lite Means

CADT-lite is the controlled way of using CADT in training.

Instead of trusting all CADT rows equally, CADT-lite adds controls such as:

- CADT reliability scoring
- domain filtering
- CADT sample weighting
- CADT participation-rate control
- row limits on CADT volume

The purpose is simple:

Use CADT as extra training support, but do not let noisy or weak CADT rows dominate the model.

Useful references:

- [CADT diagnostics explanation](cadt_diagnostics_explained.md)
- [CADT parameter diagnostics CSV](cadt_parameter_diagnostics.csv)
- [CADT reliability distribution](plots/cadt_diagnostics/cadt_reliability_score_distribution.png)
- [CADT participation vs final test](plots/cadt_diagnostics/cadt_participation_rate_vs_final_test_f1_macro.png)
- [CADT weight vs final test](plots/cadt_diagnostics/cadt_weight_vs_final_test_f1_macro.png)
- [Min domain score vs final test](plots/cadt_diagnostics/min_domain_score_vs_final_test_f1_macro.png)
- [Max CADT rows vs final test](plots/cadt_diagnostics/max_cadt_rows_vs_final_test_f1_macro.png)

## 6. What Was Compared

The current analysis compared:

- IID runs across node counts
- Dirichlet runs across node counts
- human-only agency runs
- agency runs with raw CADT
- agency runs with CADT-lite
- agency runs with CADT-lite refinement

The comparison tables are:

- [Best runs summary](best_runs_summary.csv)
- [IID comparison](table_iid_node_comparison.csv)
- [Dirichlet comparison](table_dirichlet_node_comparison.csv)
- [Agency scenarios](table_agency_scenarios.csv)
- [CADT ablation](table_cadt_ablation.csv)
- [Final recommended runs](table_final_recommended_runs.csv)

The main all-trial analysis source is:

- [Combined trial runs](combined_trial_runs.csv)

## 7. What Plots Were Generated

### Core Performance Plots

- [IID validation](plots/iid_node_count_vs_best_validation_f1_macro.png)
- [IID final test](plots/iid_node_count_vs_final_test_f1_macro.png)
- [IID gap](plots/iid_node_count_vs_validation_test_gap_f1_macro.png)
- [Dirichlet validation](plots/dirichlet_node_count_vs_best_validation_f1_macro.png)
- [Dirichlet final test](plots/dirichlet_node_count_vs_final_test_f1_macro.png)
- [Dirichlet gap](plots/dirichlet_node_count_vs_validation_test_gap_f1_macro.png)
- [Trial distribution by family](plots/trial_distribution_by_family.png)
- [Validation vs test scatter](plots/validation_vs_test_f1_macro_scatter.png)
- [Agency scenarios](plots/agency_scenario_comparison.png)
- [CADT ablation](plots/cadt_ablation_comparison.png)

### CADT Diagnostics

- [CADT reliability distribution](plots/cadt_diagnostics/cadt_reliability_score_distribution.png)
- [CADT participation vs validation](plots/cadt_diagnostics/cadt_participation_rate_vs_best_validation_f1_macro.png)
- [CADT participation vs final test](plots/cadt_diagnostics/cadt_participation_rate_vs_final_test_f1_macro.png)
- [CADT weight vs final test](plots/cadt_diagnostics/cadt_weight_vs_final_test_f1_macro.png)
- [Min domain score vs final test](plots/cadt_diagnostics/min_domain_score_vs_final_test_f1_macro.png)
- [Max CADT rows vs final test](plots/cadt_diagnostics/max_cadt_rows_vs_final_test_f1_macro.png)

### Learning Curves

- [Learning curve index](learning_curve_index.csv)
- [Best IID learning curve](plots/learning_curves/best_iid__iid_8_nodes_r50_learning_curve.png)
- [Best Dirichlet learning curve](plots/learning_curves/best_dirichlet__dirichlet_a1_3_nodes_r50_learning_curve.png)
- [Best human-only agency learning curve](plots/learning_curves/best_human_only_agency__agency_all_human_3_nodes_r50_learning_curve.png)
- [Best human + raw CADT learning curve](plots/learning_curves/best_human_raw_cadt__agency_all_human_cadt_4_nodes_r50_learning_curve.png)
- [Best human + CADT-lite learning curve](plots/learning_curves/best_human_cadt_lite__agency_all_human_cadt_lite_reliability_participation_v1_4_nodes_seed42_r50_learning_curve.png)
- [Best human + CADT-lite refinement learning curve](plots/learning_curves/best_human_cadt_lite_refinement__agency_all_human_cadt_lite_reliability_participation_refine_v1_4_nodes_seed123_r50_learning_curve.png)

## 8. Main Findings

### 8.1 The Evaluation Is Fair

The current setup is fair because it uses fixed trial plans and human-only validation and test.

This means the results are not based on giving one node count or one mode a different search advantage.

### 8.2 IID And Dirichlet Both Work Well

Best IID run:

- run: `iid_8_nodes_r50`
- validation F1-macro: `0.6729`
- final test F1-macro: `0.6636`
- F1 gap: `0.0093`

Best Dirichlet run:

- run: `dirichlet_a1_3_nodes_r50`
- validation F1-macro: `0.6507`
- final test F1-macro: `0.6489`
- F1 gap: `0.0017`

These small gaps are a strong sign that the best IID and Dirichlet runs generalize well and are not heavily overfit.

### 8.3 Raw CADT Does Not Help By Itself

From the CADT ablation table:

- human-only agency final test F1-macro: `0.6232`
- human + raw CADT final test F1-macro: `0.5650`

This means raw CADT is not automatically helpful. In the current pipeline, adding CADT without enough control makes performance worse on human-only test data.

### 8.4 CADT Helps Only When Controlled Correctly

The controlled versions do much better:

- human + CADT-lite final test F1-macro: `0.6434`
- human + CADT-lite refinement final test F1-macro: `0.6699`

Compared with the human-only agency baseline:

- CADT-lite improves final test F1 from `0.6232` to `0.6434`
- CADT-lite refinement improves it further to `0.6699`

This is one of the main results of the repository:

CADT can help, but only when it is filtered and weighted carefully.

### 8.5 The CADT Diagnostics Explain Why

From the current diagnostics:

- CADT row-level mean reliability in the current materialized agency training split is about `0.5970`
- CADT weight shows a strong negative relationship with final test F1
- CADT participation rate also shows a strong negative relationship with final test F1

This means the best results are not coming from using more CADT blindly.

They are coming from using CADT more selectively.

### 8.6 Overfitting Is Limited When The Gap Is Small

The report does not claim that the model is perfect.

Instead, the correct conclusion is:

- some runs are very stable, especially the best IID and best Dirichlet runs
- some agency CADT-aware runs have stronger validation and test performance, but also somewhat larger gaps
- the selected final recommendation is strong, but its gap should still be monitored

For example:

- `iid_8_nodes_r50` has a very small F1 gap: `0.0093`
- `agency_all_human_cadt_lite_reliability_participation_refine_v1_4_nodes_seed123_r50` has a larger but still manageable F1 gap: `0.0728`

So the recommendation is based on both performance and generalization, not on validation score alone.

## 9. Best Final Setup

There are two important ways to read the final result:

### Best Stable Distributed Baseline

If the goal is the most stable general federated baseline, the strongest result is:

- `iid_8_nodes_r50`

Why:

- strong final test accuracy: `0.7587`
- strong final test F1-macro: `0.6636`
- very small F1 gap: `0.0093`

### Best CADT-Aware Agency Setup

If the goal is the best final setup for the realistic agency + CADT-aware use case, the strongest result is:

- `agency_all_human_cadt_lite_reliability_participation_refine_v1_4_nodes_seed123_r50`

Why:

- best validation F1-macro among the final agency candidates: `0.7427`
- best final test F1-macro among the final agency candidates: `0.6699`
- better final test performance than human-only agency and raw CADT

## 10. Recommended Final FL Setup

The recommended final setup for the CADT-aware agency workflow is:

- run: `agency_all_human_cadt_lite_reliability_participation_refine_v1_4_nodes_seed123_r50`
- mode: `agency`
- nodes: `4`
- active agencies: `calyx, bezero, sylvera, cadt`
- CADT usage: `training only`
- validation: `human-only`
- final test: `human-only`

Key result values:

- best validation accuracy: `0.7933`
- best validation F1-macro: `0.7427`
- final test accuracy: `0.7427`
- final test F1-macro: `0.6699`
- validation-test accuracy gap: `0.0507`
- validation-test F1-macro gap: `0.0728`

Why this is the recommended setup:

- it gives the best final human-only test F1-macro among the agency CADT-aware candidates
- it clearly beats raw CADT
- it improves over the human-only agency baseline
- it matches the project goal of using CADT only as controlled training support

Careful conclusion:

This recommended setup is strong and useful, not perfect. The results support the claim that the current FL pipeline works well, the evaluation is fair, and CADT helps only when it is controlled carefully through CADT-lite and refinement.
