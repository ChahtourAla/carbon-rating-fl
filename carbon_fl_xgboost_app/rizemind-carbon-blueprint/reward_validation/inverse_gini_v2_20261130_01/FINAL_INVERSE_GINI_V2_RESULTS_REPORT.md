# Reversed Contribution-Gini reward policy: regenerated experiments

Policy: adaptive_inverse_gini_v2. Positive-payable rounds use basic_fraction = 2/5 - normalized_contribution_gini/5. Equal positive scores give 40% basic and 60% bonus. Maximum inequality gives 20% basic and 80% bonus. Round 1 remains 100% equal basic. No positive payable score remains 20% basic, 80% retained, with Gini unavailable. No basic-eligible participant means the full budget is retained.

## Scope and preservation

All available saved experiments were reallocated: 52 unique full-data/data-restriction histories, 28 full local-training histories, 2,244 fixed-history update-strength games, and 144 fixed-context local-round games. No real-data models were trained, no coalitions evaluated and no Shapley contributions recalculated. Regression tests use generated synthetic fixtures where training is needed. Original signed fractions, eligibility, round sets, 10,000-smallest-unit round budgets and tie orders are reused. All 5,833 reallocation games reconcile exactly under an independent floor/remainder and pairwise-Gini audit. Old amounts reproduce the saved original records before the policy is changed.

Four paired seeds are available: 42, 123, 777, 1001. Seed 2026 has no eligible completed source for this experiment family and is not fabricated. Means ± sample standard deviations below use four seed summaries. They are not confidence intervals or minimum/maximum ranges. Training durations vary, so units per executed round are primary. Accumulated basic, bonus and total virtual units are also exported.

These are source-bound, offline, nonpayable policy counterfactuals on fixed training histories. The user approved this new policy checkpoint. Historical policy-v1 authorizations, ledgers and settlements are not relabelled as version-2 authorizations or records. No new production ledger, settlement, live permission or payment is created. V1 code and policy remain unchanged; the new policy has its own module, configuration, identity and entry point.

## Data-restriction results

Virtual total reward units per executed round, including equal Round 1. Only the named agency's data fraction changes; local training settings remain those of the original data-restriction experiment.

### Calyx data restriction

|Target data retained|Calyx|BeZero|Sylvera|
|---|---:|---:|---:|
|100%|31.77 ± 15.79|26.47 ± 7.54|36.14 ± 17.51|
|50%|35.63 ± 13.65|28.75 ± 12.49|29.33 ± 5.86|
|25%|41.45 ± 16.41|29.71 ± 6.79|27.02 ± 17.43|
|10%|32.43 ± 8.40|35.85 ± 14.02|28.20 ± 8.10|
|5%|17.95 ± 6.90|29.64 ± 20.55|49.27 ± 24.70|

### BeZero data restriction

|Target data retained|Calyx|BeZero|Sylvera|
|---|---:|---:|---:|
|100%|31.77 ± 15.79|26.47 ± 7.54|36.14 ± 17.51|
|50%|31.39 ± 7.17|24.41 ± 5.94|39.95 ± 14.17|
|25%|29.50 ± 8.04|17.37 ± 10.12|49.57 ± 17.90|
|10%|39.92 ± 24.77|24.70 ± 20.96|32.98 ± 23.71|
|5%|34.30 ± 10.96|35.88 ± 15.54|23.96 ± 14.10|

### Sylvera data restriction

|Target data retained|Calyx|BeZero|Sylvera|
|---|---:|---:|---:|
|100%|31.77 ± 15.79|26.47 ± 7.54|36.14 ± 17.51|
|50%|29.43 ± 8.05|26.10 ± 11.97|38.15 ± 18.22|
|25%|29.41 ± 7.97|30.37 ± 20.01|36.07 ± 22.45|
|10%|31.72 ± 17.24|19.08 ± 5.84|46.55 ± 15.61|
|5%|29.25 ± 10.58|18.23 ± 3.52|48.97 ± 13.74|

## Full-data local boosting-round results

The new reference uses four local boosting rounds for every agency. Each intervention changes only the named agency; all agencies keep full data and the other two stay at four local rounds. This is a different reference from the original one-local-round study.

|Condition|Calyx|BeZero|Sylvera|
|---|---:|---:|---:|
|All agencies: 4|31.65 ± 7.55|30.43 ± 3.90|34.86 ± 12.99|
|Calyx: 2; others: 4|31.64 ± 13.69|36.71 ± 15.83|28.68 ± 5.71|
|Calyx: 1; others: 4|36.72 ± 27.88|24.15 ± 13.80|37.24 ± 21.85|
|BeZero: 2; others: 4|27.77 ± 10.77|32.40 ± 11.40|36.87 ± 5.72|
|BeZero: 1; others: 4|28.12 ± 10.18|28.08 ± 8.47|39.17 ± 11.75|
|Sylvera: 2; others: 4|30.91 ± 4.70|31.51 ± 8.62|31.31 ± 7.46|
|Sylvera: 1; others: 4|30.22 ± 8.44|21.97 ± 15.35|45.31 ± 22.09|

## Basic and bonus composition of the targeted agency

Means ± sample SD virtual units per executed round. The raw accumulated-unit version is in MEAN_SAMPLE_SD_V2.csv.

|Experiment|Target|Setting|Basic / round|Bonus / round|Total / round|
|---|---|---|---:|---:|---:|
|data|BeZero|10%|8.16 ± 0.25|16.54 ± 20.76|24.70 ± 20.96|
|data|BeZero|25%|8.29 ± 0.22|9.08 ± 10.29|17.37 ± 10.12|
|data|BeZero|5%|8.12 ± 0.32|27.76 ± 15.59|35.88 ± 15.54|
|data|BeZero|50%|8.54 ± 0.48|15.86 ± 5.57|24.41 ± 5.94|
|data|Calyx|10%|8.32 ± 0.05|24.11 ± 8.41|32.43 ± 8.40|
|data|Calyx|25%|8.58 ± 0.23|32.87 ± 16.51|41.45 ± 16.41|
|data|Calyx|5%|8.51 ± 0.83|9.44 ± 6.43|17.95 ± 6.90|
|data|Calyx|50%|8.69 ± 0.42|26.93 ± 13.23|35.63 ± 13.65|
|data|Sylvera|10%|8.49 ± 0.37|38.06 ± 15.83|46.55 ± 15.61|
|data|Sylvera|25%|8.37 ± 0.13|27.70 ± 22.54|36.07 ± 22.45|
|data|Sylvera|5%|8.53 ± 0.46|40.44 ± 13.68|48.97 ± 13.74|
|data|Sylvera|50%|8.56 ± 0.36|29.59 ± 18.23|38.15 ± 18.22|
|local_training|BeZero|1|8.45 ± 0.42|19.63 ± 8.62|28.08 ± 8.47|
|local_training|BeZero|2|8.21 ± 0.37|24.18 ± 11.05|32.40 ± 11.40|
|local_training|Calyx|1|8.21 ± 0.42|28.51 ± 27.55|36.72 ± 27.88|
|local_training|Calyx|2|8.36 ± 0.41|23.27 ± 13.41|31.64 ± 13.69|
|local_training|Sylvera|1|8.53 ± 0.38|36.78 ± 21.75|45.31 ± 22.09|
|local_training|Sylvera|2|8.64 ± 0.64|22.67 ± 7.93|31.31 ± 7.46|
|update_strength|BeZero|0|6.94 ± 0.16|0.00 ± 0.00|6.94 ± 0.16|
|update_strength|BeZero|1|7.52 ± 0.29|18.68 ± 7.68|26.20 ± 7.87|
|update_strength|BeZero|1/2|7.61 ± 0.42|19.23 ± 9.25|26.84 ± 9.65|
|update_strength|BeZero|1/4|7.44 ± 0.34|15.10 ± 6.66|22.54 ± 6.96|
|update_strength|Calyx|0|6.99 ± 0.15|0.00 ± 0.00|6.99 ± 0.15|
|update_strength|Calyx|1|7.52 ± 0.29|24.04 ± 16.36|31.57 ± 16.50|
|update_strength|Calyx|1/2|7.62 ± 0.28|22.71 ± 12.61|30.33 ± 12.57|
|update_strength|Calyx|1/4|7.50 ± 0.38|16.30 ± 9.97|23.80 ± 10.10|
|update_strength|Sylvera|0|7.01 ± 0.32|0.00 ± 0.00|7.01 ± 0.32|
|update_strength|Sylvera|1|7.52 ± 0.29|28.90 ± 18.54|36.42 ± 18.36|
|update_strength|Sylvera|1/2|7.69 ± 0.41|23.99 ± 19.41|31.68 ± 19.21|
|update_strength|Sylvera|1/4|7.54 ± 0.39|19.79 ± 16.26|27.33 ± 16.13|
|fixed_local_rounds|BeZero|1|7.70 ± 0.53|27.98 ± 21.77|35.68 ± 22.14|
|fixed_local_rounds|BeZero|2|7.35 ± 0.48|16.59 ± 21.71|23.94 ± 22.00|
|fixed_local_rounds|BeZero|4|7.82 ± 0.72|25.76 ± 23.23|33.57 ± 23.57|
|fixed_local_rounds|Calyx|1|7.60 ± 0.32|20.98 ± 11.27|28.58 ± 11.31|
|fixed_local_rounds|Calyx|2|7.28 ± 0.31|15.42 ± 14.65|22.71 ± 14.84|
|fixed_local_rounds|Calyx|4|7.82 ± 0.72|22.67 ± 10.84|30.49 ± 10.25|
|fixed_local_rounds|Sylvera|1|7.87 ± 1.35|17.10 ± 9.01|24.97 ± 9.56|
|fixed_local_rounds|Sylvera|2|7.48 ± 0.62|24.08 ± 31.45|31.56 ± 31.24|
|fixed_local_rounds|Sylvera|4|7.82 ± 0.72|28.12 ± 25.70|35.94 ± 25.61|

## Direct change from version 1

Same source contribution and budget, different allocation rule. A positive change means the target receives more virtual units per round under V2.

|Experiment|Target|Setting|Target reward change / round|
|---|---|---|---:|
|data|BeZero|10%|-1.71 ± 4.58|
|data|BeZero|25%|-2.87 ± 2.28|
|data|BeZero|5%|1.11 ± 3.96|
|data|BeZero|50%|-1.57 ± 1.81|
|data|Calyx|10%|-0.14 ± 1.74|
|data|Calyx|25%|1.98 ± 3.25|
|data|Calyx|5%|-2.98 ± 1.98|
|data|Calyx|50%|0.75 ± 2.63|
|data|Sylvera|10%|3.57 ± 3.52|
|data|Sylvera|25%|1.29 ± 4.95|
|data|Sylvera|5%|4.08 ± 3.39|
|data|Sylvera|50%|1.61 ± 3.99|
|fixed_local_rounds|BeZero|1|0.62 ± 4.36|
|fixed_local_rounds|BeZero|2|-2.06 ± 4.36|
|fixed_local_rounds|BeZero|4|-0.17 ± 4.03|
|fixed_local_rounds|Calyx|1|-1.13 ± 3.12|
|fixed_local_rounds|Calyx|2|-2.55 ± 3.07|
|fixed_local_rounds|Calyx|4|-1.00 ± 2.38|
|fixed_local_rounds|Sylvera|1|-1.28 ± 2.70|
|fixed_local_rounds|Sylvera|2|0.77 ± 5.86|
|fixed_local_rounds|Sylvera|4|1.17 ± 4.25|
|local_training|BeZero|1|-1.16 ± 1.96|
|local_training|BeZero|2|-0.32 ± 2.53|
|local_training|Calyx|1|0.78 ± 6.57|
|local_training|Calyx|2|-0.25 ± 2.95|
|local_training|Sylvera|1|2.52 ± 4.86|
|local_training|Sylvera|2|-0.11 ± 1.18|
|update_strength|BeZero|0|-4.73 ± 0.46|
|update_strength|BeZero|1|-1.17 ± 1.27|
|update_strength|BeZero|1/2|-1.00 ± 1.69|
|update_strength|BeZero|1/4|-1.73 ± 1.46|
|update_strength|Calyx|0|-4.50 ± 0.93|
|update_strength|Calyx|1|-0.26 ± 3.57|
|update_strength|Calyx|1/2|-0.51 ± 2.79|
|update_strength|Calyx|1/4|-1.31 ± 2.39|
|update_strength|Sylvera|0|-3.94 ± 0.80|
|update_strength|Sylvera|1|1.43 ± 4.24|
|update_strength|Sylvera|1/2|0.44 ± 4.36|
|update_strength|Sylvera|1/4|-0.32 ± 3.45|

## Paired restriction sensitivity under V2

Number of seeds in which the target receives less than its same-seed unrestricted reference. Counts are descriptive, with no invented pass threshold.

|Experiment|Target|Restriction|Lower bonus / round|Lower reward / round|
|---|---|---|---:|---:|
|data|Calyx|50%|3/4|3/4|
|data|Calyx|25%|0/4|0/4|
|data|Calyx|10%|2/4|2/4|
|data|Calyx|5%|3/4|3/4|
|data|BeZero|50%|2/4|2/4|
|data|BeZero|25%|3/4|3/4|
|data|BeZero|10%|3/4|3/4|
|data|BeZero|5%|1/4|1/4|
|data|Sylvera|50%|2/4|2/4|
|data|Sylvera|25%|3/4|3/4|
|data|Sylvera|10%|2/4|2/4|
|data|Sylvera|5%|0/4|0/4|
|local_training|Calyx|2|1/4|1/4|
|local_training|Calyx|1|2/4|2/4|
|local_training|BeZero|2|2/4|2/4|
|local_training|BeZero|1|2/4|2/4|
|local_training|Sylvera|2|2/4|2/4|
|local_training|Sylvera|1|2/4|2/4|

## Approved, allocated and retained virtual units per run

Mean ± sample SD across four seeds. These are descriptive simulation budgets copied from the verified executed-round sets, not new monetary obligations. Raw totals depend on duration. Retention is identical to V1 in every case.

|Experiment|Target|Setting|Budget / run|Allocated / run|Retained / run|
|---|---|---|---:|---:|---:|
|data|bezero|10%|3925.00 ± 2095.03|3825.00 ± 2012.12|100.00 ± 100.66|
|data|bezero|25%|4800.00 ± 2228.60|4580.00 ± 2024.58|220.00 ± 210.40|
|data|bezero|5%|5825.00 ± 1497.50|5465.00 ± 1291.55|360.00 ± 240.00|
|data|bezero|50%|4475.00 ± 1477.33|4275.00 ± 1343.27|200.00 ± 248.73|
|data|calyx|10%|5800.00 ± 1947.65|5600.00 ± 1879.36|200.00 ± 103.28|
|data|calyx|25%|3225.00 ± 607.59|3165.00 ± 593.60|60.00 ± 76.59|
|data|calyx|5%|3250.00 ± 1121.01|3150.00 ± 1133.31|100.00 ± 120.00|
|data|calyx|50%|3050.00 ± 903.70|2830.00 ± 780.85|220.00 ± 238.89|
|data|none|100%|4775.00 ± 2775.34|4535.00 ± 2658.54|240.00 ± 206.56|
|data|sylvera|10%|2400.00 ± 637.70|2340.00 ± 638.96|60.00 ± 40.00|
|data|sylvera|25%|4550.00 ± 3652.85|4370.00 ± 3511.87|180.00 ± 164.92|
|data|sylvera|5%|2575.00 ± 838.15|2495.00 ± 871.84|80.00 ± 65.32|
|data|sylvera|50%|3625.00 ± 1878.61|3425.00 ± 1840.03|200.00 ± 138.56|
|local_training|bezero|1|3825.00 ± 2033.67|3665.00 ± 1992.08|160.00 ± 92.38|
|local_training|bezero|2|5750.00 ± 3065.40|5570.00 ± 2903.49|180.00 ± 210.40|
|local_training|calyx|1|5325.00 ± 3457.72|5205.00 ± 3365.09|120.00 ± 103.28|
|local_training|calyx|2|4300.00 ± 2448.13|4200.00 ± 2463.22|100.00 ± 100.66|
|local_training|none|4|5925.00 ± 2182.32|5745.00 ± 2081.43|180.00 ± 264.32|
|local_training|sylvera|1|4425.00 ± 3754.44|4345.00 ± 3792.46|80.00 ± 160.00|
|local_training|sylvera|2|4300.00 ± 3853.14|4120.00 ± 3860.12|180.00 ± 76.59|

## Interpretation

This implements the requested incentive direction. It does not make sample count or local training effort a guaranteed measure of useful contribution. Those signed contributions are unchanged. V2 can increase reward differences when scores are unequal; it does not guarantee stable rankings across seeds. Exact equal positive scores still produce equal final rewards under either policy, although their basic/bonus composition differs. No-positive fallback retention is unchanged in every reused game.

The zero-update cases still have exactly zero contribution bonus; basic eligibility is unchanged. The synthetic known-effect control is regenerated separately as a mathematical control, not counted as a real-data seed. A negative mean signed contribution can coexist with some bonuses because positive eligibility is resolved round by round, not after averaging contributions.

Four seeds and three heterogeneous agencies provide limited evidence. Frozen validation projects and fitted preprocessors differ between seeds; they are identical within each paired comparison. The validation set was already used for model selection. Fixed-context diagnostics examine predeclared Rounds 2, 5, 10 and 15, while the full-training histories include every executed round. No statistical significance, universal fairness or participant misconduct is inferred.

## Files and reproduction

- final_results/PER_SEED_AGENCY_RESULTS_V2.csv: basic, bonus, total, signed means and V1 changes for every seed and agency.
- final_results/MEAN_SAMPLE_SD_V2.csv: all experiment/condition/agency means and sample SDs, including raw accumulated units.
- final_results/ROUND_ALLOCATIONS_V2.csv: all per-round exact signed contributions, Gini, fraction, basic/bonus/retained units and allocation hashes.
- final_results/allocation_records.jsonl: canonical source-bound V2 allocation records.
- final_results/BUDGET_RECONCILIATION_V2.csv and POLICY_V2_RESULTS.json: exact reconciliations and source hashes.
- FINAL_V2_DATA_RESTRICTION.pdf and FINAL_V2_LOCAL_TRAINING.pdf: offline mean ± sample SD figures.
- ENGINEERING_VERIFICATION.json: actual regression, lint, provenance and preservation results.

Supported command (use a fresh output directory):
```powershell
.\.venv\Scripts\python.exe -m scripts.reallocate_policy_v2 --output reward_validation/inverse_gini_v2_20261130_01/final_results --execute-approved-reallocation
```

The command was executed for this report. Do not rerun it against an existing directory. Omitting the execution switch only reports execution_disabled. Future experiment approvals must bind the new policy explicitly; no historical budget approval is silently changed.

## Final engineering verification

Complete basic/bonus/total tables: [seven-page PDF](V2_FINAL_CONDITION_MEANS_SAMPLE_SD.pdf). All 123 summary groups were independently recomputed from the per-seed CSV, including sample SD (denominator n?1) and virtual-unit conversions.

2,015 unique tests passed: 1,935 complete reward-discovery tests (including all 30 new V2 tests) and 80 separate V7/archived synthetic regressions. Zero failures, errors or skips. All four shards exited 0; exact discovery coverage verified. The summary helper had a missing-inventory path error after all tests finished; accounting was recovered from the completed shard records against fresh discovery, with no test retry. Current source hashes were recorded and all source/test/config modification times predate shard execution; the failed helper did not persist its before-run full hash snapshot. Focused/repeated runs are not counted twice. Ruff lint and format checks passed.

All 5,833 canonical allocation records and 17,499 participant rows were reopened and independently checked. All 561 no-op bonuses remain zero. Twelve separately labelled synthetic known-effect controls pass. 4,443 consumed source files and 99 historical source files were checked unchanged; the original V1 policy and approval catalogs remain unchanged.

The first read-only SQLite inspection unexpectedly created auxiliary WAL/SHM files beside 52 historical ledgers. Canonical database bytes remained unchanged. All 104 newly generated auxiliary files were inventoried and quarantined; original auxiliary-file inventory was restored and rechecked. The final reader uses the existing copy-based verification helper, with a regression test for source and sidecar preservation. No historical database was removed or rewritten.

An eligibility-export issue was repaired: nonpositive contributors and Round 1 now show resolved bonus eligibility false, consistently with their zero bonus. Amounts did not change. Earlier calculation iterations and superseded regression logs remain preserved; only final_results and the final verified report are authoritative. No real-data training, new production ledger, settlement approval, wallet operation, blockchain action or locked final-test access occurred. Tests train only generated synthetic fixtures.
