# V7 100-round upgrade report

Status: **ENGINEERING_READY_EXECUTION_DISABLED**. Code and preparation are ready; no new real-data baseline, capture or reward result exists. New matched baselines and every live execution/budget permission remain separate approval gates.

## Versioning and preservation

New identity: `V7_100_ROUND_EXPERIMENT_V1`. Original five-seed 60-round results remain unchanged, including baselines, captures, ledgers, exact allocations, authorizations, drafts, fairness and policy results. The previous final report and inventory were content-verified. The inherited verifier also checked original failed-attempt evidence and the unchanged 256,310-file historical metadata inventory. Metadata is not a claim to newly rehash every historical body.

No existing production, scientific, storage or training Python file was edited. Added scripts/v7_experiment_v2.py, tests/reward_100_round_fixtures.py and tests/test_reward_100_round_experiment.py. Checkpoint helpers, logs, plans and generated evidence are isolated under reward_validation/v7_100_round_upgrade_20261117_01. Original source pins remain intact. The source base commit is 23902f1fe983082a794aacb961f4373111695c57; actual bytes and uncommitted new additions are identified by configuration/source hashes, not a clean-tree claim.

## Maximum-round propagation

New portable manifests set resolved_run_config.comparison-cycles=100; execution.json sets federated.comparison_cycles=100. Derived capacity fields server_rounds/comparison_cycles become 100 and total_client_updates/total_local_boosting_steps become 300. Only new manifests/execution metadata change. All other input bodies are copied byte-for-byte. Historical source_model/source_history/source_selected remain inherited supporting records, never a new baseline or initialization model.

runner._load_bundle validates all roles/hashes; _make_strategy passes comparison-cycles to num_rounds, with dtest=None. _run_offline uses that ceiling and stops on the original strategy flag. It retains every executed global model and prediction independently of selected_model. matched_baseline_v1 and guarded_v5 compare saved configuration, source/dependencies, predictions, model hashes, continuity and terminal/stopping histories against the same maximum. The V7 completion adapter reads the configured ceiling and actual terminal rounds. No code forces 100 rounds.

ProspectiveAuthorization derives its upper bound from resolved_run_config.comparison-cycles. Actual terminal evidence determines the resolved schedule. reward_analysis_v1 iterates verified executed rounds, preserving each pre-round model; replay, exact Shapley, Gini, rounding, eligibility and no-positive fallback are unchanged. Ledger coverage, accumulation, settlement, fairness and comparison use the actual saved round set. Historical seed-specific scripts with60-round constants remain pinned and are not new-version entry points.

Version-scoped aggregation checks experiment identity plus manifest maximum before the original source-verifying aggregator. Paired reporting separates 60/100 groups, matches seeds, checks identical scientific inputs/policy/registry, includes all per-seed fairness/policy/stability records and normalized allocation/retention/Gini deltas. Missing pairs are not invented. New real-data comparative findings remain unavailable.

## Synthetic verification

Generated V7 baseline and capture at maximum 100 use patience 15/minimum 15/min_delta 1e-12 and eta0 in a test-only generated bundle. Both stop at 16, select 1 and pass actual model/prediction/stopping parity. The prospective schedule resolves 160,000 units, not 1,000,000 or 10,000. Its complete native orchestration produces a v2 bound ledger, revalidated nonpayable draft, fairness and four-policy results.

A distinct declared exact-game synthetic adapter completes 100 rounds, selects 90, verifies 99 exact games/792 coalition scores/300 allocation lines and reconciles 1,000,000 units. Its generic ledger/completion/draft/fairness/four-policy reports and copied evidence were independently reopened. This capacity fixture is not claimed to be a V7 model or a real 100-round capture. V7 strategy ceiling propagation and unchanged stopping parameters have separate tests. Full real 100-round V7 execution remains unperformed as required.

## Tests and engineering checks

Final reward suite: **1803**; V7 regressions: **11**; **1814 unique passing tests**, **28 new**; zero failures, errors or skips. All 1,786 previous IDs remain covered. Four shards exactly cover standard reward discovery with no duplicates; focused runs are not added again. Source/test/catalog pins remained unchanged throughout the final run. Ruff lint and format checks passed for 116 files.

The first copied test helper needed its output directory and discovery inventory initialized; its diagnostics and preliminary shard outputs are preserved. Final reporting uses only regression_tests_final with an explicit complete inventory. The new comparison command's fresh-output directory handling and paired-input checks were completed before final verification; plans_v2 preserve revised pins without overwriting the earlier disabled drafts. No established scientific or authorization contract changed.

## Five-seed preparation

| Seed | Inputs/maximum 100 | New baseline | Capture/budget permission | New real reward study |
|---|---|---|---|---|
| 42 | verified; disabled plans_v2 | pending approval/execution | absent; prospective inputs only | not executed |
| 123 | verified; disabled plans_v2 | pending approval/execution | absent; prospective inputs only | not executed |
| 2026 | verified; disabled plans_v2 | pending approval/execution | absent; prospective inputs only | not executed |
| 777 | verified; disabled plans_v2 | pending approval/execution | absent; prospective inputs only | not executed |
| 1001 | verified; disabled plans_v2 | pending approval/execution | absent; prospective inputs only | not executed |

All output paths are version/seed/role isolated and absent. Fresh-path checks reject reuse, links and protected overlaps. The live workflow/capture catalogs remain empty; approved old budget/proof catalogs are unchanged. Prepared prospective inputs deliberately lack an approval envelope and trusted registration. No resolved new research schedule is created.

## Execution instructions and remaining requirements

See [RUN_V7_100_ROUND_EXPERIMENTS.md](RUN_V7_100_ROUND_EXPERIMENTS.md) for exact per-seed plan/baseline commands and hashes. Prefer 42, 123, 2026, 777, 1001 with a baseline checkpoint, exact verification, capture checkpoint and reward checkpoint for each. Each checkpoint needs separate approval. A verified old 60-round baseline cannot authorize or prove a new 100-round capture.

The 100-round change is a scientific maximum-budget/protocol version, not evidence that future runs improve. Early stopping is unchanged. Future paired-seed results must report actual rounds and normalized budgets. No significance, fairness superiority or real economic incentive claim follows from this preparation.
