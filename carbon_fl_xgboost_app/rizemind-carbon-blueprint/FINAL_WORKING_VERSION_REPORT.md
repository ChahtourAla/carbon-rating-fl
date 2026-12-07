# Final working version report

Status: **ENGINEERING_READY_WITH_EXTERNAL_EXECUTION_GATES**. Published 2026-11-17.

The supported offline V7 workflow passes the engineering checks below. This is not completion of the five-seed real-data study. No new real-data training, unfinished-seed reward attribution, real ledger, settlement approval, final-test access, wallet or blockchain operation occurred.

## Repairs and root causes

1. **Seed 2026 registry boundary:** the approved registry has 1,012 bytes and 35 CRLF sequences; the captured deterministic registry has 977 LF-only bytes. The historical preparation helper wrote text using Windows newline conversion while evidence serialized binary LF JSON. Strict raw comparison was correct to reject the difference. The optional `registry_representation_proof_v1` binds the original run, prospective authorization, original raw hash and exact target raw hash. Only exact CRLF-to-LF conversion matching the existing deterministic serializer is permitted. No semantic JSON fallback, arbitrary whitespace cleanup, altered source reference or substituted policy is accepted. The original registry and evidence files were not converted or rewritten. The sole real proof registration is the explicitly authorized seed-2026 compatibility fact, not execution or budget approval.
2. **Verifier integration and cache:** both orchestration and prospective read-time verification enforce the registry boundary. The proof and verifier hash enter cache identity and are rechecked before cached success. Existing downstream budget readers reuse that contract. Changed, missing or removed proofs invalidate verification.
3. **Preflight:** new guarded v5 predicts the actual evidence serialization before training and checks it against the approved registry. Historical guarded v4 and its consumed seed-2026 identity remain unchanged. V5 has an empty live catalog; arbitrary seeds are not authorized by removing a numerical seed list. Exact identity/configuration permission plus frozen bundle seed membership remain mandatory. The 5 GiB floor remains enforced.
4. **Import safety:** importing `src.rewards.__main__` previously ran argparse and exited. The standard main guard permits environment/module inspection while preserving `python -m src.rewards` behavior.
5. **Windows long local paths:** the standalone generated demo reproduced WinError3 during atomic publication of a SHA-named model beyond MAX_PATH; ordinary `exists/read/replace` could also misreport it. An isolated path fixture reproduced failure with normal spelling and success with extended local spelling. Filesystem calls now use extended spelling internally where required; logical references, canonical bytes, hashes and names do not change. Safe inventories explicitly walk long paths and reject links/junctions. The same atomic rename/replace is retained, with no retries, sleeps, overwrite, partial-copy commit or evidence deletion. This is separate from the unresolved historical WinError5. Known Python-owned handle diagnostics do not observe every external-process or native-library handle.
6. **CLI and fixture integrity:** added safe environment, generated demo, capture preparation, capture verification and read-only ledger operations; ambiguous baseline CLI actions now fail closed. Synthetic prospective authorization is frozen before synthetic capture. Test catalogs are compared before/after rather than incorrectly assuming an existing consumed historical permission can never exist.

## Pipeline integration

Existing baseline and capture interfaces verify source/environment, all model/prediction references, continuity and stopping history. Reward analysis verifies actual terminal execution, then delegates exact/prospective budgets, Round 1 equal allocation, per-round pre-model coalition reconstruction, fixed-label V7 Macro-F1, exact signed Shapley, Gini and unchanged adaptive formulas to the established modules. SQLite finalization, idempotency/conflict checks, accumulation, completion, consolidated nonpayable draft/revalidation, five-area fairness and four-policy reporting remain existing implementations. No training source, scientific formula, allocation hash schema, ledger contract or settlement authority was changed.

General records remain dynamic in participant count, algorithm adapter and executed-round count. The reusable real-data orchestrator is deliberately V7/Macro-F1-specific; it does not claim another real algorithm is implemented. Current V7 uses exact eight-coalition games, never approximation. Round 1 skips Shapley/Gini/bonuses. No-positive adaptive rounds retain 80%, with 20% basic distribution. Exact integer reconciliation and deterministic tie breaking remain unchanged.

## Files changed and created

Existing implementation files changed:
- `src/rewards/__main__.py`: Guard CLI execution when the module is imported.
- `src/rewards/capture_diagnostics.py`: Keep handle tracing while using native filesystem spelling internally.
- `src/rewards/evidence.py`: Support long local paths for the same atomic writes, commits and reference reads.
- `src/rewards/prospective.py`: Verify registry proofs before cache reuse, bind cache identity and publish future metadata with LF.
- `scripts/matched_baseline_v1.py`: Bind guarded v5 and reject ambiguous CLI operations.
- `scripts/reward_analysis_v1.py`: Check prospective evidence before execution and recognize existing long model artifacts.
- `scripts/reward_workflow_v1.py`: Enforce strict registry boundaries, current orchestration pins and complete safe inventories.

New implementation/catalog files:
- `src/rewards/local_filesystem.py`: Map native long paths without changing logical references; reject links during inventories.
- `src/rewards/registry_representation.py`: Validate the versioned exact CRLF-to-LF opt-in proof, with strict bytes by default.
- `scripts/guarded_reward_capture_v5.py`: New identity-bound runner with pre-training serializer validation and no live approvals.
- `scripts/research_tools_v1.py`: Safe environment/demo/planning and read-only capture/ledger verification CLI.
- `reward_configs/guarded_capture_approvals_v5.json`: Empty new live capture catalog.
- `reward_configs/registry_representation_requirements_v1.json`: Only the explicitly authorized seed 2026 representation-proof reference.

Tests created: `test_reward_registry_representation.py` (21), `test_reward_guarded_capture_v5.py` (93), `test_reward_working_version.py` (11), `test_reward_long_paths.py` (8). Existing `test_reward_workflow_integrity.py`, `test_reward_workflow_v1.py` and `reward_workflow_fixtures.py` changed for catalog preservation, actual3/4-seed subset aggregation and prospective-before-capture ordering. Test IDs are enumerated in `test_inventory_release.json`.

Checkpoint helpers: `check_preservation.py` checks historical/source hashes; `prepare_working_version.py` creates the initial immutable proof/profiles; `refresh_plans.py` publishes new verifier versions; `cli_release_checks.py` runs safe CLI checks; `discover_release_tests.py` inventories test IDs; `check_release_ruff.py` records lint/format checks; `run_parallel_release_tests.py` verifies every discovery ID across isolated shards; `publish_release_report.py` gates publication on actual results; `seal_release.py` binds source, tests, reports and checkpoint artifacts. These do not add live execution authority.

All checkpoint helpers, immutable profiles, proof registration audit, logs and reproduction records are under `reward_validation/working_version_20261116_01/`. Root deliverables are this report, the readiness JSON and execution guide. V1/V2 profiles and interrupted diagnostics are retained for provenance; use only final `plans_v3/`. Full file hashes appear in the checkpoint release manifest.

## Verification results

1775 reward tests + 11 V7 tests = **1786 unique passed**; 0 failures, errors or skips. **133 new test IDs**, and all previous 1,653 IDs retained.

The standard full reward discovery command below was executed: 1,774 passed and one newly added CLI assertion failed. The command correctly returned a sealed receipt, while the test expected a status string on stdout. The corrected test now verifies the pinned receipt, canonical manifest, saved status hash, unapproved review and absence of training. Its focused 11-test module passed. Then the entire reward suite was rerun in four isolated module shards, with every discovered test ID loaded and passed exactly once and source/test/catalog hashes unchanged. The 11 V7 regressions were rerun and passed. No production code changed for this test correction. Both the initial failure and final successful logs are preserved.

Actual commands from repository root:

```powershell
.\.venv\Scripts\python.exe -m unittest discover -s tests -p "test_reward*.py" -v
.\.venv\Scripts\python.exe -m unittest tests.test_early_stop_server tests.test_central_validation_selection tests.test_v7_comparison.TrainingInvariantTests -v
.\.venv\Scripts\python.exe reward_validation/working_version_20261116_01/run_parallel_release_tests.py
```

Ruff lint and format checks passed for the 114 supported workflow and checkpoint Python files; exact argument lists and native exits are in `ruff_release_results.json`. Python3.12.13, XGBoost3.1.3, Flower1.25.0, NumPy2.3.3 and scikit-learn1.7.2 match recorded provenance. All supported rewards modules import. Checkout base commit is `23902f1fe983082a794aacb961f4373111695c57`; it does not imply a clean working tree. Final source-file hashes are authoritative for this engineering version. Git ownership was handled with a read-only per-command exception; no global setting changed. `uv --no-cache pip check --python .venv/Scripts/python.exe` verified 167 packages; `python -m pip check` was unavailable because pip is not installed, and the first uv check needed an inaccessible cache. No package was installed or changed.

The standalone generated five-seed demo completed the actual synthetic baseline/capture/analysis/ledger/completion/draft/fairness/comparison/aggregate workflow. It covers early stopping and maximum completion, both budget formats and differing durations. Existing/new tests cover negative/zero contribution, no-positive fallback, tampering, stale sources, conflicts, missing coverage, failure preservation and denied execution. Separate CLI aggregate runs exercised 3 and 4 completed synthetic seeds;2 and 5 are covered by the full workflow tests/demo. All fixture values are generated; they are not real study results.

CLI checks also passed default verification without analysis, disabled baseline preparation, disabled v5 capture preparation, read-only seed 123 ledger verification, all help entry points and environment inspection. The actual analysis execute CLI is exercised with scoped synthetic permission in the regression suite. No production live permission was activated.

Preliminary failures were investigated rather than omitted: a no-op test mutation was corrected; import and raw-registry boundary bugs were fixed; a deep-path demo exposed the Windows path defect; test cleanup was corrected to use the same native path spelling for owned temporary fixtures. Earlier suites/demos were interrupted when source pins changed during engineering and remain preserved as incomplete. The initial complete run also exposed the new CLI test assertion described above; it was corrected without modifying production behavior. Only the final all-ID shard results and successful post-correction checks are reported passing.

## Seed 2026 independent revalidation

The existing capture verifies all 60 executed rounds, canonical models, predictions, metrics, client/aggregation order, continuity, stopping and best checkpoint 60 against its exact same-seed baseline. The capture contains 1,094 files; the preserved whole attempt has 1,097 files. They are different scopes, not a missing-file correction. The original process exit1, `failed_guarded_capture` status and historical report remain unchanged. A separate current assessment is `verified_exact_capture_parity`. No retraining, reward schedule resolution or reward allocation was executed.

The proof canonical hash is `aca1f93e1ce860e1c174625a14f1de419a58853187f693e900b6ffd3689c5adc`. Source registry raw hash `ffeee75324f2a168e60f0ff5d0bbfba4563f716346eb36b55536ae2a9f31c92e`; captured registry raw hash `bfadebe7cf1e2872f16712908735556ce137d87ef07409a7f53daf118e6be5f8`. The original prospective authorization remains `bb8c6c499bee9c280add226fee6876eb4ec6732ff18a778e7002b927fd82246a`.

## Historical preservation and actual two-seed reporting

Seed 42 and 123 were reopened read-only through newly pinned verifier profiles, original budget references and immutable source/result inventories. Their original ledgers were verified using read-only copies; allocations and reviews were not rewritten. The new source-bound two-seed report verifies their completion, draft, fairness and policy sources and normalizes unequal 19/60-round budgets. It is exported separately under `two_seed_aggregate_release/`; no real Shapley attribution was rerun.

Training-critical sources, scientific formulas and dependency provenance match before/after hashes. Pinned historical files, failed-attempt files/logs, prior reports and source manifests pass content-hash checks. The historical inventory remains 256,310 files with unchanged path/size/mtime digest `db6822c151ea8af4bde61efaf65bd9911d11905a461579e2101731b59c4dfb39`. That inventory alone is not claimed as a fresh body hash of all 256,310 files; pinned bodies are checked separately. Preservation details and counts are in `preservation_after.json`.

## Five-seed readiness

| Seed | Baseline / capture | Real rewards | Remaining execution gates |
|---|---|---|---|
| 42 | Original verified contract, 19 rounds / best 4 | Completed, read-only reverified | None for historical verification |
| 123 | Exact matched baseline and capture, 60 / best 60 | Completed, read-only reverified | None for historical verification |
| 2026 | Exact baseline; existing capture independently revalidated, 60 / best 60 | Not executed | Separate reward-analysis approval and pinned permission |
| 777 | Frozen inputs and disabled baseline plan verified; historical baseline partial | Not executed | Matched baseline; authorization registration; separate capture/analysis approvals |
| 1001 | Frozen inputs and disabled baseline plan verified; historical baseline partial | Not executed | Same separate baseline, authorization, capture and analysis gates |


The supported engineering path is ready. Seed 2026 needs separately approved real reward-analysis execution and its pinned permission; do not retrain or retry its consumed capture identity. Seeds777/1001 need independently verified matched baselines, their own prospective requirement registration and any exact registry representation proof, then separately approved capture and analysis identities. Existing prepared authorizations are not silently activated. No missing baseline hashes or actual future durations were invented.

Safest order: separately approve seed 2026 attribution; then777 baseline, capture/parity and attribution checkpoints; then1001 in the same order. Aggregate only independently verified completed results. Commands, pins, fresh-directory requirements and gates are in `RUN_FIVE_SEED_EXPERIMENTS.md`.

## Scientific limits

Only two real seeds have complete reward studies. Current verification does not retroactively authenticate historical source provenance. The earlier Windows WinError5 root cause remains unknown. Hashes establish consistency against trusted pins, not honesty of a privileged controller. Cross-store freshness fences are not one atomic filesystem/SQLite transaction. Identity splitting, tiny-positive sensitivity, basic payments to nonpositive contributors, rounding-sensitive alignment and validation reuse remain limitations. Gini is descriptive, not proof of fairness; counterfactual policies do not establish strategic behavior or an automatically superior policy. All amounts remain virtual, unpaid, nonpayable and drafts unapproved.
