# Final five-seed orchestration engineering report

**Implementation ready for the existing V7 fixed-label Macro-F1 workflow. Real execution remains gated.** Seeds42/123 remain fully validated under their recorded contracts;2026 awaits separately approved capture;777/1001 await matched baselines. No real training, reward attribution, new real ledger, real settlement or approval was executed here.

Machine-readable result: `FINAL_FIVE_SEED_ORCHESTRATION_READINESS.json`, canonical payload SHA-256 `194a60a52417fd2deafd37ff9cf581cb0973ed82309db3e4990180d3751197d1`. Detailed evidence is under `reward_validation/five_seed_orchestration_20261116_01/`. The design was documented in `DESIGN.md` before implementation.

## 1. Answers to the ten requested questions

1. **Yes.** `scripts.reward_analysis_v1` coordinates any verified seed through pinned run-specific configuration and actual V7 terminal evidence. It contains no custom seed paths,19/60-round assertions, fixed selected checkpoint or hardcoded cumulative total. Exact V7 eight-coalition attribution is required; other algorithms/metrics are not newly production supported.
2. **Yes.** `scripts.matched_baseline_v1` prepares disabled baselines and independently verifies every saved model, prediction, original metric, continuity/stopping record, selected/final model and terminal reference. It supports explicitly frozen V7 seeds, including777/1001. Preparation does not execute training.
3. **Yes.** `scripts.aggregate_rewards_v1` handles partial or complete seed sets without code changes. Genuine temporary integration tests cover two and five completed synthetic seeds. It verifies expected source hashes, current capture, budgets, ledger copies, fresh completion, supplied draft and saved fairness/comparison bindings. No Shapley calculation is invoked by aggregation.
4. **Yes.** Raw totals remain duration-dependent. Exact approved/allocated budget shares, allocation/retention fractions and per-executed-round averages are reported alongside descriptive per-seed statistics. Missing seeds are unavailable, not zero.
5. **Yes, within the documented trusted offline-controller boundary.** Real execution needs an exact approved configuration plus a separate enabled permission and explicit execute flag. Catalogs remain empty. No wallet, payment authority, blockchain payload, settlement acceptance or arbitrary module import was added.
6. **Yes.** Final focused tests passed; complete counts and preliminary failures are below. All tests use temporary synthetic evidence; no real research experiment is hidden in unit tests.
7. **Yes.** Before/after source and pinned-file checks passed. Both original ledgers, captures, budgets, reports and drafts remain unchanged. SQLite readers use byte-verified temporary copies, including sidecars where present.
8. **2026:** its matched baseline and disabled guarded capture binding verify. Separate capture approval/allowlist activation, actual capture/parity, then separate analysis approval are still needed. Resolve its exact budget only after genuine verified capture completion.
9. **777:** disabled baseline configuration is prepared, but no matched baseline exists. Separate baseline approval/execution/verification, prospective requirement registration, guarded capture binding/approval/parity, and later analysis approval remain required.
10. **1001:** the same source and approval gates remain as777. No actual duration or budget total has been guessed.

## 2. Files and architecture

| New file | Purpose |
|---|---|
| `scripts/reward_workflow_v1.py` | Shared pinned-reference, safe-path/inventory, source/permission gates, read-only ledger-copy and export primitives. |
| `scripts/reward_analysis_v1.py` | Read-only verification versus separately gated execution; all-stage reward analysis through existing APIs; new isolated outputs and preserved failures. |
| `scripts/matched_baseline_v1.py` | Prepare/verify and separately gated baseline-only execution, with the unchanged existing observer/verifier. Disabled baseline-to-capture binding passes actual guarded preflight against a temporary disabled proposal. |
| `scripts/aggregate_rewards_v1.py` | Read-only completed-result verification, normalized per-seed reporting and descriptive aggregate statistics/exports. |
| `reward_configs/research_workflow_permissions_v1.json` | New versioned **empty** permission catalog; no approved baseline or analysis entry exists. |
| `tests/reward_workflow_fixtures.py` | Tiny generated V7 training/capture/authorization fixtures, all under owned temporary paths. |
| `tests/test_reward_workflow_v1.py` | Full normal/early-stop, exact/prospective, two/five-seed, CLI preparation and failure-gate integration. |
| `tests/test_reward_workflow_integrity.py` | Synthetic file/ledger/report tampering, coverage, duplicate, source/budget/draft and safety checks. |
| `REWARD_ORCHESTRATION_V1.md` | Supported commands, configuration contracts, interpretation and approval boundaries. |
| `reward_validation/five_seed_orchestration_20261116_01/` | Engineering design, preservation checks, final versioned plans, pinned completed-result descriptors, logs and aggregate report. |

No file under `src/`, historical wrapper, existing policy, ledger, captured evidence or completed report was modified. The existing `REWARDS.md` was inspected and preserved; new documentation is separately versioned. No allocation/SQLite schema migration, Shapley, Gini, eligibility, stopping or settlement-authority change was needed.

The orchestrator delegates calculations to the established V7 adapter/framework. Round1 is 100% equal basic allocation, no Shapley/Gini/bonus. Adaptive rounds use actual prior global models, eight exact coalitions, empty/full parity, fixed-label human-validation Macro-F1, exact signed Shapley/efficiency, unchanged Gini and basic_fraction=1/5+normalized_Gini/5. No-positive fallback remains20% basic/80% retained. Exact integer money and Fraction contributions are preserved. Reconstructed coalition model bytes are saved, their utility references reopened/hash-verified, and all rounds pass before SQLite finalization. Existing idempotency, overflow and reconciliation checks remain authoritative.

Original training/configuration references remain distinct from supplementary accounting. Exact-schedule and prospective approvals both work; prospective resolution happens only after independently verified terminal evidence and mandatory trusted registration. Actual round coverage sets the schedule, never CLI counts, the maximum or selected checkpoint.

## 3. Source and execution boundaries

Every new executable workflow configuration pins its full scientific source inventory, the four new orchestration modules and unchanged legacy helpers it reuses. Source/configuration pins are rechecked before ledger writes and at final verification. A changed implementation requires a new reviewed configuration. Preliminary engineering plans were not repinned silently: they remain preserved and stale; **only `final_preparation_v3/` is the final prepared plan set**.

The baseline path calls the existing offline runner only after explicit baseline permission. Capture is false, and EvidenceStore.begin_round is forbidden. The observer delegates original aggregation/evaluation unchanged and copies outputs afterward. Future capture remains the unchanged guarded-v4 execution path. Analysis/aggregation contain no training invocation and block network/training calls during calculation/verification.

Output paths must be absent and isolated. The atomic directory claim prevents a second attempt at the same approved location, including concurrent callers. Existing ledgers are not overwritten or silently resumed. Failures retain staged/report diagnostics and do not retry. Local gates do not authenticate a privileged administrator or provide a global financial entitlement service.

The locked final-test path is rejected before workflow file access; the frozen bundle permits only the existing metadata reference, not test features. No operating-system ACL claim is made. Hashes establish consistency with trusted pins, not signatures, identity, honest training or real payment authorization. Published completed bundles are the aggregation input; filesystem/SQLite checks are source fences rather than a perfectly atomic cross-store snapshot.

## 4. Read-only real two-seed aggregation

The new actual aggregation entry point consumed pinned descriptors for the existing completed studies. It freshly verified V7 source/terminal records, budget binding and ledger coverage; reproduced saved accumulation from temporary ledger copies; revalidated the supplied existing draft; checked cumulative Gini, comparison definitions, per-policy reconciliation and adaptive ledger parity. No real coalition evaluation, Shapley or allocation was rerun. The supplied draft was checked, not persisted again or approved.

| Seed | Executed | Best | Approved units | Allocated | Retained | Allocation fraction | Standard Reward Gini | No-positive rounds |
|---|---:|---:|---:|---:|---:|---|---|---:|
| 42 | 19 | 4 | 190000 | 174000 | 16000 | 87/95 | 24463/87000 | 2 |
| 123 | 60 | 60 | 600000 | 568000 | 32000 | 71/75 | 38681/852000 | 4 |

All amounts are virtual smallest units, precision0.01. These are observations from the existing studies, not new reward entitlements. Participant basic/bonus/total amounts and normalized shares, original validation metrics, sign counts, stability, equal-treatment evidence and both four-policy views are in the aggregate JSON/CSV. Mean/population variance/standard deviation/range operate on actual completed seeds only, with explicit n for undefined measures. Rounds are not independent experimental seeds. No policy is labeled best.

Outputs: `reward_validation/five_seed_orchestration_20261116_01/two_seed_aggregate_v3/aggregate.json`, `aggregate.md`, `participants.csv`, `result_manifest.json`. Canonical aggregate SHA-256 `3d545c4cd642672c7c6fcc1563996d8b8bdc967a38369f7f92b0a251d1874623`. Sample size **2**;2026/777/1001 remain missing. Seed42's baseline lacks standalone predictions/models for every round; its original exact hash and reloaded-prediction contract is preserved, not upgraded to missing-array parity. The matched123/2026 baselines establish contemporaneous comparison, not retroactive historical authentication.

## 5. Final readiness matrix

| Seed | Implementation ready | Baseline ready under recorded contract | Capture | Real rewards | Draft | New execution approved | Fully validated |
|---|---|---|---|---|---|---|---|
| 42 | yes | yes | verified | verified | verified, unapproved | no | yes |
| 123 | yes | yes | verified | verified | verified, unapproved | no | yes |
| 2026 | yes | yes | pending | pending | pending | no | no |
| 777 | yes | no | pending | pending | pending | no | no |
| 1001 | yes | no | pending | pending | pending | no | no |

The JSON separates code compatibility, frozen inputs, baseline, prepared runner, live allowlist, budget registration, capture, reward analysis, draft, fairness, execution authority and overall validation. `capture_execution_ready=false` means there is **no new live execution permission**, including for already completed seeds; it does not mean their old captures failed.2026 is ready to seek capture approval.777/1001 have real baseline preparation, but baseline_ready remains false. Their existing prospective manifests are not newly activated or registered here.

## 6. Prepared configurations and future commands

| Seed | Final prepared configuration | Saved-file SHA-256 |
|---|---|---|
| 777 | `reward_validation/five_seed_orchestration_20261116_01/final_preparation_v3/seed777_baseline_disabled_v1.json` | `09b811c1732fe1a1babc81f6cc09f80c9d13e7c0c8e031e4e8dcd103172c8d2d` |
| 1001 | `reward_validation/five_seed_orchestration_20261116_01/final_preparation_v3/seed1001_baseline_disabled_v1.json` | `8f3eb1b668e045d28f6434da41899a121f7a6006db18b7f94530bba7f98af758` |
| 2026 | `reward_validation/five_seed_orchestration_20261116_01/final_preparation_v3/seed2026_capture_v4.disabled.json` | `8f962c067a865a53468a315198f4717edc63bb2253ae4d9c41334d311d097cf0` |

Seed777, **NOT EXECUTED**, separate approval and exact catalog activation required:

```powershell
.\.venv\Scripts\python.exe -m scripts.matched_baseline_v1 --config reward_validation/five_seed_orchestration_20261116_01/final_preparation_v3/seed777_baseline_disabled_v1.json --config-sha256 09b811c1732fe1a1babc81f6cc09f80c9d13e7c0c8e031e4e8dcd103172c8d2d --execute-approved-baseline
```

Seed1001, **NOT EXECUTED**, separate approval and exact catalog activation required:

```powershell
.\.venv\Scripts\python.exe -m scripts.matched_baseline_v1 --config reward_validation/five_seed_orchestration_20261116_01/final_preparation_v3/seed1001_baseline_disabled_v1.json --config-sha256 8f3eb1b668e045d28f6434da41899a121f7a6006db18b7f94530bba7f98af758 --execute-approved-baseline
```

Seed2026, **NOT EXECUTED**, separate approval and exact catalog activation required:

```powershell
.\.venv\Scripts\python.exe -m scripts.guarded_reward_capture_v4 --config reward_validation/five_seed_orchestration_20261116_01/final_preparation_v3/seed2026_capture_v4.disabled.json --execute-approved-capture
```

These commands currently fail closed without the separate catalog activation. They are not requests to run all stages together. Current rate remains10000 smallest units per verified executed round, precision0.01, simulation/nonpayable. No final schedule or total exists for a missing capture. Held analysis plans have actual_rounds/total_budget unknown; no fake complete configuration is fabricated before capture.

Generic analysis verification/approved execution and aggregation command syntax are documented in `REWARD_ORCHESTRATION_V1.md`. The actual aggregation command used the pinned source list `reward_validation/five_seed_orchestration_20261116_01/final_preparation_v3/completed_seed_sources.json` with saved-file SHA-256 `d8c968575da774b0340cea8d9c0bbe7e5268237a8faeb8405f8f367f7af789d1` and output `reward_validation/five_seed_orchestration_20261116_01/two_seed_aggregate_v3`.

## 7. Testing and corrections

```powershell
.\.venv\Scripts\python.exe -m unittest tests.test_reward_workflow_v1 tests.test_reward_workflow_integrity -v
.\.venv\Scripts\python.exe -m unittest discover -s tests -p "test_reward*.py" -v
.\.venv\Scripts\python.exe -m unittest tests.test_early_stop_server tests.test_central_validation_selection tests.test_v7_comparison.TrainingInvariantTests -v
```

| Final executed suite | Passed | Failed | Errors | Skips |
|---|---:|---:|---:|---:|
| Focused orchestration/integrity, overlapping full suite | 68 | 0 | 0 | 0 |
| Complete reward suite | 1642 | 0 | 0 | 0 |
| Original V7 regression suite | 11 | 0 | 0 | 0 |
| **Unique total** | **1653** | **0** | **0** | **0** |

New tests: **68**. All previous1585 test IDs remain covered; no focused suite is double-counted. Final full log: `full_release_tests.log`; focused log: `focused_release.log`; V7 log: `v7_release.log`. Native exit files are retained. Ruff lint and formatting checks passed for all new/changed Python files and the reward implementation/tests.

Synthetic integration covers early/max completion, exact/prospective budgets, genuine resolution, Round1, all eight games, signed negatives, fallback retention, ledger/duplicate protection, accumulation, completion, unapproved draft/revalidation, five fairness areas, four-policy parity, reports and two/five completed seeds. Failure cases exercise missing/cross-seed baselines, missing/changed models/predictions, source/stopping/budget tampering, resolved-schedule conflict, frozen ledger corruption, missing coverage, invalid drafts/reports, duplicate/incompatible seeds, source hash mismatch, blocked execution, blocked network/training and final-test path rejection.

Preliminary runs are not hidden: the first focused run had one fixture setup error from an absolute policy artifact reference, corrected to the existing relative-reference contract. A later60-test run had three harness errors involving immutable-row corruption and an unclosed temporary SQLite connection; tests now close connections explicitly and alter triggers only in owned destructive fixtures. Final60-test and subsequent expanded runs passed. A CLI import was corrected after lint identified it. Intermediate full runs and read-only aggregation were deliberately stopped before publication to add durable coalition-model references/source fences; neither is claimed as a completed regression or real experiment. Final logs supersede those preliminary logs, which remain preserved. No existing scientific validation was weakened.

## 8. Preservation and limits

Before/after checks verify seed42 capture360 and prior failed attempt108, both original reward ledgers and analysis reports, seed123 capture1097 and matched baseline, seed2026 baseline, previous audit and source/configuration/catalog pins. Historical inventory remains256310 files with unchanged path/size/mtime digest; relevant pinned evidence bodies were independently hashed. The historical all-file metadata inventory is not a body hash of every file. No existing review decision or settlement draft was mutated.

No real training, remaining-seed capture, real reward attribution, new real ledger, payment authority, wallet operation, blockchain operation or final-test feature access occurred. Synthetic fixtures trained tiny generated models only. Original Windows WinError5 cause remains unconfirmed; this engineering work does not claim to fix it.

Known scientific limits remain identity splitting, tiny-positive bonuses, basic payments to nonpositive contributors, deterministic rounding/rank sensitivity and reused-validation overfitting. Negative Shapley does not imply misconduct. Gini alone does not establish fairness. Counterfactual policies apply to a fixed training trajectory; synthetic attacks and future strategic behavior are distinct. There is no significance or universal fairness claim from two or five seeds.

## 9. Safest next checkpoints

**2026 →777 →1001**, one separately approved stage at a time. First approve only2026 capture, activate exactly its pinned guarded entry, compare all models/predictions/metrics/stopping with its verified baseline, then seek separate reward-analysis approval. For777 and1001, first separately approve one prepared capture-disabled baseline each; verify and freeze them, bind/approve captures, register the existing prospective requirement through reviewed activation, verify capture parity, then separately approve analysis. Exact budgets resolve from each capture's actual verified terminal history. Rerun the same aggregator as three/four/five completed bundles become available. Stop here; nothing is authorized for execution by this report.
