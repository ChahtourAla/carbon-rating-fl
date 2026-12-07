# Final five-seed readiness audit

Audit date: 2026-11-16. **Overall: BLOCKED for complete five-seed execution.** No experiment was executed by this audit. Machine-readable matrix: `FINAL_FIVE_SEED_READINESS_AUDIT.json`; canonical payload SHA-256 `b227cd4836baff36827a5ecffec0f65f829e84b39979d3dd0d62f20c733ef91e`.

## A. Executive decision

The tested V7 core handles variable round histories and dynamic registered participant counts. **The code is not yet a fully generalized, turnkey five-seed workflow.** Remaining gaps include seed-specific real-analysis orchestration, prospective resolution restricted to V7, Macro-F1-only evaluation and incomplete five-seed aggregate reporting. These are explicit limits, not passing generalization claims.

Seeds **42 and 123 remain completed_verified**. Seed **2026 is ready_for_capture_approval only**, with a verified matched baseline; no new execution approval or live allowlist activation exists. Seeds **777 and 1001 require matched baselines**, supported baseline orchestration, prospective requirement registration and later capture approval. No real reward work is authorized by test success.

## B. Architecture audit and inspected contracts

Inspected `REWARDS.md`, `FINAL_THREE_SEED_EXECUTION_PLAN.md`, prior readiness reports, seed-42 capture/analysis/completion-resume reports, seed-123 baseline/capture/analysis reports, seed-2026 preflight and matched-baseline reports, frozen five-seed input bundles and live/proposed approval catalogs. Source inspection covered:

| Workflow | Files and conclusion |
|---|---|
| Data and original training | `src/v7_bundle.py`, `src/task.py`, `src/client.py`, `src/v7_runtime.py`, `src/multiclass_fedxgb_bagging.py`, `src/rewards/runner.py`: frozen agency/CADT inputs, prefit preprocessing, human validation, seed propagation and original aggregation are preserved. No training-critical file changed. |
| Capture and replay | `evidence.py`, `capture_diagnostics.py`, `replay.py`, `validation.py`, guarded wrappers v1-v4 and baseline wrappers: fail-closed evidence, staging rename, per-round source/model/metric checks, separate diagnostics. Historical replay remains seed-42-specific; v4 is a separate restricted remaining-seed wrapper. |
| General framework | `framework.py`, `schema.py`, `registry.py`, `policy.py`, adapter configuration/V7: arbitrary stable IDs and variable participant counts in the core; fixed three-agency mapping belongs to V7. Generic adapter protocols exist, but production CLI only registers V7. |
| Evaluation and attribution | `coalitions.py`, `evaluation.py`, `metrics.py`, `shapley.py`: actual pre-round model, all eight V7 coalitions, empty/full parity, fixed-label Macro-F1 `[0,1,2]`, exact Fraction utilities and signed Shapley efficiency. Missing/invalid games hold attribution. |
| Allocation | `gini.py`, `allocation.py`, `rounding.py`: exact positive payable scores, normalized Contribution Gini, deterministic largest-remainder rounding and complete reconciliation. No math changes. |
| Authorization | `budget.py`, `prospective.py`: original training references remain separate from later research budgets; exact/prospective/resolved formats and trusted expected hashes are distinguished. New prospective resolution currently verifies V7 specifically. |
| Storage/history | `storage.py`, `accumulation.py`: SQLite schema v2, immutable run/policy/registry/budget bindings, BEGIN IMMEDIATE writes, uniqueness/foreign keys, atomic rollback, integer lines, exact reread/accumulation, gaps/held rounds not zero. |
| Completion/drafts/review | `completion.py`, `settlement.py`, `approval.py`, `review_storage.py`: adapter stopping replay, complete executed-round coverage, current source/snapshot revalidation, one consolidated line per participant, nonpayable draft only. No actual payment authority. |
| Fairness/comparison/reports | `fairness.py`, `fairness_metrics.py`, `comparison.py`, `comparison_policies.py`, `manipulation.py`, `manipulation_scenarios.py`, `reporting.py`, CLI, `reproducibility.py`: five descriptive fairness areas, four policies, exact adaptive parity, JSON/Markdown/CSV exports. Existing two-seed normalized export is preserved; generic five-seed aggregate implementation remains missing. |

All source paths in the last seven rows are under `src/rewards/` unless otherwise stated. Machine evidence `reward_validation/five_seed_audit_20261116_01/read_only_verification.json` records the full source/environment inventory, configuration bodies, input pins and test-coverage inventory.

## C. Five-seed status and baseline evidence

| Seed | Existing verified capture / best | Baseline classification in this audit | Readiness | New execution authorization |
|---|---|---|---|---|
| 42 | 19 / 4; full reward study | partially_comparable under the expanded standalone-artifact checklist; original exact model-hash parity remains verified | completed_verified | None; prior attempt must not be repeated |
| 123 | 60 / 60; full reward study | verified_exact_comparable matched baseline | completed_verified | None; prior attempt must not be repeated |
| 2026 | No capture; matched baseline 60 / 60 | verified_exact_comparable matched baseline | ready_for_capture_approval | Not granted; live activation absent |
| 777 | No new capture; historical exports 38 / 23 | partially_comparable | requires_matched_baseline | Not granted |
| 1001 | No new capture; historical exports 49 / 34 | partially_comparable | requires_matched_baseline | Not granted |

Historical counts are observed exports, **not assumed future durations**. The focused historical search inspected filename/metadata candidates in selection and equivalence trees, excluding final-test/data paths. See `historical_baseline_inventory.json`: selected source model bytes and contiguous exported histories verify, but historical source revisions and complete per-round prediction/model provenance remain incomplete. Candidate inventories are not proof that every candidate is authentic.

Seed 42's original baseline stores 19 per-round model hashes, selected/final model files, configuration, history and terminal references. It lacks standalone models/prediction arrays for every round. Its original capture report explicitly verifies all 19 exact model hashes and reloaded-model prediction consistency; direct saved-baseline prediction comparison is only available for selected/final models. This inventory limitation does **not** reverse that verified study or justify retraining it. Do not relabel derived prediction checks as comparisons with missing baseline arrays.

Seed 123 and 2026 matched baselines contain all 60 per-round global models and prediction arrays, continuity and stopping records. Seed 2026 native inventory: `reward_validation/step18_seed2026_baseline_attempt_01/baseline_inventory_v1.json`, saved-file SHA-256 `91ffdc2fa1d29a1375e3cc70b2b3d2f8f91efa8fee61263e2e62451860524253`. Baseline report: `SEED2026_MATCHED_BASELINE_REPORT.md`. Its success does not authenticate every historical source detail.

## D. Frozen configuration, software and scientific consistency

For all five seeds this audit loaded and hash-verified the 16 permitted bundle files plus each pinned manifest, then checked existing fitted preprocessing and human validation without predicting models or fitting real data. Metadata-only `locked_test_reference.json` is not final-test feature access.

| Seed | Frozen input manifest saved-file SHA-256 |
|---|---|
| 1001 | `6d08c0b64242e99bc913549ca50922b00b1a6da4702043f947fb4ca5a5ee2def` |
| 123 | `dbbad0afa0e33ce8de94e87e916325dc9079f9e1ad73ee51de6c8c3d5f2285b1` |
| 2026 | `102b5ececc96588e3ae736409e67a73150ae97f7549a461077c42b0aacd7b502` |
| 42 | `fe6b6281f1a0db480d9d4ba06f524fe87b62e32082afc2962eea93ec7291ee84` |
| 777 | `5b4c44ebc80d583ffb51b5fde91b0dbc645dd468e560e274e53824a793790413` |

Every seed is in frozen set `[42,123,2026,777,1001]`. Maximum rounds **60**, patience **15**, minimum cycles **15**, strict improvement **score > best_score + 1e-12**. Genuine improvement resets the counter; otherwise it increments, and stopping is gated by minimum cycles. Selection retains the actual best model; rewards include all executed rounds, not only rounds through the selected checkpoint.

V7 uses agency/CADT bagging, Calyx/0, BeZero/1, Sylvera/2 in original order, one local boosting update, three classes, `multi:softprob`, hist, eta .03, depth 5, min_child_weight 1, subsample .8, colsample .8, alpha 0, lambda 2, gamma 0, nthread 1. Seed appears in model and partition configuration. Exact full configurations are in the machine evidence. The original stopping and aggregation implementations are unchanged.

Python **3.12.13**, XGBoost **3.1.3**, NumPy **2.3.3**, scikit-learn **1.7.2**, Flower **1.25.0**, pandas **2.3.2**, joblib **1.5.2**, project **0.0.3**, Windows 11 build 26300. Prepared bundle dependency records match the current runtime. Observed Git HEAD `23902f1fe983082a794aacb961f4373111695c57`; the actual source SHA-256 inventory, not HEAD alone, establishes current content consistency.

Validation, client partitions and fitted preprocessors are **seed-specific**; their byte hashes differ. Feature schema, human-label methodology, class mapping, metric definition, FL algorithm and reward rules are consistent. Exact parity is same-seed only. Historical V7 stopping metrics and later fixed-label reward-evaluation metrics remain distinct contracts.

## E. Reward, fairness, conservation and scalability

Round 1 distributes the entire budget equally among verified basic-eligible participants with deterministic integer rounding. It has no attribution, Gini or bonus. From Round 2, complete exact games retain negative/zero contributions; only positive payable scores receive bonus weight. For positive payable scores, **basic_fraction = 1/5 + normalized_contribution_gini/5**. With none, basic gets 20%, retained gets 80%, and Contribution Gini is unavailable. Retained amounts are not participant balances and do not roll forward. Unknown eligibility/evidence is not a verified zero.

Each approved, verified executed round has **10,000 smallest units**, precision **0.01**. Integer basic + bonus + retained equals the round budget; sums are checked for signed 64-bit overflow. Tie-breaking is deterministic and auditable, including one-unit differences for equivalent ideal allocations. Dynamic IDs/counts 1,2,3,4,5,10 are covered across the framework and downstream tests. Exact enumeration defaults to at most 12 participants / 4096 coalitions; approximation settings are isolated, disabled and never silently substituted.

Fairness covers standard/normalized Reward Gini (all registered and eligible populations), signed/positive-score alignment, equivalent-input treatment with rounding audit, adjacent-round stability, and descriptive manipulation risks. Undefined zero denominators, constant ranks, gaps and tiny values are represented explicitly. No Jain index or arbitrary overall fairness score is used. Gini measures inequality, not proof of fairness. Negative contribution is not evidence of misconduct.

Comparison policies are equal, contribution-only, fixed20/80 and adaptive; they share participants, eligibility, exact contributions, budgets and source rounds. Primary excludes Round 1; secondary uses identical saved equal Round 1. Saved adaptive comparison summaries for both completed seeds match verified ledger accumulations exactly. No counterfactual entitlements are created.

Cross-seed reporting must preserve raw duration-dependent amounts and also approved/allocated budget shares, retention/allocation fractions, average per-round units, Gini, alignment, stability and fallback frequency. Existing two-seed exports contain these measures. `reproducibility.py` lists future aggregate requirements but does not implement a complete five-seed statistical/export workflow. Summed Shapley across different trajectories is not a duration-independent effect or independent-seed sample. No five-seed conclusion is warranted from two seeds.

## F. Budget authorization and ledger verification

Seed 42 retains its exact 19-round approval, canonical hash `8af8a8b0adebd348545b84e15227aeea68d400ab8ae9bd71a9044dea68a932ef`. It was an explicit supplementary decision **after training**, not an original hyperparameter. Seed 123 retains its prospective approval `7ecc223e99fc7dfccbc3b85f09545a0ae32f4dc704d90c074e67c6a227d2da3c` and resolved schedule `43c329b276beb4d8298ee4c955a04573bcbca04921645666b0677d500cb0e3f1`.

| Remaining seed | Existing prospective canonical SHA-256 |
|---|---|
| 2026 | `bb8c6c499bee9c280add226fee6876eb4ec6732ff18a778e7002b927fd82246a` |
| 777 | `08bf5df9804e7d2392bb27fd16298dfb917ea9dd0298b5998c8bec60aba97e0e` |
| 1001 | `f09067e6367184b48f8fa691b4104c2f2d154ce82a533fc03cdb1798a61d966c` |

Their rate is 10,000/.01 with frozen bounds 1..60; no exact schedule or actual total is created for remaining seeds. Paths and source references were verified using `ProspectiveAuthorization`, not raw-file hashing assumptions. The trusted requirement catalog contains 123/2026 only. Seed777/1001 manifests are prepared rate authorizations, **not registered live bindings or execution approvals**. Registration proposals remain unapplied.

Historical framework_v1, exact-budget v2 and prospective v3 request formats remain explicit; SQLite remains schema v2. New bound records include verified references in canonical allocation hashes and frozen run bindings. Identical retries do not increase totals; conflicts, changed manifests/rates, wrong run/seed, unsupported precision and registered-run downgrade attempts fail. A missing live requirement row is a real pre-finalization blocker for 777/1001, not permission to use legacy records.

Both original SQLite files were **copied with byte verification into temporary directories**, including sidecars where present. Only copies were opened read-only, avoiding original WAL/SHM effects. `read_run_snapshot` and accumulation validation reproduced every saved accumulation exactly: 19/57 and 60/180 allocations/participant lines. No new research ledger was created or written.

| Preserved study | Budget | Allocated | Retained | Calyx | BeZero | Sylvera |
|---|---:|---:|---:|---:|---:|---:|
| Seed42, 19 rounds | 190000 | 174000 | 16000 | 29446 | 41719 | 102835 |
| Seed123, 60 rounds | 600000 | 568000 | 32000 | 187815 | 170752 | 209433 |

All amounts above are smallest virtual units. Allocation rates are 87/95 and 71/75, respectively; raw totals must not be compared without these duration/budget differences. Full participant shares and per-round averages are in `saved_report_consistency.json`. No reward was recalculated and overwritten. Existing completion and draft canonical contents, round coverage, participant subtotals, reconciliation and saved adaptive comparison parity were independently checked. Existing descriptive reports were content-verified; this audit did not rerun real coalition evaluation or generate fresh real drafts/fairness results.

## G. Preparation-only changes and unresolved code gaps

New `scripts/guarded_reward_capture_v4.py` is a separately versioned copy of the pinned v3 pathway restricted to remaining seeds2026/777/1001. It still requires an exact identity/configuration hash approval, prospective pin, source pins, same-seed baseline, fresh protected output, offline environment, explicit execute flag and execution-enabled catalog entry. Atomic attempt-directory creation prevents reuse/concurrent attempts at that location; it is an operational guard, not authentication against a privileged catalog editor. The old v1/v2/v3 wrappers and historical pins were not edited.

New `reward_configs/guarded_capture_approvals_v4.json` is **empty**. No live row, budget requirement or execution was activated. New synthetic tests `test_reward_guarded_capture_v4.py` exercise 28 cases for each remaining seed (84 tests), including bad pins, wrong seed/run, unsafe outputs, baseline mismatch, commit failure preservation, direct prediction parity and no retry. `test_reward_audit_smoke.py` adds ten genuine temporary workflow/failure smoke tests. Audit helpers only inspect/read references or write new audit records.

Remaining code/contract work, **not silently implemented**:

1. `scripts/analyze_reward_capture.py`, `scripts/analyze_seed123_rewards.py` and `src/rewards/replay.py` retain historical seed/path pins and19/60-round assertions, including a fixed selected-round field in seed123 reporting. They must not be reused by changing globals or overriding pins. A separately versioned, verified analysis configuration/source-reference contract is needed for the three future studies. Core calculations already accept dynamic executed rounds. This gate must be resolved before future real attribution, not discovered after it starts.
2. Only `scripts/seed123_baseline.py` and `scripts/seed2026_baseline.py` offer the matched-baseline CLI. Seeds777/1001 need a reviewed versioned baseline orchestration/configuration path, then separate one-attempt baseline execution approval. No training-critical change is indicated.
3. `metrics.EvaluationSpec` only implements Macro-F1/MAXIMIZE/zero_division0; arbitrary metric support would require an explicit scientific/evaluation contract extension. This is not a blocker for the frozen V7 study.
4. `prospective.py` and adapter configuration accept V7 production evidence only. Future non-V7 prospective resolution needs an approved adapter-dispatch contract; synthetic generic adapters do not establish production support. Not a blocker for these five V7 seeds.
5. Five-seed aggregate/export automation is incomplete. A read-only, normalized aggregator with source/budget pins and missing-seed handling is needed before claiming the final five-seed research report complete.
6. v4 retains the historical optional-prediction baseline branch; the verified2026 configuration supplies all arrays and is tested directly. Future777/1001 exact-baseline readiness must require a full pinned per-round model/prediction inventory; a mere preflight label is insufficient.

These gaps are documented rather than weakening scientific, evidence or approval contracts. No V7 training source, reward mathematics, schema migration, settlement authority or completed result was changed.

## H. Tests and checks actually executed

Before execution, inspected the test entry points and temporary-fixture paths. The following suites use synthetic fixtures, mocks and local verification; none launches real research training. Synthetic tiny model training is explicitly distinct from a real-data seed execution.

```powershell
.\.venv\Scripts\python.exe -m unittest tests.test_reward_guarded_capture_v4 tests.test_reward_audit_smoke -v
.\.venv\Scripts\python.exe -m unittest discover -s tests -p "test_reward*.py" -v
.\.venv\Scripts\python.exe -m unittest tests.test_early_stop_server tests.test_central_validation_selection tests.test_v7_comparison.TrainingInvariantTests -v
```

| Suite | Passed | Failed | Errors | Skips |
|---|---:|---:|---:|---:|
| Focused new tests, included again in full suite | 94 | 0 | 0 | 0 |
| Complete reward discovery | 1574 | 0 | 0 | 0 |
| Separate original V7 regression suite | 11 | 0 | 0 | 0 |
| **Unique full-suite total** | **1585** | **0** | **0** | **0** |

The new 94 tests are not counted twice. The previous1451 baseline and subsequent preparation tests remain covered; discovery inventory has 1585 unique IDs and no loader errors. Logs and native process exits are in `reward_validation/five_seed_audit_20261116_01`. Full discovery includes focused budget/resolution, storage, historical hashes, stopping, baseline, evidence, coalition, efficiency, allocation, completion, settlement, fairness, comparison, CLI/reporting, reproducibility, tampering and safety suites. Ten new smoke cases cover valid maximum and early stopping, missing baseline, incorrect source, incorrect budget, missing coalition, failed round4 commit, incomplete reward coverage, duplicate allocation and missing terminal evidence.

Ruff lint and format checks passed for reward modules, all reward tests, historical/new guarded wrappers and audit helper Python files. Exact paths/commands and outcomes are recorded in lint/format logs. Initial helper-only Fraction serialization used the evidence serializer incorrectly; it was corrected to the accumulation record's existing exact serializer, then verification passed. No production contract or source data was changed by that helper error. Initial formatting findings were corrected in new audit helpers only. Full regression failures: zero.

Coverage limitations remain: no unit test proves external process/antivirus handle behavior, production identity authentication, general-metric correctness, implemented approximate Shapley, complete five-seed aggregate analysis or real2026/777/1001 capture parity. The prior Windows WinError5 cause remains unconfirmed; synthetic19-round success is not proof of a permanent fix.

## I. Preservation and safety

Before/after content verification passed for seed42 capture360, failed attempt108 and original log, seed42 analysis238 plus completion-resume51, seed123 analysis741, matched baseline141, capture1097 plus its audit48, seed2026 baseline141 and verification checkpoint21, plus prior preparation/source pin records. Counts overlap by manifest scope and must not be summed as unique research files. Historical inventory remains **256310** with metadata digest `db6822c151ea8af4bde61efaf65bd9911d11905a461579e2101731b59c4dfb39`. That is a path/size/mtime inventory, not a body hash for every historical file; relevant pinned evidence bodies were hashed separately.

No real-data FL training, new research capture, real coalition/Shapley evaluation, new real ledger, fresh real settlement, review decision, wallet operation, payment or blockchain call occurred. No locked final-test features were opened. Approved execution paths exclude test features and refuse live gateway transport; this is a controlled code-path guarantee, not an operating-system access-control proof. Privileged callers could bypass local catalogs/code. Local hashes detect changes relative to trusted pins; they are not signatures or independent controller authentication.

SQLite and filesystem evidence cannot share a fully atomic snapshot. Current optimistic source fences detect observed changes; future approval must recheck again. Rewards remain virtual, unpaid, nonpayable and unapproved even after successful completion. There is no implemented real single-payout authorization or wallet mapping. Identity splitting, tiny-positive bonuses, basic payment to nonpositive contributors, rounding-sensitive ranks and validation reuse/overfitting remain scientific limitations. No agency misconduct or universal policy superiority is inferred.

## J. Execution configurations and nonexecuted commands

Seed2026 **new disabled** configuration: `reward_validation/five_seed_audit_20261116_01/guarded_seed2026_capture_v4.disabled.json`; saved-file SHA-256 `8f962c067a865a53468a315198f4717edc63bb2253ae4d9c41334d311d097cf0`. Runner source SHA-256 `8c260db832d21435db8bcb8bb31131cb368c7e8657a7878db64c0bb162cd29e0`. It preserves intended run `seed2026_guarded_capture_attempt_01`, absent isolated directory `reward_validation/step18_seed2026_guarded_attempt_01/`, verified baseline and original prospective pin. Proposed catalog `reward_validation/five_seed_audit_20261116_01/guarded_v4_registration_request.NOT_APPLIED.json` has execution_enabled=false. Preflight passed using that **temporary in-memory catalog substitution only**; actual live preflight rejects it with `configuration/run/seed not explicitly allowlisted`. No catalog was activated. Old v3 final configuration/pins remain intact.

Supported future command, **NOT EXECUTED; requires separate approval and audited activation of these exact pins first**:

```powershell
.\.venv\Scripts\python.exe -m scripts.guarded_reward_capture_v4 --config reward_validation/five_seed_audit_20261116_01/guarded_seed2026_capture_v4.disabled.json --execute-approved-capture
```

This command currently fails closed. Reverify source, environment, hashes, absent output, available space/write/rename behavior and baseline immediately before an approved run; today's disk/preflight observation is not a future guarantee.

Seeds777/1001 retain Step20 `seed777_capture_plan_v1.held.json` / `seed1001_capture_plan_v1.held.json`, plus new `reward_validation/five_seed_audit_20261116_01/seed777_baseline_recovery_plan.disabled.json` and `seed1001_baseline_recovery_plan.disabled.json`. They have no verified baseline pin or supported baseline command. No executable capture/baseline command is fabricated. Their prospective manifest hashes above remain separate; no resolved schedule or predicted total exists. Intended output directories remain absent and distinct.

## K. Final execution-readiness matrix

| Requirement | 2026 | 777 | 1001 |
|---|---|---|---|
| Frozen config/input/dependency hashes verified | yes | yes | yes |
| Current training source pins verified | yes | yes | yes |
| Exact contemporaneous baseline | yes,60rounds | no | no |
| Prospective rate manifest prepared/valid | yes | yes | yes |
| Prospective requirement live registration | yes | **missing** | **missing** |
| Guarded code supports seed | v4 and oldv3 | newv4 | newv4 |
| Runnable pinned capture config | disabledv4; oldv3 also preserved | held, baseline absent | held, baseline absent |
| New configuration live approval/activation | **no** | **no** | **no** |
| Isolated future output absent | yes | yes | yes |
| Regression tests | passed | passed | passed |
| Generalized real-analysis orchestration ready | **no** | **no** | **no** |
| Ready for capture approval | **yes, capture only** | **no** | **no** |
| Full reward experiment ready | **no** | **no** | **no** |
| Primary status | ready_for_capture_approval | requires_matched_baseline | requires_matched_baseline |

Every blocker is recorded separately in the JSON, including runner allowlist, source provenance, budget registration and analysis implementation gaps. No prepared file is treated as authorization.

## L. Safest completion order

1. Review the documented versioned analysis/baseline orchestration and aggregate-reporting gaps before further reward experiments. Preserve all completed source pins; add new versions rather than patching historical scripts. No training/math change is indicated.
2. **2026 first**: separately approve one exact-pinned guarded capture attempt, then activate only that configuration. Compare all models/predictions/metrics/stopping against its verified same-seed baseline. Stop on mismatch; no retry. After capture review and analysis-contract readiness, separately approve attribution, resolve the existing prospective budget from verified actual rounds, and run the nonpayable pipeline.
3. **777 next**: prepare/test a pinned baseline configuration; separately approve one capture-disabled baseline. Verify every round/model/prediction and stopping record without inventing historical provenance. Register its prepared prospective requirement through reviewed activation, prepare the now-bound capture config, seek separate capture approval, verify exact parity, then seek separate reward-analysis approval.
4. **1001 last**: follow the same distinct baseline, registration, capture, parity and reward-analysis approval gates. Do not assume historical49 rounds or selected34 will recur.
5. Only after all five independently verified studies exist, generate a source-bound normalized five-seed comparison with actual durations, budgets, missing-data status and scientific limitations. No five-seed conclusion now.

**Answer to the final questions:** code fully ready for every generalized workflow: **no**; completed validated studies: **42/123**; next capture-approval candidate: **2026 only**; remaining baseline/registration/orchestration/approval gaps are listed above; safe order **2026 → 777 → 1001**, one separately approved checkpoint at a time. Stop here; this audit authorizes no experiment.
