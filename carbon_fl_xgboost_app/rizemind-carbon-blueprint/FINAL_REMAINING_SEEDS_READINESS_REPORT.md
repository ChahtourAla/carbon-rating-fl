# Final remaining-seeds readiness audit

Audit date: 2026-11-16. Scope: inspection only, seeds **2026, 777 and 1001**.

**Overall technical readiness: BLOCKED. Execution authorization: BLOCKED.**

No experiment was started. No training, model prediction/evaluation, coalition reconstruction, Shapley attribution, research reward allocation, ledger creation, settlement decision, blockchain operation or locked final-test evaluation was performed. Only new audit documents, logs and inspection helpers were written. Existing configurations and research artifacts were not modified.

## 1. Scope and inspected implementation

The audit inspected these pipeline components and their source/hash contracts:

| Area | Main files |
|---|---|
| Frozen inputs, preprocessing and partition isolation | `src/v7_bundle.py`, `src/rewards/runner.py`, all three frozen input manifests, client manifests, feature schemas and execution configurations |
| Client training and aggregation | `src/client.py`, `src/task.py`, `src/multiclass_fedxgb_bagging.py`, `src/v7_runtime.py` |
| General interfaces and adapter selection | `src/rewards/framework.py`, `schema.py`, `registry.py`, `policy.py`, `adapters/configuration.py`, `adapters/v7.py` |
| Coalition and contribution evidence | `coalitions.py`, `evaluation.py`, `metrics.py`, `shapley.py` |
| Reward mathematics | `allocation.py`, `gini.py`, `rounding.py` |
| Persistence, history and completion | `storage.py`, `accumulation.py`, `completion.py` |
| Offline consolidated drafts and review | `settlement.py`, `approval.py` |
| Fairness and comparisons | `fairness.py`, `fairness_metrics.py`, `comparison.py`, `comparison_policies.py`, `manipulation.py` |
| Budget provenance | `budget.py`, `prospective.py`, prospective requirement catalog, existing seed-2026 authorization |
| Evidence and orchestration | `evidence.py`, `replay.py`, `reproducibility.py`, `cli.py`, `reporting.py`, `scripts/guarded_reward_capture_v3.py`, `scripts/seed2026_baseline.py` |

Paths in this table without a directory prefix are under `src/rewards/`. The machine-readable source hashes and AST function inventory are in `reward_validation/final_remaining_seeds_audit_20261116_01/supplementary_source_checks.json`. Test names were inventoried without importing or executing their fixtures in `coverage_inventory.json`.

### Generality: supported, with explicit limits

- General registries support stable arbitrary string IDs and dynamic participant counts. Generic reward arithmetic does not load datasets or train models. Exact attribution defaults to a maximum of **12 participants / 4,096 coalitions**; it is not an unbounded scalable Shapley implementation. Approximation is disabled.
- The adapter protocol separates evidence verification, reconstruction and evaluation from monetary calculations. Synthetic non-V7 adapter tests exist. The production CLI adapter allowlist currently contains **only `v7_xgboost_v1`**. Another FL algorithm is not production-supported merely because the interface can accommodate it.
- `EvaluationSpec` supports configurable integer class-label sets, but **only Macro-F1, maximize direction and zero_division=0 are implemented**. Arbitrary configurable metrics or regression-task evaluation are not implemented. Unsupported metric choices are rejected.
- V7 intentionally requires three agency clients and its original classification configuration. This is an adapter/training constraint, not a hardcoded participant count in general allocation or accumulation mathematics.
- No V7 training or reward implementation was changed by this audit.

## 2. Environment, source and dependency verification

The current source/environment snapshot matches the preserved seed-2026 preparation snapshot and its verified seed-123 comparison references. Existing wrapper/catalog source pins were independently checked against `step18_seed2026_preflight_01/source_pinning.json` and remain unchanged.

| Dependency | Verified version |
|---|---|
| Python | 3.12.13 |
| XGBoost | 3.1.3 |
| NumPy | 2.3.3 |
| scikit-learn | 1.7.2 |
| Flower | 1.25.0 |
| pandas | 2.3.2 |
| joblib | 1.5.2 |
| rizemind | 0.0.3 |
| OS | Windows-11-10.0.26300-SP0 |

The same versions match each frozen bundle's preparation metadata. The source revision is preserved as a content-addressed source snapshot; this is not a claim that historical exports contain a complete authenticated Git revision.

## 3. Frozen configuration and dataset checks

All **three frozen input configurations are valid at the inspected input-bundle level**. This does not make all three execution configurations ready.

For each seed the audit verified all 16 manifest-listed files and the manifest's pin in `artifacts/v7_inputs/input_lock.json`. It checked safe file roles and containment before reading them. It verified:

- Correct seed in the manifest, run configuration, partition seed and XGBoost parameters; membership in `[42, 123, 2026, 777, 1001]`.
- Original V7 bagging strategy, one local boosting round, fixed client order Calyx/0, BeZero/1, Sylvera/2, and declared client sample counts.
- Training rows are labelled as training; training/validation project IDs are disjoint.
- Validation rows are human-labelled, not CADT-predicted, and in the validation split. Labels are finite and in the declared `[0,1,2]` set.
- The hash-verified fitted preprocessor's input features match the frozen feature schema. It was not fitted or refitted. No model inference was performed.
- **Maximum rounds 60; patience 15; minimum cycles 15; strict improvement `score > best_score + 1e-12`.** The optional explicit min_delta was checked using the existing adapter validator.
- The actual client loader propagates the frozen bundle's XGBoost parameters, including the seed, into training. Client/update order and original best-checkpoint selection remain unchanged.

| Seed | Frozen manifest SHA-256 |
|---|---|
| 2026 | `102b5ececc96588e3ae736409e67a73150ae97f7549a461077c42b0aacd7b502` |
| 777 | `5b4c44ebc80d583ffb51b5fde91b0dbc645dd468e560e274e53824a793790413` |
| 1001 | `6d08c0b64242e99bc913549ca50922b00b1a6da4702043f947fb4ca5a5ee2def` |

These seeds use the same intended preprocessing/validation methodology and feature schema. Seed-specific partitions, fitted artifacts and validation data have distinct hashes; identical data bytes across seeds are not claimed.

### Locked final test and audit execution safety

The controlled input bundles explicitly exclude final-test features. The offline strategy receives `dtest=None`; reward evaluation loads only pinned human-validation inputs and never refits preprocessing. A metadata-only `locked_test_reference.json` was hashed; locked final-test feature records were not opened.

**This is a code-path exclusion, not an OS access-control guarantee.** The audit did not establish that a privileged process cannot read final-test files elsewhere. Existing original live/server paths remain outside the approved offline execution route.

Audit helpers do not call any runner execute function, client fit, model train/predict, attribution, coalition evaluator or ledger writer. Only inspected no-training tests were selected. No execution CLI flag was supplied to an experiment script.

## 4. Seed-by-seed readiness and baseline status

| Seed | Input configuration | Technical readiness for full guarded study | Execution authorization | Baseline and execution blockers |
|---|---|---|---|---|
| 2026 | Valid | **BLOCKED** | **BLOCKED** | Required matched capture-disabled baseline has not executed; capture template has no verified inventory; capture catalog remains disabled |
| 777 | Valid | **BLOCKED** | **BLOCKED** | Exact same-seed baseline comparability not established; no approved prospective authorization, dedicated guarded configuration, run identity or output path |
| 1001 | Valid | **BLOCKED** | **BLOCKED** | Exact same-seed baseline comparability not established; no approved prospective authorization, dedicated guarded configuration, run identity or output path |

The existing seed-2026 classification **`requires_seed2026_matched_baseline` remains in force**. Its historical baseline is **`partially_comparable`**. The prepared baseline attempt directory does not exist, the capture attempt directory does not exist, and the required baseline inventory is absent. No alternate same-seed matched-baseline inventory was found in the research validation outputs.

Historical source exports contain the following observations, not verified future-run outcomes:

| Seed | Historical score records | Historically declared selected round |
|---|---:|---:|
| 2026 | 60 | 60 |
| 777 | 38 | 23 |
| 1001 | 49 | 34 |

These numbers must not be imposed on future training or used to resolve future budgets. For seeds 777/1001 this audit verified the frozen source-export files, not a complete contemporaneously pinned per-round baseline. Dedicated baseline provenance assessment is still required before deciding whether a new matched baseline is needed.

The earlier seed-2026 historical inspection reproduced the selected-model validation metrics and matched five complete historical metric/model exports, but found missing complete per-round models/predictions and source/dependency provenance. This audit preserved that finding and did not re-evaluate a model. Test success does not fill those evidence gaps.

### Output isolation

The prepared seed-2026 baseline and capture use distinct, absent directories:

- Baseline: `reward_validation/step18_seed2026_baseline_attempt_01/`.
- Capture: `reward_validation/step18_seed2026_guarded_attempt_01/`.

They are separate from seed-42/123 results and historical input roots. Existing runners require fresh directories, reject protected-path overlap and links, and atomically claim a new attempt. Conflicts fail rather than overwrite or merge. Diagnostics must remain separate from canonical evidence.

No approved output directories have yet been assigned to seeds 777/1001. Therefore isolation of their future configured outputs **cannot yet be certified**. Do not copy another seed's configuration or merely substitute a seed number.

## 5. Prospective budget and reward-system correctness

Seed 2026 has a valid unchanged prospective authorization:

- Intended run: `seed2026_guarded_capture_attempt_01`.
- Experiment: `reward_validation_step18_guarded`.
- Canonical authorization hash: `bb8c6c499bee9c280add226fee6876eb4ec6732ff18a778e7002b927fd82246a`.
- Rate: **10,000 integer smallest units per verified executed round**, precision **0.01**.
- Approved bounds: 1 through the frozen maximum of 60 rounds.
- Scope: simulation, explicitly nonpayable.

No exact schedule or total budget has been resolved. The implemented resolver derives the round set from verified terminal/round evidence, not a CLI count, selected checkpoint or configured maximum; the later exact binding retains the original prospective reference. Current catalogs contain no corresponding seed-777/1001 prospective authorizations. An intended comparable rate is not a substitute for a seed-specific approved manifest.

The rate is **not a universal hardcoded budget default** in the generic framework. Historical versions remain readable under their original rules. The approved rate becomes authoritative for the designated run through the prospective/resolved binding and trusted requirement catalog, including downgrade rejection.

| Property | Implementation finding |
|---|---|
| Round 1 | All budget is equal basic payments among verified eligible registered participants; no Shapley, bonus or Gini |
| Adaptive rounds | Verified signed contributions from the complete attribution game are preserved; no participant is erased from attribution merely because payment eligibility is denied |
| Positive contribution | Bonus score is positive only with valid basic/bonus permission; bonus is proportional to eligible positive scores |
| Zero/negative contribution | Original sign retained; eligible participant may still receive basic payment, no bonus |
| Missing evidence/eligibility | Held; not silently converted to zero or fallback |
| Adaptive split | Exact alpha = 1/5 + (1/5 × normalized Contribution Gini), basic fraction 20–40% |
| No-positive fallback | 20% equal basic, no bonus, 80% retained; Gini unavailable |
| No eligible participants | Entire budget retained when evidence is complete |
| Rounding | Integer finalized units, exact Fraction intermediate arithmetic, deterministic largest remainder, stable-ID-based declared/rotating order; no display-name or submission-order priority |
| Conservation | Participant total = basic + bonus; round budget = allocated + retained; cumulative totals recheck the same equations and signed-64-bit storage/sum limits |
| Accumulation | Sum verified finalized source rounds per explicit run/scope/policy/registry; no mutable balance increments; held/missing rounds flagged and excluded |
| Ledger | Parameterized SQL, foreign keys, unique run/round constraints, frozen bindings, BEGIN IMMEDIATE transactions and content checks; identical retries return the saved record, conflicts are rejected |
| Read-time safety | Allocation hashes, source references and frozen supplementary budget binding are verified again on reads and downstream use |

### Completion and the meaning of payout eligibility

Completion verifies the actual stopping/termination history and all executed-round reward coverage. Accumulation alone cannot declare success. Failed, interrupted, unknown or incomplete runs cannot produce an accepted complete settlement draft.

After successful completion, the system can produce **one consolidated nonpayable draft line per registered participant**, with basic/bonus subtotals and retained funds separate. Draft preparation rechecks current evidence and a consistent ledger snapshot; review revalidation checks freshness again.

**There is no actual payout eligibility in the current implementation.** SQLite allocations have `payable=0`; drafts require `payable=False`, `payment_authorized=False` and `entitlement_created=False`. Offline research approval also does not authorize payment. Thus “one payout after completion” is represented only by a consolidated offline research draft, not a live transfer facility. No token payment occurs during training or afterward through these reward paths.

## 6. Fairness, attribution integrity and edge cases

- General exact Shapley uses the complete coalition set and exact rational marginal weights. It verifies source utility hashes, round/run/policy/registry bindings and exact efficiency. The empty utility is baseline-relative zero.
- V7 coalition reconstruction starts from the actual previous-round model, preserves its tree prefix, and checks empty/full parity against actual saved aggregation. It does not replace the previous model with the final selected checkpoint or retrain for reward evaluation.
- The reward evaluator pins frozen human-validation evidence, preprocessing, sample identity and fixed class labels. Original training Macro-F1 and the reward evaluator's fixed-label Macro-F1 remain separately identified.
- Contribution Gini uses nonnegative payable scores over basic-eligible participants including zeros. Reward Gini is descriptive and is not the adaptive formula's input. Zero totals are unavailable, not invented zero; the single-participant convention is explicit.
- Fairness reporting includes all-registered and eligible populations, signed/bonus alignment, equal-input treatment under rounding, adaptive/full-run stability and descriptive risk indicators. Constant-rank/zero-denominator cases are unavailable. Gini alone is not proof of fairness; no Jain index or invented overall score is required.
- Named tests cover exact ratios, zero budgets, no eligible participants, signed negatives, tiny positives, unknown eligibility, repeated queries, missing/held gaps, overflow, concurrency, tampering, evidence provenance and counterfactual adaptive parity. Coverage details are in the AST-only test inventory.
- Synthetic manipulation tests include identity splitting/Sybil, collusion, validation gaming and tiny-positive effects. These are research scenarios, not proof of production resistance or evidence that an agency manipulated anything.

Remaining weaknesses: basic payments to nonproductive contributors; potentially large proportional bonuses for tiny positive scores; deterministic rounding effects on ranks; identity splitting despite duplicate-ID rejection; validation reuse/overfitting; trusted-controller and privileged-administrator honesty; exponential exact coalition costs. Hashes are integrity pins, not authenticated signatures.

Coverage limitations: this audit did not measure line/branch coverage or rerun integration fixtures. No new real-seed training parity, future Windows commit reliability, or unseen algorithm/metric support is established. The original WinError 5 cause remains unknown; Python handle tracing cannot observe every native/external handle.

## 7. Execution scripts and fail-closed boundaries

`scripts.guarded_reward_capture_v3` is restricted to seed 2026 and a pinned allowlisted configuration/run identity. Its existing catalog entry has **`execution_enabled: false`**. Seed-42/123 wrappers remain separate and unchanged. The v3 configuration verifies source/environment, input/registry pins, the prospective reference, same-seed baseline, fresh output, diagnostics separation and disk floor before execution. It then checks live per-round model/prediction/metric parity and immutable evidence commits, with no automatic retry.

The seed-2026 capture file is explicitly named `guarded_seed2026_capture_v3.template.json`. Its baseline inventory reference has an all-zero placeholder and points to an absent file. It is **not an executable, verified capture configuration**. A final pinned configuration is needed after baseline verification; this placeholder must never be treated as evidence.

The seed-2026 capture-disabled baseline wrapper requires the fixed seed/run identity, source/environment/input/registry pins and a new directory. It forces `capture_evidence=False` and guards against starting the round-capture layer. Its observer saves baseline models/predictions/counters while delegating unchanged training methods. It has no reward attribution or ledger stage. Its previously prepared configuration is unchanged.

**Boundaries:** these safeguards belong to the approved wrappers, not every Python entry point or OS user. The lower-level `run_offline` API defaults `capture_evidence=True`; callers must not use it instead of the guarded baseline wrapper. An explicit execute flag is an acknowledgement, not authenticated human authorization. The legacy/live server path can have blockchain capabilities and is not an approved route. No claim is made that a privileged caller cannot bypass orchestration outside the process. Future reward analysis requires its own explicit user approval; successful capture must not automatically launch analysis.

For seeds 777/1001 no approved guarded command is available. The existing wrappers must not be repurposed by changing flags or copying a different seed's pins. They need dedicated baseline assessment, prospective authorization, unique identities/paths and explicitly pinned runner support before execution can be considered.

## 8. Safe validation commands and actual results

The selected tests were inspected first. They exercise pure Gini/rounding/policy validation and fake or invalid-input control paths. The early-stopping server test overrides fit/evaluate rounds with a fake strategy; training-invariant tests use synthetic score history, mocks, temporary metadata and invalid participant sets. They do not train a model, evaluate a coalition, calculate Shapley or create research reward results.

Executed from the project root:

```powershell
.\.venv\Scripts\python.exe -m unittest tests.test_reward_gini tests.test_reward_rounding tests.test_reward_policy tests.test_early_stop_server tests.test_v7_comparison.TrainingInvariantTests -v
```

**54 passed; 0 failures; 0 errors; 0 skips.** Exit 0. These are the only unit tests executed in this audit.

The full reward suite was deliberately **not executed**: inspected fixtures such as `test_reward_guarded_capture_v3` call `run_offline` to train tiny synthetic models, while other integration suites perform attribution and ledger creation. Such fixtures exceed this inspection-only checkpoint. The central-validation integration suite was also not selected; it enters actual model-evaluation paths. Historical full-suite results are not counted as current audit tests.

The preserved previous checkpoint records **1,491 unique passing tests** (1,480 reward + 11 V7), including all earlier 1,451 tests. Its report and logs were hash-verified, not rerun or added to the 54 count.

Executed static checks, without `--fix` or formatting mutation of existing files:

```powershell
.\.venv\Scripts\ruff.exe check src/rewards scripts/guarded_reward_capture.py scripts/guarded_reward_capture_v2.py scripts/guarded_reward_capture_v3.py scripts/seed123_baseline.py scripts/seed2026_baseline.py scripts/analyze_seed123_rewards.py
.\.venv\Scripts\ruff.exe format --check src/rewards scripts/guarded_reward_capture.py scripts/guarded_reward_capture_v2.py scripts/guarded_reward_capture_v3.py scripts/seed123_baseline.py scripts/seed2026_baseline.py scripts/analyze_seed123_rewards.py
.\.venv\Scripts\ruff.exe check src/v7_bundle.py src/v7_runtime.py src/client.py src/task.py src/multiclass_fedxgb_bagging.py
.\.venv\Scripts\ruff.exe format --check src/v7_bundle.py src/v7_runtime.py src/client.py src/task.py src/multiclass_fedxgb_bagging.py
```

**All passed, exit 0:** 46 reward/orchestration files plus five training-critical files. Only new audit helper files were formatted. The logs and exit files are in the isolated audit directory.

Executed read-only configuration inspection:

```powershell
.\.venv\Scripts\python.exe reward_validation/final_remaining_seeds_audit_20261116_01/audit.py
.\.venv\Scripts\python.exe reward_validation/final_remaining_seeds_audit_20261116_01/check_preservation.py before
.\.venv\Scripts\python.exe reward_validation/final_remaining_seeds_audit_20261116_01/check_preservation.py after
```

The inspection helper hashes only permitted files and reads approved training/validation metadata, verified preprocessing and configuration. It never calls an execution, prediction, coalition, attribution or ledger-creation API.

## 9. Preservation

Pinned seed-42/123 capture, baseline, budgets, ledgers, finalized allocations, reports and nonpayable unapproved drafts were checked by file hashes. The failed attempt's 108 preserved files and original execution log remain unchanged. The seed-2026 preparation's 42 sealed files and its source/catalog pins were also checked.

The historical project inventory remains **256,310 files**, with unchanged metadata digest `db6822c151ea8af4bde61efaf65bd9911d11905a461579e2101731b59c4dfb39`. This is a metadata inventory plus separately pinned body-hash verification, not a claim that every unpinned historical byte was hashed.

No historical SQLite file was opened through a database connection; preservation used byte hashes, avoiding WAL/SHM bookkeeping changes. No existing review, ledger, allocation, frozen configuration or source pin was modified.

## 10. Safe next step and future command

**Single recommendation:** separately approve one seed-2026 capture-disabled matched baseline. Its preparation-only technical status is **READY_WITH_CONDITIONS**: current input, source, environment and fresh-path checks pass, but the runner must repeat dynamic preflight immediately before execution. The parent directory has advisory write access and sufficient free space; this is not proof of all Windows rename/delete permissions or freedom from external locks.

The baseline's execution authorization remains **BLOCKED** in this audit. The following supported command is recorded for a future explicit approval only; **it was not executed**:

```powershell
.\.venv\Scripts\python.exe -m scripts.seed2026_baseline --config reward_validation/step18_seed2026_preflight_01/baseline_execution_v1.json --execute-approved-baseline
```

Intended baseline run: `seed2026_capture_disabled_baseline_01`. It must execute at most once under a future approval, preserve all actually executed model/prediction/counter references, and stop without retry on failure. It must not perform capture-enabled training or reward analysis.

There is **no ready seed-2026 capture command** until that baseline is independently verified and a final non-placeholder configuration is pinned. There are **no prepared approved execution commands for seeds 777 or 1001**. No command or authorization is fabricated for them.

Full guarded training, reward analysis and the remaining seed executions remain blocked pending their separate gates and approvals.
