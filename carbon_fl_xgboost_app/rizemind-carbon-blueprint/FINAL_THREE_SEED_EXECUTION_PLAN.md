# Final three-seed execution plan

Overall result: **BLOCKED**. This is a preparation-only checkpoint. No training, model prediction, coalition evaluation, Shapley attribution, reward allocation, SQLite ledger creation, settlement decision, wallet interaction or blockchain operation ran.

Seed 2026 has a verified baseline and a new final configuration that passed preflight against a proposed disabled allowlist. Seeds 777 and 1001 lack verified matched baselines and supported guarded-runner allowlisting. Their files are explicitly **held plans**, not runnable execution configurations. No missing evidence or hash has been manufactured.

## 1. Seed-specific readiness

| Seed | Preparation status | Execution authorization | Remaining gate |
|---|---|---|---|
| 2026 | READY_FOR_SEPARATE_APPROVAL for capture-only configuration | Not granted; live execution remains disabled | Explicit user capture approval and audited activation of the exact new configuration hash in the allowlist |
| 777 | BLOCKED | Not granted | Verify a same-seed baseline; prepare a supported explicitly allowlisted runner; register the new prospective requirement before reward finalization |
| 1001 | BLOCKED | Not granted | Verify a same-seed baseline; prepare a supported explicitly allowlisted runner; register the new prospective requirement before reward finalization |

**READY_FOR_SEPARATE_APPROVAL is not returned for the combined three-seed plan.** The required preparation and safety gates have not passed for all three seeds.

## 2. Exact configuration files and hashes

Paths below are relative to the project root. SHA-256 for configuration files means their saved UTF-8 file bytes, not their prospective manifest's canonical content hash.

| Seed | File | Saved-file SHA-256 | Meaning |
|---|---|---|---|
| 2026 | `reward_validation/step20_three_seed_preparation_01/guarded_seed2026_capture_v3.final.json` | `0ee5aca49d4badfbb6eb271cf78ce9cc14e20d08d89cd8da1729daf6c7c8f751` | Final capture configuration; awaits approval/allowlist activation |
| 777 | `reward_validation/step20_three_seed_preparation_01/seed777_capture_plan_v1.held.json` | `d9fcfc1453e48bee760b5e08695202e73ed1a3a578a56f7d13bc18cda070b017` | Held preparation plan; no runnable command or baseline reference |
| 1001 | `reward_validation/step20_three_seed_preparation_01/seed1001_capture_plan_v1.held.json` | `148dbb1ff2d04a6a53989627d42ebb64f99af1bdee955ecb2f0aedf0a199c24c` | Held preparation plan; no runnable command or baseline reference |

The new seed-2026 file replaces the zero-placeholder baseline reference only in a **new** configuration. Its historical template, catalog and source pins were preserved. The held seed-777/1001 plans contain `baseline_inventory_reference: null` and `command: null`; they are deliberately rejected by the current runner's strict configuration validation.

The disabled seed-2026 allowlist proposal is `reward_validation/step20_three_seed_preparation_01/guarded_capture_approval_request_v3.json`. It is a proposal, not the live allowlist. The existing catalog was not activated or modified.

## 3. Baseline and frozen input evidence

Seed-2026 baseline:

- Run `seed2026_capture_disabled_baseline_01`, output `reward_validation/step18_seed2026_baseline_attempt_01/capture_disabled/`.
- Decision `MATCHED_BASELINE_VERIFIED`; 60 executed rounds, normal maximum-round completion, best Round 60.
- Validation accuracy 0.6384615384615384; original V7 Macro-F1 0.5318552984172545.
- All 60 models and prediction arrays were independently verified in the completed baseline checkpoint. This preparation rehashed the whole sealed baseline and its native inventory, then reused the existing guarded baseline verifier. No model prediction or training was repeated here.
- Native inventory `reward_validation/step18_seed2026_baseline_attempt_01/baseline_inventory_v1.json`, saved-file SHA-256 `91ffdc2fa1d29a1375e3cc70b2b3d2f8f91efa8fee61263e2e62451860524253`.
- Whole-attempt manifest canonical hash `8181df824feae9fb03240b4cbe651801036d6ec6d0d853a57215882ea0a69645`.
- Canonical selected XGBoost model matches the observable historical reference. Raw historical saved-file bytes differ in serialization; complete historical per-round/source/dependency reproducibility remains unestablished.

Seeds 777 and 1001 have historical exports but no verified matched-baseline inventory in their intended validation output paths. A partial historical export cannot substitute for an independently comparable same-seed baseline. A focused provenance assessment must determine whether existing evidence suffices; if not, a separately approved capture-disabled baseline is required. Neither was executed here.

| Seed | Frozen input manifest SHA-256 |
|---|---|
| 2026 | `102b5ececc96588e3ae736409e67a73150ae97f7549a461077c42b0aacd7b502` |
| 777 | `5b4c44ebc80d583ffb51b5fde91b0dbc645dd468e560e274e53824a793790413` |
| 1001 | `6d08c0b64242e99bc913549ca50922b00b1a6da4702043f947fb4ca5a5ee2def` |

All 16 listed frozen input files for each seed and the manifests were verified against `artifacts/v7_inputs/input_lock.json`. Participant membership and client order remain Calyx/0, BeZero/1, Sylvera/2. Frozen feature schema, fitted preprocessing, human-labelled validation and evaluation methodology were checked through the existing input loader. No preprocessing fit or refit occurred. Seed-specific partition, fitted-preprocessor and validation-file hashes differ as expected; identical methodology does not mean identical cross-seed data bytes.

Training settings remain V7 XGBoost bagging, original model parameters, one local boosting round, maximum 60 rounds, patience 15, minimum cycles 15 and strict improvement `score > best_score + 1e-12`. Seed values propagate through frozen model and partition parameters. The original aggregation, model selection and validation definitions are unchanged.

The future seed-2026 capture is compared against its verified 60-round baseline. This is a same-seed parity expectation, **not an assumption that seeds 777/1001 or every seed execute 60 rounds**. Any mismatch must stop; no parameters or tolerances may be relaxed.

## 4. Prospective reward budget

The fixed rate is **10,000 smallest units per verified executed round**, precision **0.01** (100.00 virtual units). This is supplementary research accounting, not an original V7 training hyperparameter or real financial entitlement.

Existing seed-2026 authorization is reused unchanged. New, separate prospective authorizations for seeds 777/1001 bind their intended run identity, seed, original training configuration, reward policy, registry, frozen input/source references, rate, precision, simulation/nonpayable scope and 1-to-60 execution bounds. The upper bound comes from the actual frozen configuration.

| Seed | Authorization locator | Canonical content SHA-256 |
|---|---|---|
| 2026 | `reward_validation/step18_seed2026_preflight_01/seed2026_prospective_authorization_v1.json` | `bb8c6c499bee9c280add226fee6876eb4ec6732ff18a778e7002b927fd82246a` |
| 777 | `reward_validation/step20_three_seed_preparation_01/seed777_prospective_authorization_v1.json` | `08bf5df9804e7d2392bb27fd16298dfb917ea9dd0298b5998c8bec60aba97e0e` |
| 1001 | `reward_validation/step20_three_seed_preparation_01/seed1001_prospective_authorization_v1.json` | `f09067e6367184b48f8fa691b4104c2f2d154ce82a533fc03cdb1798a61d966c` |

Canonical hashing uses sorted compact JSON, ASCII escaping, no NaN and SHA-256 over the payload. It is not a cryptographic signature or authenticated payment authorization. Each immutable publication is validated against its expected canonical reference; configuration snapshots are separately hashed and sealed.

**No exact schedule, observed round count or final total budget was created.** A later authorized reward checkpoint must independently verify terminal/contiguous executed-round evidence and derive N ? 10,000; it must retain the earlier prospective authorization and reject any changed rate, identity, precision or bound. The selected best checkpoint and configured maximum must not determine N.

The live prospective requirement catalog was preserved. Registration requests for seeds 777/1001 are frozen in `prospective_registration_requests_v1.json`, with the current catalog hash and preserved existing rows. They are explicitly **not applied**. Consequently those manifests are frozen approvals, but operational downgrade enforcement is not yet registered for those runs. They must not create or accept reward records until registration, validated versioned bindings and supported runner gates are completed. Historical bindings must not be rewritten.

## 5. Output structure and overwrite protection

| Seed | Intended new capture output | Intended run ID |
|---|---|---|
| 2026 | `reward_validation/step18_seed2026_guarded_attempt_01/` | `seed2026_guarded_capture_attempt_01` |
| 777 | `reward_validation/step18_seed777_guarded_attempt_01/` | `seed777_guarded_capture_attempt_01` |
| 1001 | `reward_validation/step18_seed1001_guarded_attempt_01/` | `seed1001_guarded_capture_attempt_01` |

All three paths are absent, distinct and non-overlapping. They are separate from baseline, historical, seed-42 and seed-123 outputs. No capture output directory was created during preparation.

Expected capture-only structure under a future approved attempt:

```text
attempt_inputs.json
capture_enabled/
  run_manifest.json
  registry.json
  configuration.json
  input_references.json
  .staging/                 # failed/incomplete round evidence remains preserved
  rounds/round_NNNNNN/      # only verified atomic committed rounds
  history.json
  round_predictions.json
  selected_model.json
  final_model.json
  run_result.json
  terminal.json
handle_diagnostics/         # separate from canonical evidence
  events.jsonl
guard_status.json
```

Names follow the existing runner's evidence contracts; this is an expected layout, not a claim these files have been generated. The runner requires a fresh path, rejects links/protected overlaps, atomically claims the attempt, verifies canonical evidence and stops on conflict or parity/commit failure. It must never delete, merge or overwrite finalized evidence or automatically retry training/rename. Diagnostics do not alter canonical evidence.

## 6. Safety, formulas and reproducibility

- Training, participant membership, policy, Shapley, Gini, allocation, aggregation and preprocessing sources were not changed. No original source or live catalog was modified.
- Round 1 remains 100% equal basic payments among verified eligible participants, no Shapley/Gini/bonus. Round 2 onward retains exact signed Shapley and uses eligible positive payable scores, exact Contribution Gini and alpha = 0.20 + 0.20 ? normalized Contribution Gini.
- Negative/zero contributors retain eligible basic payments; no-positive fallback distributes 20% basic and retains 80%; Gini is unavailable. Missing evidence must hold, not become zero. Deterministic stable-ID largest-remainder rounding and budget conservation remain unchanged.
- Reward Gini, contribution-reward alignment, equal treatment, stability, risk indicators and four-policy comparison remain unchanged. They are not recalculated in this preparation step. Gini alone does not establish fairness.
- A future capture checkpoint must verify every executed model hash, direct prediction array, metric, accepted client order, aggregation, stopping counter, selected checkpoint, terminal record and manifest against a verified same-seed reference. Do not compare model hashes across different seeds.
- The intended offline strategy uses `dtest=None` and role-whitelisted frozen inputs that exclude locked final-test features. No locked final-test records were accessed. This is a controlled code-path guarantee, not an OS-level ACL claim.
- The guarded path cannot call the original blockchain-capable server, and no wallet or payment operation is configured. All plans and authorizations are nonpayable. Completed training may permit a consolidated **offline research draft**, but still does not authorize real payouts. A real payment facility/authority would require separate approved implementation and authorization; this step does not add it.
- Capture approval does not imply reward-attribution, ledger, settlement or review approval. Those stages require later explicit approval. No analysis stage is configured to run automatically after capture.
- Known limits remain: trusted-controller/hash authenticity, incomplete historical provenance, identity splitting, tiny-positive bonuses, basic payments to nonpositive contributors, reused validation, rounding-sensitive ranks, and the unexplained historical Windows commit failure. Python diagnostics cannot observe every external/native handle.

The source/environment snapshot remains Python 3.12.13, XGBoost 3.1.3, NumPy 2.3.3, scikit-learn 1.7.2, Flower 1.25.0, pandas 2.3.2, joblib 1.5.2 on the pinned Windows platform. Exact versions, source hashes, registries and frozen configuration snapshots are in `preparation_results.json`. Source pins from prior studies were not silently updated.

## 7. Exact commands and validation

### Seed 2026: future capture-only command, NOT EXECUTED

After separate explicit capture approval and audited activation of the new configuration hash (using the frozen disabled allowlist proposal), the supported command is:

```powershell
.\.venv\Scripts\python.exe -m scripts.guarded_reward_capture_v3 --config reward_validation/step20_three_seed_preparation_01/guarded_seed2026_capture_v3.final.json --execute-approved-capture
```

Current live execution intentionally remains closed. Non-executing CLI validation was run:

```powershell
.\.venv\Scripts\python.exe -m scripts.guarded_reward_capture_v3 --config reward_validation/step20_three_seed_preparation_01/guarded_seed2026_capture_v3.final.json
```

It returned exit 1 with `configuration/run/seed not explicitly allowlisted`, as expected. Separately, the real preflight passed against the **proposed disabled catalog** in an isolated in-process validation override. The live catalog was never replaced. This distinguishes configuration correctness from execution authorization.

### Seeds 777 and 1001: no supported capture command yet

No runnable command is provided for either seed. The current v3 wrapper accepts only explicitly allowlisted seed 2026. The held plans are not accepted as execution configurations; their rejection was tested without execution. Inventing a different seed flag, a new module name or a baseline hash would bypass the required gates.

Before commands can be finalized: verify each same-seed baseline; introduce narrowly versioned runner support/allowlisting without altering the training algorithm or old pins; complete budget requirement registration; then produce final immutable configurations and obtain separate execution approval. No baseline or runner extension was silently executed/implemented here.

## 8. Tests and static checks

Executed no-training preparation tests:

```powershell
.\.venv\Scripts\python.exe -m unittest discover -s reward_validation/step20_three_seed_preparation_01 -p "test_preparation_checks.py" -v
```

Executed safe regression selection:

```powershell
.\.venv\Scripts\python.exe -m unittest tests.test_reward_gini tests.test_reward_rounding tests.test_reward_policy tests.test_early_stop_server tests.test_v7_comparison.TrainingInvariantTests -v
```

**12 preparation checks + 54 safe regressions = 66 unique tests passed, 0 failures, 0 errors, 0 skips.** Repeated executions of the preparation checks are counted once. Tests cover the real baseline pin, preflight without training, closed live gate, disabled proposal, held-seed rejection, run-bound authorization, tampered rate, wrong-run reuse, unresolved budgets, isolation, absence of ledgers and preservation of source/catalog pins. Tampering tests use temporary copies only.

The full reward suite was not rerun because it contains synthetic training/attribution and ledger integration fixtures that exceed this checkpoint's no-training/no-attribution restriction. Earlier full-suite counts are not added to the current 66 tests.

Ruff lint and formatting checks passed for **54 files**: the 51 unchanged reward/orchestration/training files from the audit plus the three new preparation/test/preservation helpers. No original file was reformatted. Exact scope/commands and results are recorded in `ruff_lint.log`, `ruff_format.log` and `ruff_results.json`.

## 9. Preservation and remaining blockers

Before/after verification passed for seed-42/123 evidence, budgets, ledgers, reports and nonpayable drafts; failed-attempt evidence and original log; seed-2026 baseline, its verification checkpoint and previous preparation/audit artifacts. The new baseline's 141 sealed body files remain unchanged. Historical project inventory remains 256,310 files with unchanged metadata digest; pinned evidence bodies were separately rehashed. No historical SQLite connection or record rewrite was needed.

Remaining blockers are explicit:

1. Seed 2026: capture execution approval and activation of the exact new disabled allowlist proposal are still pending. Its configuration is prepared, but no command was authorized or executed here.
2. Seed 777: verified baseline, supported runner, final execution configuration and operational prospective budget registration are missing.
3. Seed 1001: the same prerequisites remain missing.
4. No remaining seed has authority for reward attribution, ledger creation, settlement acceptance or real payment from this step.

## 10. Recommended order

1. Separately approve and activate **one seed-2026 capture-only run**, using the verified baseline and exact final configuration above. Stop for evidence/parity review before any reward analysis.
2. Assess/establish seed-777 same-seed baseline provenance under a separate checkpoint. If needed, obtain approval for one matched capture-disabled baseline; only afterward finalize and separately approve capture.
3. Follow the same gated sequence for seed 1001.

This order is a recommendation, not execution authority. Combined status remains **BLOCKED**. No seed ran during Step 20.
