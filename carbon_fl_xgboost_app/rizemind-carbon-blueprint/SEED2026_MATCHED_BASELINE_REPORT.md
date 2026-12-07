# Seed-2026 matched baseline report

Decision: **MATCHED_BASELINE_VERIFIED**.

This records the single explicitly approved capture-disabled seed-2026 execution. It establishes a newly pinned, independently verified baseline for a future same-seed comparison. It does **not** establish complete historical reproducibility or authorize another training/reward run.

## Execution

```powershell
.\.venv\Scripts\python.exe -m scripts.seed2026_baseline --config reward_validation/step18_seed2026_preflight_01/baseline_execution_v1.json --execute-approved-baseline
```

- Process exit code: **0**.
- Run: `seed2026_capture_disabled_baseline_01`.
- Experiment: `reward_validation_step18_baseline`.
- Attempt output: `reward_validation/step18_seed2026_baseline_attempt_01/`.
- Baseline files: `capture_disabled/` beneath that attempt.
- Started: `2026-11-16T12:21:29.9044806-05:00`. Finished: `2026-11-16T12:21:56.5346708-05:00`.
- Exactly one real-data training invocation; no automatic retry or replacement attempt.

The prepared configuration was used unchanged. Its historical preparation-only approval note was preserved; the new user approval is recorded separately in this checkpoint's `preflight.json`. No old policy, approval or training evidence was rewritten.

## Preflight

Before training, the native baseline preflight passed and independent checks verified:

- Exact approved seed, run identity, wrapper hash, full training-source map, input-manifest pin and dependency/environment pins.
- All 16 frozen input files; approved agency registry and order; fitted preprocessing and human-validation references.
- Maximum 60 rounds, patience 15, minimum cycles 15 and strict `score > best_score + 1e-12` improvement. No training, aggregation, model-selection or validation behavior changed.
- Output did not exist, was isolated outside historical inputs and previous studies, and passed the runner's free-space/permission and closed-file rename preflight.
- Reward capture explicitly false, with `EvidenceStore.begin_round` trapped to fail if invoked. The baseline path has no coalition, Shapley, reward-allocation, ledger or payment stage.
- The intended path uses verified offline bundle roles, human-labelled validation and `dtest=None`; final-test features are excluded. This is not an OS-level claim that a privileged process cannot access other files.
- Seed-42, seed-123, failed-attempt and historical preservation checks passed before execution.

## Actual training outcome

| Item | Verified result |
|---|---|
| Executed rounds | 60 |
| Termination | Normal maximum-round completion (`success_full`) |
| Early stopping triggered | No |
| Selected best round | 60 |
| Selected validation accuracy | 0.6384615384615384 |
| Selected validation Macro-F1 | 0.5318552984172545 |
| Global models reopened and verified | 60 |
| Prediction arrays directly recomputed and verified | 60 |
| Terminal evidence | Verified |

These are original V7 training validation metrics (`val_accuracy`, `val_f1_macro`), not coalition/reward utility measurements. No reward evaluator was executed.

The existing verifier was invoked again after process exit through `scripts.seed2026_baseline.verify`, reopening the saved files. Every round's saved model hash, exact saved prediction array, original validation metrics, starting-model reference, client order, best-score state, non-improvement counter and stopping flag was checked. The history contains all executed rounds contiguously; no patience trigger was skipped. Selected/final model references and terminal identity/status/result hashes validate. Initial state was `no_trained_model`, not a fabricated initial booster.

## Historical comparison: three separate claims

| Claim | Finding |
|---|---|
| Configuration matching | Passed against the pinned current frozen configuration and software/source snapshot |
| Historical metric matching | All 60 round-level accuracy and Macro-F1 values match exactly |
| Selected-model structure | Matches |
| Selected-model canonical XGBoost JSON bytes | Exact match after loading both saved models and using the same `save_raw(raw_format="json")` convention |
| Original saved-file byte identity | **Different**: new aggregated JSON serialization differs from the historical saved serialization |
| Complete historical reproducibility | **Not established**: historical source/dependency provenance and complete per-round model/prediction pins remain incomplete |

The new baseline reproduces the observable historical metrics and canonical selected model. It does not retroactively authenticate the historical experiment. Future capture parity must use this newly frozen baseline's per-round files/predictions and exact declared hashing convention, not metrics alone or another seed's models.

## Hashes and provenance

| Reference | SHA-256 |
|---|---|
| Exact approved baseline configuration | `64c55328aac820d46fb0a39e4b2fb36ab52676251b5c281d4dfb3be4d135b6b2` |
| Frozen seed-2026 input manifest | `102b5ececc96588e3ae736409e67a73150ae97f7549a461077c42b0aacd7b502` |
| Preserved source-pinning snapshot canonical hash | `7760c88cdaf29a075b7768b2fb2181a1e946588e5ffd9d0d64bac7c0838ae1a8` |
| New selected raw model | `247793182d1b7e3c06634c4c74aa71d0a11ca9d6f1c93e35a042018852ac92e1` |
| New final raw model | `247793182d1b7e3c06634c4c74aa71d0a11ca9d6f1c93e35a042018852ac92e1` |
| Historical selected raw model | `742d58dd5dab66442be822b407c54828168fe9179ce30e7d6c240a565a6dc40f` |
| Common canonical selected-model JSON | `742d58dd5dab66442be822b407c54828168fe9179ce30e7d6c240a565a6dc40f` |
| Native baseline inventory | `91ffdc2fa1d29a1375e3cc70b2b3d2f8f91efa8fee61263e2e62451860524253` |
| Whole-attempt output manifest canonical hash | `8181df824feae9fb03240b4cbe651801036d6ec6d0d853a57215882ea0a69645` |

The native baseline inventory verifies 138 files inside `capture_disabled/`. The whole-attempt manifest seals 141 files, including attempt metadata and native verification, before counting the manifest itself. Complete model hashes and prediction-array canonical hashes are exported in `per_round_verification.json`; all input hashes and source/environment pins are in `preflight.json`. Monetary budget authorization is unchanged; no resolved reward schedule or total budget was created.

Environment: Python 3.12.13; Windows-11-10.0.26300-SP0; XGBoost 3.1.3; NumPy 2.3.3; scikit-learn 1.7.2; Flower 1.25.0; pandas 2.3.2; joblib 1.5.2.

Hashes provide content integrity against pinned references, not authenticated identity or proof of privileged-controller honesty.

## Capture-disabled and offline safety evidence

- `run_result.json`: `capture_evidence=false`, `round_manifests=[]`, `blockchain_execution=false`, `final_test_accessed=false`.
- Terminal evidence reports successful offline training, not blockchain round closure or settlement approval.
- No finalized reward `rounds/` directory and no staged captured-round files.
- No SQLite/reward ledger file anywhere under the attempt; no contribution/coalition calculations or reward allocations were invoked.
- No wallet mapping, payment instruction, settlement/review decision or token transfer was created.
- No seeds 777/1001, capture-enabled seed-2026 training, or seed-2026 reward attribution executed.
- Source/environment and frozen input files were reverified after training. Native and independent verification both passed.
- Seed-42/123 outputs, failed-attempt files and original log remain hash-identical. Historical inventory remains 256,310 files with metadata digest `db6822c151ea8af4bde61efaf65bd9911d11905a461579e2101731b59c4dfb39`. Pinned evidence bodies were separately rehashed; this is not a claim that all unpinned historical bytes were checked.
- The preceding readiness-audit report and all its sealed files remain unchanged; this new result supersedes only its pending-baseline observation.

No production implementation file was modified. Ruff lint and formatting passed for the two new verification/preservation helpers. No additional unit-test pass count is claimed: this checkpoint executed one approved real baseline plus read-only verification, not the full synthetic/reward suite.

## Per-round training metrics and stopping state

Full historical comparisons are in `reward_validation/step19_seed2026_baseline_verification_01/per_round_metrics.csv`. Every listed round's accuracy and Macro-F1 matched its historical record exactly.

| Round | Accuracy | Macro-F1 | Best round so far | Non-improvement counter |
|---:|---:|---:|---:|---:|
| 1 | 0.541025641025641 | 0.44340983125967287 | 1 | 0 |
| 2 | 0.5641025641025641 | 0.465894690241713 | 2 | 0 |
| 3 | 0.5666666666666667 | 0.46832044547248824 | 3 | 0 |
| 4 | 0.5666666666666667 | 0.46713936073361245 | 3 | 1 |
| 5 | 0.5641025641025641 | 0.46475871483329717 | 3 | 2 |
| 6 | 0.5564102564102564 | 0.4610956534462332 | 3 | 3 |
| 7 | 0.5666666666666667 | 0.47027360046386013 | 7 | 0 |
| 8 | 0.5615384615384615 | 0.46560023332639466 | 7 | 1 |
| 9 | 0.5564102564102564 | 0.46146017206558215 | 7 | 2 |
| 10 | 0.558974358974359 | 0.4632886359023736 | 7 | 3 |
| 11 | 0.5538461538461539 | 0.4501300059905342 | 7 | 4 |
| 12 | 0.5615384615384615 | 0.46106644583373974 | 7 | 5 |
| 13 | 0.5666666666666667 | 0.46601292570740777 | 7 | 6 |
| 14 | 0.5692307692307692 | 0.46759270453837143 | 7 | 7 |
| 15 | 0.5615384615384615 | 0.45332868534459597 | 7 | 8 |
| 16 | 0.5641025641025641 | 0.4556220661780694 | 7 | 9 |
| 17 | 0.5615384615384615 | 0.4539336029773276 | 7 | 10 |
| 18 | 0.5820512820512821 | 0.475439789848678 | 18 | 0 |
| 19 | 0.5871794871794872 | 0.4865128747710756 | 19 | 0 |
| 20 | 0.5923076923076923 | 0.5047516337702405 | 20 | 0 |
| 21 | 0.5923076923076923 | 0.5042130400890579 | 20 | 1 |
| 22 | 0.5948717948717949 | 0.5064545026276414 | 22 | 0 |
| 23 | 0.6 | 0.5114664726722654 | 23 | 0 |
| 24 | 0.6025641025641025 | 0.5107997179478339 | 23 | 1 |
| 25 | 0.6025641025641025 | 0.5106226206765031 | 23 | 2 |
| 26 | 0.6025641025641025 | 0.5106226206765031 | 23 | 3 |
| 27 | 0.6025641025641025 | 0.5107997179478339 | 23 | 4 |
| 28 | 0.6102564102564103 | 0.5196188835894718 | 28 | 0 |
| 29 | 0.6076923076923076 | 0.5178841879585374 | 28 | 1 |
| 30 | 0.6128205128205129 | 0.516593386423842 | 28 | 2 |
| 31 | 0.6102564102564103 | 0.514320987654321 | 28 | 3 |
| 32 | 0.6153846153846154 | 0.5188550420168067 | 28 | 4 |
| 33 | 0.6128205128205129 | 0.5085502421307506 | 28 | 5 |
| 34 | 0.6128205128205129 | 0.5085502421307506 | 28 | 6 |
| 35 | 0.6128205128205129 | 0.5077772436217701 | 28 | 7 |
| 36 | 0.6153846153846154 | 0.5106176166559057 | 28 | 8 |
| 37 | 0.6205128205128205 | 0.5159433140186428 | 28 | 9 |
| 38 | 0.6205128205128205 | 0.5129210336213975 | 28 | 10 |
| 39 | 0.6256410256410256 | 0.5209710985062976 | 39 | 0 |
| 40 | 0.6230769230769231 | 0.5174117427998469 | 39 | 1 |
| 41 | 0.6230769230769231 | 0.5174117427998469 | 39 | 2 |
| 42 | 0.6230769230769231 | 0.5174117427998469 | 39 | 3 |
| 43 | 0.6230769230769231 | 0.515543935618285 | 39 | 4 |
| 44 | 0.6230769230769231 | 0.515543935618285 | 39 | 5 |
| 45 | 0.6230769230769231 | 0.515543935618285 | 39 | 6 |
| 46 | 0.6205128205128205 | 0.5139034566347341 | 39 | 7 |
| 47 | 0.6230769230769231 | 0.5165871165871166 | 39 | 8 |
| 48 | 0.6256410256410256 | 0.5182234198767167 | 39 | 9 |
| 49 | 0.6256410256410256 | 0.5182234198767167 | 39 | 10 |
| 50 | 0.6282051282051282 | 0.5203486003622552 | 39 | 11 |
| 51 | 0.6307692307692307 | 0.5226341128464229 | 51 | 0 |
| 52 | 0.6358974358974359 | 0.5270151651455465 | 52 | 0 |
| 53 | 0.6358974358974359 | 0.5270151651455465 | 52 | 1 |
| 54 | 0.6358974358974359 | 0.5263587824061144 | 52 | 2 |
| 55 | 0.6384615384615384 | 0.5292957940232709 | 55 | 0 |
| 56 | 0.6358974358974359 | 0.5288205487419103 | 55 | 1 |
| 57 | 0.6358974358974359 | 0.528270236237716 | 55 | 2 |
| 58 | 0.6410256410256411 | 0.531565891389291 | 58 | 0 |
| 59 | 0.6358974358974359 | 0.528270236237716 | 58 | 1 |
| 60 | 0.6384615384615384 | 0.5318552984172545 | 60 | 0 |

## Final decision and remaining gate

**MATCHED_BASELINE_VERIFIED** is supported by successful exact-configuration preflight, one successful execution, complete model/prediction/continuity/stopping/terminal verification, exact historical metric matching and canonical selected-model parity.

The new baseline is classified `verified_exact_comparable` for a future independently executed capture-enabled seed-2026 run. This classification concerns the newly recorded reference, not complete historical provenance.

The existing capture catalog remains disabled and its prepared template has not been updated or executed. A future capture checkpoint needs a final configuration pinned to this verified baseline and separate explicit user approval. No reward experiment, seed 777 or seed 1001 is authorized by this result. Stop here.
