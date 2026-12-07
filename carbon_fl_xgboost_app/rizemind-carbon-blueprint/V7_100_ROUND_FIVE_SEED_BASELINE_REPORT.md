# V7 100-round five-seed matched baseline report

Status: **VERIFIED_FIVE_SEED_100_ROUND_MATCHED_BASELINES**. Five capture-disabled baselines independently classify as verified_exact_comparable. This is training-baseline verification, not completed reward research.

## Execution and scientific protocol

Exactly one real-data baseline attempt per seed, sequentially 123, 2026, 42, 777, 1001. Each process exited 0 and was independently verified before proceeding. The original V7 training source, XGBoost settings, agency partitions/order, fitted preprocessing and human-validation data are unchanged. Maximum 100 replaces 60; patience 15/minimum 15/min_delta 1e-12 and strict improvement/checkpoint selection remain unchanged. 100 is a ceiling. Initial state is no trained model.

| Seed | Max | Actual rounds | Best round | Accuracy | Training Macro-F1 | Termination | Status |
|---|---:|---:|---:|---:|---:|---|---|
| 123 | 100 | 85 | 70 | 0.676923076923077 | 0.5939696818257537 | success_early_stop | verified_exact_comparable |
| 2026 | 100 | 77 | 62 | 0.6435897435897436 | 0.5369778001635006 | success_early_stop | verified_exact_comparable |
| 42 | 100 | 19 | 4 | 0.6307692307692307 | 0.5921591804570528 | success_early_stop | verified_exact_comparable |
| 777 | 100 | 38 | 23 | 0.7051282051282052 | 0.6367155934767156 | success_early_stop | verified_exact_comparable |
| 1001 | 100 | 49 | 34 | 0.7205128205128205 | 0.6109308946837552 | success_early_stop | verified_exact_comparable |

## Matched-seed comparison with the original 60-round study

| Seed | Previous rounds/best | New rounds/best | Additional rounds | Accuracy change | Macro-F1 change | Shared exact rounds |
|---|---|---|---:|---:|---:|---:|
| 123 | 60/60 | 85/70 | 25 | 0.017948717948718 | 0.0132278583285857 | 60 |
| 2026 | 60/60 | 77/62 | 17 | 0.0051282051282052 | 0.0051225017462461 | 60 |
| 42 | 19/4 | 19/4 | 0 | 0E-16 | 0E-16 | 19 |
| 777 | 38/23 | 38/23 | 0 | 0E-16 | 0E-16 | 38 |
| 1001 | 49/34 | 49/34 | 0 | 0E-16 | 0E-16 | 49 |

All overlapping canonical model hashes, saved prediction arrays and training metric histories match. Raw-byte and structural checks are separately exported in seed*_overlap_parity.csv. Original baseline stopping-counter observations are compared where available; absence is explicitly recorded. The comparison uses verified original captures to obtain complete old predictions/models, without inventing missing historical evidence.

Selected-model metrics retain the original training evaluator; no reward-framework fixed-label coalition metric is substituted. Metric differences below are descriptive validation measurements, not locked-test generalization or statistical-significance claims.

Seed 123: 25 additional rounds; selected checkpoint 60 to 70; validation accuracy 0.658974358974359 to 0.676923076923077 (delta 0.017948717948718); Macro-F1 0.580741823497168 to 0.5939696818257537 (delta 0.0132278583285857). These measured values determine whether additional training improved each metric; no universal improvement is assumed.
Seed 2026: 17 additional rounds; selected checkpoint 60 to 62; validation accuracy 0.6384615384615384 to 0.6435897435897436 (delta 0.0051282051282052); Macro-F1 0.5318552984172545 to 0.5369778001635006 (delta 0.0051225017462461). These measured values determine whether additional training improved each metric; no universal improvement is assumed.

## Per-seed provenance and commands

### Seed 123

Run ID: `v7_100_seed123_baseline_attempt_01`. Output: `C:\Users\AV11150\Desktop\RESEARCH\DATA\carbon_fl_xgboost_app\rizemind-carbon-blueprint\reward_validation\v7_100_round_upgrade_20261117_01\plans_v2\seed_123\future_runs\baseline`. One attempt, exit 0. Configuration SHA-256: `c1fdfe3bb915987aaafd5445395cac163197d6a81545894e6474bda52658a085`. Input manifest SHA-256: `719f7043b231bf18178c63c1b07ac2b56d877d1a957dfd27c01fac885abf2783`. Baseline inventory SHA-256: `7e5de7a843b3a431be1709f18e373daed02f4a5e0c58fe63a1863f91e6720761`.

```powershell
.\.venv\Scripts\python.exe -m scripts.matched_baseline_v1 --config C:\Users\AV11150\Desktop\RESEARCH\DATA\carbon_fl_xgboost_app\rizemind-carbon-blueprint\reward_validation\v7_100_round_upgrade_20261117_01\plans_v2\seed_123\baseline.disabled.json --config-sha256 c1fdfe3bb915987aaafd5445395cac163197d6a81545894e6474bda52658a085 --execute-approved-baseline
```

Independent verifier: `C:\Users\AV11150\Desktop\RESEARCH\DATA\carbon_fl_xgboost_app\rizemind-carbon-blueprint\reward_validation\v7_100_five_seed_baselines_20261117_01\seed123_independent_verification.json`. All executed models/predictions, continuity, accepted order, metrics, counters, selected/final models, input/source provenance and terminal records verified. Complete hashes are in the JSON/CSV exports.

Disabled future capture intent: `C:\Users\AV11150\Desktop\RESEARCH\DATA\carbon_fl_xgboost_app\rizemind-carbon-blueprint\reward_validation\v7_100_five_seed_baselines_20261117_01\seed123_capture_preparation.disabled.json` (SHA-256 `2c34f72c75a99a2f3560204e731571630a5f41b2ac2d8b6c3aa1838d28d716ec`).

### Seed 2026

Run ID: `v7_100_seed2026_baseline_attempt_01`. Output: `C:\Users\AV11150\Desktop\RESEARCH\DATA\carbon_fl_xgboost_app\rizemind-carbon-blueprint\reward_validation\v7_100_round_upgrade_20261117_01\plans_v2\seed_2026\future_runs\baseline`. One attempt, exit 0. Configuration SHA-256: `084a5afdef2b1f27c77950bc3cc6413f8e66ae5e6a2cb6d4a2241b4cc69dae48`. Input manifest SHA-256: `7bc51cf6194836db3e2e507224b57c5521043de5bf8d7a3182ffec43b558624a`. Baseline inventory SHA-256: `66af23e2c0d8ad1729843137ed6307133736f8f1bfda30c1dd929aad90885acd`.

```powershell
.\.venv\Scripts\python.exe -m scripts.matched_baseline_v1 --config C:\Users\AV11150\Desktop\RESEARCH\DATA\carbon_fl_xgboost_app\rizemind-carbon-blueprint\reward_validation\v7_100_round_upgrade_20261117_01\plans_v2\seed_2026\baseline.disabled.json --config-sha256 084a5afdef2b1f27c77950bc3cc6413f8e66ae5e6a2cb6d4a2241b4cc69dae48 --execute-approved-baseline
```

Independent verifier: `C:\Users\AV11150\Desktop\RESEARCH\DATA\carbon_fl_xgboost_app\rizemind-carbon-blueprint\reward_validation\v7_100_five_seed_baselines_20261117_01\seed2026_independent_verification.json`. All executed models/predictions, continuity, accepted order, metrics, counters, selected/final models, input/source provenance and terminal records verified. Complete hashes are in the JSON/CSV exports.

Disabled future capture intent: `C:\Users\AV11150\Desktop\RESEARCH\DATA\carbon_fl_xgboost_app\rizemind-carbon-blueprint\reward_validation\v7_100_five_seed_baselines_20261117_01\seed2026_capture_preparation.disabled.json` (SHA-256 `56ce125e5377a9913b33040963d6543dacb972ad817a4c3609fa0041c94f924f`).

### Seed 42

Run ID: `v7_100_seed42_baseline_attempt_01`. Output: `C:\Users\AV11150\Desktop\RESEARCH\DATA\carbon_fl_xgboost_app\rizemind-carbon-blueprint\reward_validation\v7_100_round_upgrade_20261117_01\plans_v2\seed_42\future_runs\baseline`. One attempt, exit 0. Configuration SHA-256: `fad01416e9cee6554dd88d9bc5e759cfe33be055209746305c4ee27af291a4c3`. Input manifest SHA-256: `16ca142b2bdfafe0efd0ad93b332ee26520c2f22a9a8a7a3163c41804d1dd352`. Baseline inventory SHA-256: `6f3ef607b8c770f5d3a4ff66cb03bbb055ef18c3ec4a28a56a9391b320776a4e`.

```powershell
.\.venv\Scripts\python.exe -m scripts.matched_baseline_v1 --config C:\Users\AV11150\Desktop\RESEARCH\DATA\carbon_fl_xgboost_app\rizemind-carbon-blueprint\reward_validation\v7_100_round_upgrade_20261117_01\plans_v2\seed_42\baseline.disabled.json --config-sha256 fad01416e9cee6554dd88d9bc5e759cfe33be055209746305c4ee27af291a4c3 --execute-approved-baseline
```

Independent verifier: `C:\Users\AV11150\Desktop\RESEARCH\DATA\carbon_fl_xgboost_app\rizemind-carbon-blueprint\reward_validation\v7_100_five_seed_baselines_20261117_01\seed42_independent_verification.json`. All executed models/predictions, continuity, accepted order, metrics, counters, selected/final models, input/source provenance and terminal records verified. Complete hashes are in the JSON/CSV exports.

Disabled future capture intent: `C:\Users\AV11150\Desktop\RESEARCH\DATA\carbon_fl_xgboost_app\rizemind-carbon-blueprint\reward_validation\v7_100_five_seed_baselines_20261117_01\seed42_capture_preparation.disabled.json` (SHA-256 `ae49fd0f8dd862f9efd391094731be318ebb56fef501d71d24d19fb5bb410d33`).

### Seed 777

Run ID: `v7_100_seed777_baseline_attempt_01`. Output: `C:\Users\AV11150\Desktop\RESEARCH\DATA\carbon_fl_xgboost_app\rizemind-carbon-blueprint\reward_validation\v7_100_round_upgrade_20261117_01\plans_v2\seed_777\future_runs\baseline`. One attempt, exit 0. Configuration SHA-256: `01fb26454aae84686e0501179f259adc9971a24dd8a7653ebf6c26a958ce1a1e`. Input manifest SHA-256: `2a296faa7dc0cfa4646b6732ed35fef621e787afea0c3b11cdd93428929350e1`. Baseline inventory SHA-256: `76d507572dedeca1fc800cf97aae1564c37f6cb8ea4761196390ee76f5f99d9a`.

```powershell
.\.venv\Scripts\python.exe -m scripts.matched_baseline_v1 --config C:\Users\AV11150\Desktop\RESEARCH\DATA\carbon_fl_xgboost_app\rizemind-carbon-blueprint\reward_validation\v7_100_round_upgrade_20261117_01\plans_v2\seed_777\baseline.disabled.json --config-sha256 01fb26454aae84686e0501179f259adc9971a24dd8a7653ebf6c26a958ce1a1e --execute-approved-baseline
```

Independent verifier: `C:\Users\AV11150\Desktop\RESEARCH\DATA\carbon_fl_xgboost_app\rizemind-carbon-blueprint\reward_validation\v7_100_five_seed_baselines_20261117_01\seed777_independent_verification.json`. All executed models/predictions, continuity, accepted order, metrics, counters, selected/final models, input/source provenance and terminal records verified. Complete hashes are in the JSON/CSV exports.

Disabled future capture intent: `C:\Users\AV11150\Desktop\RESEARCH\DATA\carbon_fl_xgboost_app\rizemind-carbon-blueprint\reward_validation\v7_100_five_seed_baselines_20261117_01\seed777_capture_preparation.disabled.json` (SHA-256 `5ef141c20c3d0f0a611c110323a0ff6d4830880ce348f6269559b6fd05b20367`).

### Seed 1001

Run ID: `v7_100_seed1001_baseline_attempt_01`. Output: `C:\Users\AV11150\Desktop\RESEARCH\DATA\carbon_fl_xgboost_app\rizemind-carbon-blueprint\reward_validation\v7_100_round_upgrade_20261117_01\plans_v2\seed_1001\future_runs\baseline`. One attempt, exit 0. Configuration SHA-256: `9a0134d976a305975cea811212fe5713a54a0af1fc59ee4932a00812516b1416`. Input manifest SHA-256: `63eed1c57bb20ef1599faee248105caf6865da52e1930f0ea079c01383744282`. Baseline inventory SHA-256: `75516e050a9ca86478fb4096bacf4e6ddc682fc48f91869937af3cb2cc4a7946`.

```powershell
.\.venv\Scripts\python.exe -m scripts.matched_baseline_v1 --config C:\Users\AV11150\Desktop\RESEARCH\DATA\carbon_fl_xgboost_app\rizemind-carbon-blueprint\reward_validation\v7_100_round_upgrade_20261117_01\plans_v2\seed_1001\baseline.disabled.json --config-sha256 9a0134d976a305975cea811212fe5713a54a0af1fc59ee4932a00812516b1416 --execute-approved-baseline
```

Independent verifier: `C:\Users\AV11150\Desktop\RESEARCH\DATA\carbon_fl_xgboost_app\rizemind-carbon-blueprint\reward_validation\v7_100_five_seed_baselines_20261117_01\seed1001_independent_verification.json`. All executed models/predictions, continuity, accepted order, metrics, counters, selected/final models, input/source provenance and terminal records verified. Complete hashes are in the JSON/CSV exports.

Disabled future capture intent: `C:\Users\AV11150\Desktop\RESEARCH\DATA\carbon_fl_xgboost_app\rizemind-carbon-blueprint\reward_validation\v7_100_five_seed_baselines_20261117_01\seed1001_capture_preparation.disabled.json` (SHA-256 `cb789cbc67c36c8e8583f10b513c9505045f971ffaeb685997792ece87b2cb0d`).

## Future capture and authorization gates

All five new baselines are ready to support a separate guarded-capture approval request. Capture intents bind the new baseline/config/inventory, source, registry, maximum 100 and separate future output/diagnostics. They are not runnable guarded_v5 configs until NEW prospective authorization and registry-proof hashes exist. No old 60-round authorization is reused. The intended future rate remains 10,000 smallest units per verified CAPTURE executed round, precision 0.01; no resolved schedule or approved budget is derived from these baselines.

After separate approval, use the existing research_tools_v1 prepare-capture / matched_baseline_v1.bind_capture workflow with actual new approval/proof references, then exact one-attempt guarded_v5 permission. No executable capture command is fabricated while those required future hashes are missing. All live baseline permissions were closed and original empty catalog bytes restored; capture permissions remain empty.

## Verification, tests and preservation

Full pre- and post-execution regressions each passed 1,803 reward tests plus 11 V7 tests: 1,814 unique IDs, zero failures/errors/skips. Phases/focused checks are not double-counted. Source/test/catalog pins remained unchanged during each suite. Ruff lint and formatting passed for 116 relevant Python files. No production/scientific code changed in this checkpoint; isolated helpers only.

Original 60-round baselines/captures/ledgers/budgets/fairness/policies/drafts/reports and failed-attempt evidence remain unchanged. New results retain distinct experiment/run identities. Hashes provide source consistency, not privileged-controller authentication or retroactive proof of incomplete historical source provenance. Validation reuse, limited five-seed sample and agency heterogeneity constrain interpretation.

No capture-enabled real-data training, Shapley/coalition/reward calculation, real reward-ledger creation, live budget registration, settlement, final-test access, blockchain or payment operation occurred. Automated tests use generated temporary synthetic fixtures only. Stop here; guarded captures and reward analysis require separate approvals.
