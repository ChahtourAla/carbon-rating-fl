# Run the five-seed research workflow

Run from the repository root. Every real baseline, capture or analysis requires a separate explicit approval plus its exact pinned permission. A CLI flag alone is not approval. Never edit a completed configuration to bypass a hash check; publish a new version and verify its source references. Existing historical runner identities remain pinned. Use only `plans_v3` profiles from this checkpoint.

## Commands safe now

```powershell
$Python = (Resolve-Path ".venv\Scripts\python.exe").Path
& $Python -m scripts.research_tools_v1 environment
uv --no-cache pip check --python .venv/Scripts/python.exe
& $Python -m unittest discover -s tests -p "test_reward*.py" -v
& $Python -m unittest tests.test_early_stop_server tests.test_central_validation_selection tests.test_v7_comparison.TrainingInvariantTests -v
```

Generated synthetic demonstration (requires research checkout and its test fixtures; choose an absent output directory; never substitute real input paths):

```powershell
& $Python -m scripts.research_tools_v1 demo --output reward_validation/synthetic_demo_next --seeds 42,123,2026,777,1001
```

Baseline readiness, no training:

```powershell
& $Python -m scripts.matched_baseline_v1 --config "reward_validation/working_version_20261116_01/plans_v3/seed777_baseline.disabled.json" --config-sha256 cd359efadcbc7f2c1107126a08eeca6248ff78338fe2ae2e84c77ec5ed809364
& $Python -m scripts.matched_baseline_v1 --config "reward_validation/working_version_20261116_01/plans_v3/seed1001_baseline.disabled.json" --config-sha256 d879bb0b6f3eaea011dd71bf224b13ed6e01611fcce67aa94d69cf6b5e853dad
```

Prepare a guarded capture configuration using the verified generated baseline example; this writes only a disabled configuration, not a run or permission. The output must be absent:

```powershell
& $Python -m scripts.research_tools_v1 prepare-capture --config "reward_validation/working_version_20261116_01/plans_v3/synthetic_capture_preparation_spec.json" --config-sha256 3977b8f129f154d52594e8bb934d11963ba68305aefa423b305e161e5235f48a --output reward_validation/synthetic_capture_prepared_next.disabled.json
```

This example is synthetic. For seeds 777 and 1001, first execute a separately approved matched baseline, verify its full inventory, freeze the intended prospective authorization/required representation proof and prepare a new real specification with the same schema. No executable real capture command is supplied before those references exist.

Independently verify existing 2026 capture, no reward calculation:

```powershell
& $Python -m scripts.research_tools_v1 verify-capture --config "reward_validation/working_version_20261116_01/plans_v3/seed2026_analysis.disabled.json" --config-sha256 56b441c3a223271e3b04827d7d8b734844b5e0cb1fc19615548e136fdee50594
```

Read-only existing ledger verification (source bytes pinned, original ledger not modified):

```powershell
& $Python -m scripts.research_tools_v1 verify-ledger --config "reward_validation/working_version_20261116_01/plans_v3/seed123_read_only_analysis_config.json" --config-sha256 a8dfdff54a67a6f01a8a25b0593f738ac4524127d78b9d19fd00cf4dac0653a1 --ledger-reference reward_validation/working_version_20261116_01/plans_v3/seed123_ledger_reference.json
```

Source-bound completed42/123 aggregation, no retraining or Shapley recalculation; output must be absent:

```powershell
& $Python -m scripts.aggregate_rewards_v1 --sources reward_validation/working_version_20261116_01/plans_v3/completed_seed_sources.json --sources-sha256 4462b11022f0f0d52dcffe7385ba5d629e223ff8b6e56304cd8d19774d885d29 --output reward_validation/two_seed_aggregate_next
```

The report shows sample size2, missing seeds and normalized shares/retention/averages. Add only verified completed-result descriptors, never placeholders or guessed amounts.

## Commands requiring separate future approval â€” NOT EXECUTED

Existing2026 capture is independently revalidated. Its analysis configuration references that capture and the original prospective authorization. Review its pin and register only its exact `reward_analysis` permission under the established permission contract after separate approval. The catalog is currently empty; this command fails closed until the permission exists. Its designated analysis directory must remain absent:

```powershell
& $Python -m scripts.reward_analysis_v1 --config "reward_validation/working_version_20261116_01/plans_v3/seed2026_analysis.disabled.json" --config-sha256 56b441c3a223271e3b04827d7d8b734844b5e0cb1fc19615548e136fdee50594 --execute-approved-analysis
```

Do not use this as permission to execute it now. It would resolve the approved schedule from verified terminal evidence, then run existing allocation/accounting/fairness/comparison/reporting modules. Do not reuse the consumed capture identity or overwrite previous results.

For each of seeds 777 and 1001, the prepared baseline command below also requires its exact separately approved `matched_baseline` permission and an absent target; currently no permission is activated:

```powershell
& $Python -m scripts.matched_baseline_v1 --config "reward_validation/working_version_20261116_01/plans_v3/seed777_baseline.disabled.json" --config-sha256 cd359efadcbc7f2c1107126a08eeca6248ff78338fe2ae2e84c77ec5ed809364 --execute-approved-baseline
& $Python -m scripts.matched_baseline_v1 --config "reward_validation/working_version_20261116_01/plans_v3/seed1001_baseline.disabled.json" --config-sha256 d879bb0b6f3eaea011dd71bf224b13ed6e01611fcce67aa94d69cf6b5e853dad --execute-approved-baseline
```

After that future execution, independently verify via `scripts.matched_baseline_v1 --config <pinned-config> --config-sha256 <trusted-pin> --inventory <pinned-inventory-reference-json>`. Then prepare a new capture binding through `research_tools_v1 prepare-capture`, with the exact same-seed baseline and new source pins. Capture uses guarded v5 with an empty live catalog; allowlisting and execution need separate approval. Its supported interface is `--config <prepared-file> --execute-approved-capture`, but no real777/1001 command is fabricated before the required baseline/authorization binding exists.

After capture, require complete model/prediction/metric/stopping/manifest parity. Only a subsequent approved analysis may resolve its exact budget, produce a fresh ledger and nonpayable unapproved draft. Never infer budget from best checkpoint or configured maximum. The approved rate, where a valid seed-specific authorization exists, is 10,000 smallest units per verified executed round at 0.01 precision. Missing registered authorizations and registry proofs are explicit gates, not defaults.

## Order and safeguards

1. Review/approve 2026 reward analysis using existing verified capture; no new training.
2. Approve 777 baseline only, verify it; separately approve capture, verify exact parity; separately approve reward analysis.
3. Repeat for 1001. Preserve all prior evidence and failed attempts.
4. Aggregate actual completed sources after each checkpoint, labeling sample size and unequal run budgets.

All outputs are isolated and create-only. No automatic retry, overwritten ledger, retrospective approval, selected-checkpoint substitution, blockchain path, final-test access, wallet or payment is supported by these offline commands. A zero exit alone is insufficient: reopen inventories, verify hashes, completion and draft references. Deep local Windows paths are handled internally without changing canonical references. The original WinError5 remains unexplained.
