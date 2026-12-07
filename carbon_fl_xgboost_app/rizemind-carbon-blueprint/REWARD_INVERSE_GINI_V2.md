# Inverse Contribution-Gini policy, version 2

`reward_configs/adaptive_inverse_gini_v2.json` and
`src/rewards/inverse_gini_v2.py` implement the explicitly selected policy:

`basic_fraction = 2/5 - normalized_contribution_gini/5`

For positive-payable rounds, equal positive scores produce a 40% basic pool;
maximum inequality produces a 20% basic pool. The remainder is the contribution
bonus pool. Round 1 remains 100% equal basic payment. No positive payable score
still means 20% equal basic payment and 80% retained, with Gini unavailable.
No basic-eligible participant means full retention. Existing exact Gini and
largest-remainder routines are reused, including the original bonus tie rotation.

The new pure allocator accepts exact saved signed contributions and explicitly
verified eligibility. It supports dynamic participant counts and actual round
numbers; it never calls training, coalition evaluation, storage or settlement.
Source eligibility and hash verification are the calling controller's duty.

## Regenerate the existing experiment family

```powershell
.\.venv\Scripts\python.exe -m scripts.reallocate_policy_v2 --output reward_validation/NEW_UNIQUE_OUTPUT --execute-approved-reallocation
```

Use an absent output directory under `reward_validation`. Outputs inside sealed
historical studies are rejected. Without `--execute-approved-reallocation`, the
command returns `execution_disabled` and does not create an output directory.

The supported source inventory covers the completed 100-round-maximum full-data
control, all three agencies' 50%, 25%, 10% and 5% sample-retention experiments,
the full-data 4/2/1 local-boosting-round study, update-strength diagnostics and
the predeclared fixed-context local-round diagnostics. Available paired seeds
are 42, 123, 777 and 1001. Missing seed-2026 sources are explicitly unavailable.
Failed original attempts are preserved and do not substitute for approved
verified recovery sources.

Before changing any allocation, the command verifies the source seals, ledger
bytes and SQL integrity/amounts for ledger-backed sources, saved attribution
hashes, complete round coverage, exact signed values and eligibility. It
independently reproduces the old amounts. A separate floor/remainder audit and
pairwise absolute-difference Gini calculation verify every new allocation.
Consumed input bytes are checked again afterward. No Shapley, model training
or coalition evaluation is repeated.

## Version and authority boundaries

The old `adaptive_v1` loader, algorithms, configuration, ledgers and approval
catalogs remain unchanged. Historical records continue to identify V1.
The new entry point selects V2 explicitly; changing a policy file does not
silently migrate the legacy training/reward orchestrators or their trusted
authorization bindings. Future training or production-ledger orchestration
must bind its new policy and authorization references explicitly.

The regenerated V2 results are offline, virtual, nonpayable policy
counterfactuals on the same completed training histories. They are not
replacement finalized V1 ledgers or settlement authority. The command creates
source-bound JSON/JSONL and CSV research records, not a production reward
database, wallet instructions or settlement approval.

The policy change alters reward sensitivity to unequal scores. It cannot alter
the saved Shapley values or guarantee that fewer samples/boosting rounds make
an agency less useful. Mean ± sample SD is reported across seed summaries;
different training durations require per-round normalization.

The executed checkpoint and results are documented in
`reward_validation/inverse_gini_v2_20261130_01/FINAL_INVERSE_GINI_V2_RESULTS_REPORT.md`.
