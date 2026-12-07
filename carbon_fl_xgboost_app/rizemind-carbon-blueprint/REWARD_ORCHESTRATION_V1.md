# Offline reward orchestration v1

These are new versioned entry points. Historical seed-specific scripts, source
pins, scientific modules and records remain unchanged. V7 XGBoost with fixed-label
Macro-F1 is the supported production adapter; this does not add other metrics or
production FL algorithms. All rewards and settlement drafts remain nonpayable.

## Permission gates

`reward_configs/research_workflow_permissions_v1.json` starts with an empty
`permissions` list. An entry binds `identity`, `action` (`matched_baseline` or
`reward_analysis`), `configuration_sha256`, and `execution_enabled`. Only a
separately authorized, reviewed catalog activation can enable an exact pinned
configuration. Both execution modes also require an explicit command flag.
This engineering checkpoint activates nothing. Prepared configurations are not
approvals, and hashes are not authenticated signatures.

Every new configuration pins the current scientific source inventory and the
four orchestration module hashes. A future code change requires a new reviewed
configuration; historical pins must not be silently replaced. All paths reject
links and protected output overlap. Outputs must be absent and are claimed once;
failure artifacts remain in place and no automatic retry exists.

Pins also cover the unchanged baseline/guarded helpers reused by these modules.
They are rechecked at finalization boundaries. Baseline configurations retain
the existing minimum5GiB free-space floor; the floor cannot be reduced through
ordinary configuration. Read-only ledger verification fingerprints the original
database and WAL/SHM sidecars before and after using its temporary copy.

## Matched baseline

API `scripts.matched_baseline_v1.prepare` verifies frozen inputs, seed, registry,
environment, maximum rounds, stopping configuration and safe output before
publishing a new capture-disabled configuration. `preflight` is read-only.
`verify` independently reopens every global model, probability array, original
metric and stopping observation using the existing baseline verifier.
`bind_capture` verifies same-seed/source/registry provenance and produces a
disabled baseline-to-guarded-capture binding; it does not activate a capture.

Commands below are syntax templates, not execution approval. Replace placeholders
only with verified prepared paths and their complete saved-file SHA-256 values.

```powershell
.\.venv\Scripts\python.exe -m scripts.matched_baseline_v1 --config <preparation-spec.json> --config-sha256 <sha256> --prepare
.\.venv\Scripts\python.exe -m scripts.matched_baseline_v1 --config <baseline-config.json> --config-sha256 <sha256>
.\.venv\Scripts\python.exe -m scripts.matched_baseline_v1 --config <baseline-config.json> --config-sha256 <sha256> --inventory <inventory-reference.json>
```

Only after separate baseline approval and exact catalog activation:

```powershell
.\.venv\Scripts\python.exe -m scripts.matched_baseline_v1 --config <baseline-config.json> --config-sha256 <sha256> --execute-approved-baseline
```

The existing strategy observer delegates training unchanged and copies outputs;
capture is explicitly false. It never creates Shapley, reward allocations or a
reward ledger. A baseline's round count cannot resolve a future capture budget.

## Reward analysis

`scripts.reward_analysis_v1.verify` verifies a pinned configuration, complete
capture inventory, frozen bundle, original policy, registry, same-seed baseline,
model/metric/prediction parity, terminal evidence and exact/prospective approval.
Verification does not resolve a budget or create outputs. The default command is
verification only:

```powershell
.\.venv\Scripts\python.exe -m scripts.reward_analysis_v1 --config <analysis-config.json> --config-sha256 <sha256>
```

After separate reward-analysis approval and exact catalog activation:

```powershell
.\.venv\Scripts\python.exe -m scripts.reward_analysis_v1 --config <analysis-config.json> --config-sha256 <sha256> --execute-approved-analysis
```

Analysis has no training invocation. It requires 10000 smallest units per actual
verified round and precision0.01 through a real seed-specific approval. Exact
schedule v1 remains supported. Prospective authorization remains separate from a
resolved exact schedule, which is created only during approved execution after
V7 terminal verification and mandatory trusted prospective registration.

All exact games and allocations pass before SQLite finalization begins. Existing
APIs provide actual pre-round models, eight V7 coalitions, exact signed Shapley,
Gini, deterministic allocation, retained budgets, idempotent storage, accumulation,
completion, draft revalidation, fairness and comparison. Reports include exact
JSON and Markdown/CSV exports. Drafts are never approved by this module.

Reconstructed coalition model bytes are saved under their existing utility
artifact references and reopened with hash verification before ledger writes.

## Completed-result descriptors and aggregation

`scripts.aggregate_rewards_v1.aggregate` consumes a list of pinned descriptor
references `{path, sha256}`. A `completed_research_result_v1` descriptor contains:

- A pinned `analysis_configuration`.
- `result_root` and a pinned `result_inventory` containing exactly `{files: ...}`.
- A pinned original `ledger_reference`.
- Pinned `reports` for accumulation, completion, settlement, fairness and comparison.
- `evidence_kind`: real_observation or synthetic_fixture. They cannot be mixed.

Descriptor SHA-256 values must come from the caller's trusted expected reference;
an envelope's own hash is not authorization. This allows existing exact-budget
and prospective-budget studies to be read without rewriting them.

The aggregator verifies current source bytes and temporary read-only ledger
copies, freshly verifies completion, revalidates the supplied draft and checks
saved report bindings/reconciliation. It does not reconstruct coalitions,
recalculate Shapley or generate new participant entitlements. It exports to a
new directory only:

```powershell
.\.venv\Scripts\python.exe -m scripts.aggregate_rewards_v1 --sources <pinned-source-list.json> --sources-sha256 <sha256> --output <new-aggregate-directory>
```

Reports preserve actual sample size and missing seeds. Raw budgets and totals are
duration-dependent; approved-budget/allocated-budget participant shares,
per-round averages, allocation/retention fractions and fairness metrics provide
normalized comparisons. Means, population variance, standard deviation and range
are descriptive across completed seeds, not across rounds. Undefined statistics
carry explicit sample sizes. No significance, universal fairness, agency
misconduct or superiority of Adaptive is inferred.

Allocation and retention percentages are exact Fraction values in percentage
units, alongside their0-to-1 fractions. Descriptive standard deviations use a
fixed40-digit decimal context with ROUND_HALF_EVEN; money remains integer units.
Final engineering configurations live under the checkpoint's
`final_preparation_v3/`. Earlier engineering plans remain preserved but stale and
execution-disabled; they must not be activated.

Hashes check consistency with trusted expected pins; they do not authenticate a
privileged controller. Filesystem and SQLite cannot share a perfectly atomic
snapshot; source fences detect observed changes and future review must verify
again. Identity splitting, tiny-positive bonuses, basic payments to nonpositive
contributors, rounding-sensitive ranks and validation overfitting remain known
limitations. No wallet or real payment interface is added.
