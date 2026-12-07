# Controlled Sylvera data-restriction experiment, version 1

Status: preparation only. No new real-data training or reward analysis is authorized here.

The question is whether the existing marginal-contribution reward method responds
to a controlled reduction in one agency's training data. Reduced data may reduce
useful contribution, but this is a hypothesis: neither a last-place ranking nor a
monotonic decrease is guaranteed. Passing this experiment would provide evidence
of sensitivity and consistency, not prove universal correctness or fairness.

## Architecture and unchanged contracts

`scripts.sylvera_restriction_v1` prepares and verifies input bundles. It has only
`prepare` and `verify` commands; it never calls execution entry points or
registers an authorization. It reuses `scripts.matched_baseline_v1.prepare` and
its independent preflight. The established offline V7 runner, evidence writer,
coalition reconstruction, exact Shapley, Gini, allocation, ledger and completion
implementations are unchanged. The existing guarded runner remains responsible
for any separately approved future execution.

New identity: `V7_100_SYLVERA_DATA_RESTRICTION_V1`. Four paired seed blocks:
42, 123, 777, 1001. The completed full-data runs are candidate control references.
Seed 2026 is excluded because its new 100-round capture failed; its failed record
and diagnostics remain intact. It is not counted as a completed control.

## Intervention and reproducibility

For each seed, prepare full-data control references, moderate 50% and strong 25%
Sylvera data conditions. Only Sylvera's local training CSV changes. Both human and
CADT-derived training records are included in the sampling population. Preserve
every retained cell, including the original sample weight; do not regenerate
pseudo-labels, renormalize weights, refit preprocessing or change local boosting.

Fractions refer to unique `project_group_id` values, not independent rows.
Group by encoded class, human flag, CADT flag and label-source type. Allocate
project counts using largest-remainder quotas with deterministic stratum ties.
Within each stratum order projects by SHA-256 of sampler version, seed and project
ID. The strong selection must be strictly nested in the moderate selection. Keep
all rows of each selected project in original order. Mixed-class/source projects
are rejected pending a separate sampling protocol. Reject any selection that
would eliminate an entire observed stratum. Record actual row and project
fractions; they can differ if projects contain multiple rows.

Copy Calyx, BeZero, human validation, fitted preprocessor, feature schema, split
registry and other approved supporting inputs byte for byte. Update only Sylvera
training bytes, derived client counts, the versioned manifest and execution
location/identity metadata. Parent `source_model`, selected-model and history
files are retained as parent context, never as restricted-condition evidence.

The parent seeds have different frozen validation and fitted-preprocessor hashes
(the feature-schema hash is shared). "Unchanged validation/preprocessing" means
unchanged **within each seed across conditions**, not identical across seeds.
Across-seed variation includes the existing split, CADT and training differences.
Use matched within-seed changes to assess the restriction; do not replace those
seed-specific artifacts with one global split or refitted preprocessor.

Preserve maximum 100, patience 15, minimum cycles 15, strict V7 improvement
comparison with `1e-12`, parameters, agency ordering and reward policy. Each
condition requires its own new matched baseline and future capture parity.

## Approval gates

Preparation creates `baseline.disabled.json`, `restriction.disabled.json`, and
`prospective_inputs.NOT_APPROVED.json`. The last file is an intent, not an approved
budget manifest. It proposes 10,000 smallest units per verified executed round,
precision 0.01. Never resolve a schedule from an assumed duration.

No restricted-condition baseline exists yet. Future capture configurations cannot
be validly finalized until their own exact-comparable baselines exist. Planned
run identities are reserved in the disabled plans; no capture allowlist, budget
registration or registry proof is activated by preparation. Baseline execution,
capture execution and reward analysis are separate future approval checkpoints.

## Analysis specified before the restricted results exist

Use the same four seeds in all three conditions. Compute per-seed agency totals
(basic, bonus and total virtual units), units per executed round, allocated-budget
shares, signed Shapley per adaptive round, and ranking. Report each measure as
mean ± **sample standard deviation across four seeds**. Also keep per-seed rows.
The ± value is neither a confidence interval nor a minimum-to-maximum range.
Raw total units are descriptive because early stopping can change duration.

Primary sensitivity measures: paired within-seed changes in Sylvera's signed
Shapley per adaptive round, reward units per executed round and reward share.
Report last-place frequency, ties, direction of change and whether changes are
monotonic across full/50%/25%. Summarize paired changes as mean ± sample SD.
Report all outcomes, including contradictory or unchanged rankings; do not tune
the restriction after inspecting its rewards. Round 1 remains equal basic payment,
with no Shapley or Contribution Gini. Adaptive rounds retain the established exact
signed Shapley and reward mechanism.

Keep basic payments and bonuses separate: the approved policy intentionally pays
basic rewards even when signed contribution is nonpositive. A smaller dataset
need not produce a lower total reward in every seed, especially if training
duration or the adaptive basic pool changes. Check signed contribution, bonuses,
normalized total compensation and paired outcomes together before diagnosing a
calculation bug.

Sylvera was selected after observing the control results. This is an exploratory
targeted validation, with four seeds and heterogeneous agency data. Fewer samples
do not guarantee a weaker learner: removing noisy/redundant samples can help.
Do not call the original agency distributions uniform or infer misconduct.

The fitted preprocessor and CADT pseudo-labels are deliberately frozen from the
parent pipeline. They may already encode information from the original training
population. This tests the effect of fewer direct local training samples under
that fixed pipeline; it is not a data-erasure experiment or proof that all indirect
influence of removed projects has been eliminated. A study that regenerates
teachers or refits preprocessing would be a distinct, separately specified test.

## Supported preparation commands

```powershell
.\.venv\Scripts\python.exe -m scripts.sylvera_restriction_v1 prepare --parent-plan <existing-100-round-experiment.disabled.json> --parent-sha256 <its-raw-sha256> --output <new-seed-preparation-directory>
.\.venv\Scripts\python.exe -m scripts.sylvera_restriction_v1 verify --config <restriction.disabled.json> --config-sha256 <its-raw-sha256>
```

Generated `commands.json` records exact paths and hashes for the actual prepared
files. Its baseline command omits `--execute-approved-baseline` and is preflight
only. Do not add an execution flag without a separate approved checkpoint.
