# Adaptive participant rewards: Version 1 offline foundation

This is a proposed reward mechanism. It has not been experimentally validated
and does not guarantee fairness.

## What Step 1 implements

Step 1 defines immutable Python data classes, record validation, and a complete
reward-policy configuration. A frozen data class cannot have its fields changed
after creation. Collections inside records use tuples rather than mutable lists.

The Step 1 foundation is in `src/rewards/`. It uses only the Python standard library. It
does not import the training server, Flower, XGBoost, Web3, or Rizemind. It does
not run training, read training or final-test data, calculate rewards, create a
database, verify real identities, approve a settlement workflow, or send tokens.

Record checks reject inconsistent examples. They are not implementations of
Shapley, Gini, allocation, rounding, accumulation, or settlement. A reference to a
file and its SHA-256 hash is a description, not proof that the file exists or is
correct. The later evidence layer must check the referenced files and facts.

## Policy configuration

`reward_configs/adaptive_v1.json` contains every required setting. The loader
rejects missing fields, extra fields, duplicate JSON keys, wrong types, and
settings that conflict with the agreed Version 1 policy. It supplies no hidden
policy defaults. Settings are grouped into `round1`, `adaptive`, `participation`,
`fallback`, `accounting`, and `operations`.

Decimal values in JSON are strings, such as `"0.20"`. Python reads these as
`Decimal` values without first passing through binary floating-point numbers.
Records use integer amounts in the smallest reward unit. With precision `0.01`,
100 reward units are represented by `10000`. Valid decimal precisions are
`1`, `0.1`, `0.01`, `0.001`, and smaller powers of ten. Negative budgets, floats,
and booleans are not accepted as integer amounts.

To load the policy from the blueprint directory:

```python
from src.rewards import load_policy

policy = load_policy("reward_configs/adaptive_v1.json")
```

This reads only that configuration file. It does not open data or model files.
Changing a Version 1 rule requires a reviewed later policy implementation, not
just changing the JSON and keeping the same version name.

## Round 1: equal participation rewards

Once Round 1 completes successfully and participation evidence is complete, its
full virtual budget will be shared equally among eligible agencies. This is a
special initial policy, outside the normal 20%-40% basic-payment range.

Round 1 reward records have no Shapley value, Contribution Gini, or adaptive
budget split. Those fields are not applicable, not invented zeros. Reward Gini
can be calculated later to describe payments, including rounding differences.

We use this rule because initial agency models can have different XGBoost
starting settings. We avoid first-round contribution attribution; we do not
change how XGBoost trains or initializes models.

For a budget of 100, an example future rounded allocation is 33.34, 33.33,
33.33 when the declared tie order selects Calyx first. Step 1 can describe such
a record, but does not calculate it.

## Round 2 onward: basic payments and bonuses

The basic payment supports accepted, eligible participation. It is shared
equally. The bonus recognizes positive measured contribution.

Later steps will build temporary coalition models using the actual previous
global model and V7 tree aggregation. Each model will be evaluated using the
same frozen human-labelled validation data. Macro-F1 will explicitly include
rating classes `[0, 1, 2]`, with zero-division handling fixed at zero. The
coalition utility is its macro-F1 minus the starting model's macro-F1.

Exact signed Shapley values will describe how much each agency adds across
different groups. Temporary coalition models must never replace the normal
global model. All-agency predictions must match normal V7 aggregation. Missing
or failed required evaluations hold allocation; they never become zero scores.

The proposed split is:

```text
Basic fraction = 0.20 + 0.20 * normalized Contribution Gini
Bonus fraction = the remaining share
```

Contribution Gini uses nonnegative bonus scores for all basic-payment-eligible
agencies, including zeros. The basic fraction ranges from 20% to 40%. Reward
Gini is a separate measurement calculated after allocation and is not an input
to this formula. Neither calculation is implemented in Step 1.

## Zero and negative contributions

An accepted, eligible agency keeps its basic payment even when its signed
contribution is zero or negative. It receives no bonus in that case. Rejected
or ineligible agencies receive no reward.

Original signed contributions remain unchanged. Only bonus-score records use
zero instead of a negative value. Positive eligible scores must not be silently
rounded down to zero. There is no minimum-contribution threshold in Version 1.

Future reports will show repeated zero and negative contributions. The optional
consecutive-warning threshold is currently `null`, meaning unconfigured. There
is no automatic penalty, basic-payment removal, or ban. A valid but useless or
harmful update can still earn basic payment. This is an accepted tradeoff that
future manipulation experiments must investigate.

## No positive contributions

For a successfully completed adaptive round with complete evidence but no
positive bonus scores, the future allocator will share 20% equally among
eligible agencies, award no bonuses, and retain 80%. Contribution Gini is
unavailable with a reason, not zero.

For budget 100, an example is 6.67, 6.67, 6.66, with 80 retained. If nobody is
eligible, retain the entire budget. If required evidence is missing, hold the
calculation instead of applying either fallback. These rules do not replace
the special Round 1 equal-payment rule.

Very small positive improvements can still receive a large bonus pool. Later
experiments will test that behavior and the change between zero and tiny positive
totals. Step 1 does not introduce a threshold or claim this behavior is fair.

## Record types

| Type | What it describes |
|---|---|
| `RewardPolicy` | All Version 1 rules and disabled operational settings |
| `RunIdentity` | Experiment, attempt/run, policy, scope, and optional seed |
| `ArtifactReference` | Relative evidence path and lowercase SHA-256 hash |
| `AgencyRegistration`, `AgencyRegistry` | The three agencies and identity references |
| `TrainingRun` | Planned rounds, integer budgets, precision, input and stopping references |
| `ParticipationEligibility` | Accepted update, identity evidence, and eligibility decisions |
| `UpdateReference`, `RoundEvidence` | Update/model references and round-completion evidence |
| `SignedContribution` | Original score, separate bonus score, and evaluation reference |
| `GiniMeasurement` | Supplied standard/normalized values or an unavailable reason, plus population |
| `AgencyAllocation`, `RoundRewardAllocation` | Supplied per-agency amounts and an unpaid/held round record |
| `RoundAllocationReference`, `AgencyTotal`, `AccumulatedRewards` | Source receipts and supplied accumulated amounts |
| `TrainingCompletionOutcome` | Run result, actual completed rounds, and stopping evidence reference |
| `FinalSettlement`, `OfflineSettlementApproval` | Settlement snapshot and a simulation-only review record |

Constructing an eligibility or approval record does not perform identity
authentication or authorize real payment. Future checks must establish those
facts. Warning counts, identity verification, and wallet ownership checks are
not implemented here.

## Separate statuses

| Record | Allowed status values |
|---|---|
| Training | `running`, `success_full`, `success_early_stop`, `failed`, `interrupted`, `unknown` |
| Round reward | `evidence_incomplete`, `held`, `finalized_unpaid` |
| Accumulated unpaid totals | `unpaid`, `held` |
| Settlement | `draft`, `held`, `offline_approved` |
| Future transfer | `not_submitted`, `submitted`, `confirmed`, `failed`, `uncertain` |

Each group is a separate Python enum. A status from one group cannot be used in
another group. All Version 1 allocation and settlement records must keep
transfer status `not_submitted`; the other future statuses cannot be used in
current records.

A successful training outcome can coexist with held rewards. A held allocation
has no finalized amount lines or retained amount, rather than pretending that
missing information is a finalized zero-payment result. A finalized allocation
includes all three registered agencies, including zero recipients.

## Accumulation and failure

Future accumulated totals will be derived by summing verified finalized round
records. They will not be mutable balances repeatedly increased on retries.
Current record validation checks unique source round/allocation IDs and internal
budget totals; it does not read or sum the referenced receipts. The later ledger
will prevent conflicting writes and check those source records.

Calculated rewards are unpaid. No tokens are sent per round. If training fails
or is interrupted, keep completed-round allocations and hold final settlement.
Do not delete those allocations or merge them into a new training attempt.

Successful early stopping may count as completion only when the existing frozen
V7 stopping and completion checks pass. Include only actually completed rounds.
Future planned budgets remain unused, separate from retained completed-round
budget. Completion records must identify contiguous rounds and provide evidence
for success. These structural checks do not themselves verify model execution.

## Settlement and scope boundaries

`simulation` and `comparison` are separate scopes. Comparisons cannot become
settlement records. The future `authorized_entitlement` enum value is reserved,
but constructing such a run is rejected in offline Version 1 because real
entitlement-run authorization has not been defined.

Current settlement structures support drafts, holds, and explicit simulation
review records. Unheld settlements require a supplied successful training
outcome, unheld totals, and references for every completed round. Approval must
bind the exact run, settlement ID, and snapshot. A held or failed run cannot
carry an approved settlement. Review records require a reviewer identifier and
a timestamp with a timezone; they do not implement reviewer authentication.

Blockchain network, token, token precision, conversion, real approval authority,
wallet ownership verification, and entitlement authorization are explicitly
`null`. Blockchain execution, signing, and submission are `false`. The loader
rejects attempts to enable or configure them in this Version 1 policy.

The live V7 round-closure path can call legacy distribution/minting functions.
This package neither calls nor changes that path. Later offline evidence work
must stay separate from those functions. No claim is made that old live runs
were transaction-free.

## Step 2: agency registry and participation checks

`src/rewards/registry.py` now checks identity associations and participation in
offline research. It uses the exact V7 mapping: Calyx is partition 0, BeZero is
partition 1, and Sylvera is partition 2. Display names are labels only. An alias
such as `calyx-1` cannot create a fourth agency slot.

This module does not open files, train models, verify signatures, inspect model
trees, calculate Shapley or Gini, allocate rewards, or contact a blockchain.
There is no production authentication service or persistent submission ledger.

### Registration is different from checking a submission

`create_registry()` creates the three fixed slots. It does not invent identity
credentials or mark organizations as verified. Without caller-supplied identity
bindings, submissions remain held. Identity strings are treated as exact opaque
values; a display name or claimed partition does not prove identity.

`SubmittedUpdate` represents untrusted claims. It may contain an unknown agency,
a wrong partition, or a claimed verification label so those claims can receive
an explicit rejection or hold reason.

`ReplayParticipationEvidence` is a separate, controller-supplied record. It binds
the run (including scope, seed, and policy), round, registry version, agency,
partition, expected identity, update hash, identity reference, and prior update
validation result. The experiment controller must supply this record through a
trusted input path, separately from participant messages. Never let a submitter
provide its own trusted evidence. A hash string alone does not authenticate a
person or prove that a referenced update file has those bytes.

Step 2 checks these declarations against each other. Later evidence work must
read the files and check their contents and hashes. The update-acceptance flags
describe prior replay checks; this module does not itself validate XGBoost
structure or prove that training happened.

### Simulated evidence is not real authentication

Matching controller replay evidence produces an identity kind of `simulated`.
The output explicitly records its simulation or comparison scope. It keeps
`identity_verified=False`: that flag refers to external verification. A
simulated agency can qualify for a virtual research basic payment without being
called authenticated in the real world.

The `externally_verified` evidence kind is reserved for future integration. A
message claiming that kind is currently held with
`external_authentication_adapter_unavailable`. Even a registry's structural
`registration_verified` flag is not enough to authenticate a submission. No
signature, organization record, or wallet ownership evidence is generated.

`ParticipationEligibility` now also has an explicit identity kind, scope, run
context, and round ID. Existing Step 1 structural fixtures without those fields
remain compatible, but the new bonus checker requires an explicit identity
kind. Step 2 never treats a legacy boolean as new verified participation.
Round evidence and allocation records reject explicitly bound participation
copied from another run or round.

### Checking a round

Call `check_round_participation()` with the expected registry, run, round, full
submission set, and controller replay evidence. It returns immutable decisions
and exactly three canonical participation slots.

Checks include registration, correct partition, run/round/scope, identity
binding, matching evidence reference and update hash, and the supplied V7
update-validation outcome. A technically accepted update may still be declared
reward-ineligible by the controller's participation rules.

Unknown agencies, wrong partitions, mismatched identities, and wrong run/round
claims are rejected. Missing or unconfigured identity evidence is held. Invalid
controller evidence raises `RewardValidationError`; it never produces a
successful check by silently dropping the inconsistency.

The round result is `complete` only when all three required agency slots have
accepted, identity-associated updates. Otherwise it is `held`, with reasons.
`complete` means participation evidence is complete. It is not proof of
successful training, completed model evaluation, reward readiness, or payment.
The later completion checker still has to verify those facts.

Rejected extra messages do not replace valid slots. For example, a forged
fourth message claiming Calyx's partition is rejected while the three genuine
replay slots can remain complete. A missing or rejected required slot cannot
become a successful two-agency round.

### Duplicate handling

For one expected run and round:

| Input | Result |
|---|---|
| Same message repeated unchanged | One decision, with an occurrence count |
| Same accepted update hash under a new message ID | One canonical slot; other decisions are `identical_retry` with no reward eligibility |
| Two accepted different update hashes for one agency | Both are conflicting; that agency slot and round are held |
| One message ID reused with conflicting fields | All variants of that message ID are conflicting; none wins |
| Same update hash under another file path | No extra slot; file-byte checking remains later work |

Representative selection and output ordering are deterministic. Reordering
arrival does not choose a conflicting winner. Consumers must use the three
canonical `participation` records, not count diagnostic messages as participants.

These checks are stateless. Each call must supply the full known round input
set, not just the latest message. Separate incomplete calls do not establish a
persistent acceptance history. The later ledger will provide durable duplicate
protection. Conflicts deliberately hold processing; this is not a claim of
protection against denial-of-service attacks.

### Basic eligibility and positive-contribution bonuses

`check_round_participation()` does not accept Shapley scores. Basic eligibility
depends only on the participation checks. Bonus eligibility starts false because
no positive score has been established.

`resolve_bonus_eligibility()` applies the sign rule to a supplied score for the
same participation round. It does not calculate or authenticate the score.
The later evaluator must provide the checked value.

| Case | Basic eligibility | Bonus eligibility |
|---|---|---|
| Eligible Round 1 participation | Unchanged | False; no score needed |
| Eligible adaptive round, score pending | Unchanged | False, pending score |
| Eligible adaptive round, positive score | Unchanged | True |
| Eligible adaptive round, zero or negative score | Unchanged | False |
| Rejected, held, or reward-ineligible slot | False | False |

A missing score is not replaced with zero, tiny positives are not thresholded,
and one or repeated negative scores trigger no penalty here. Wallet registration
and ownership verification remain disabled and separate.

### Step 2 tests

```powershell
.\.venv\Scripts\python.exe -m unittest discover -s tests -p "test_reward_registry.py" -v
.\.venv\Scripts\python.exe -m unittest discover -s tests -p "test_reward_schema.py" -v
.\.venv\Scripts\python.exe -m unittest discover -s tests -p "test_reward_policy.py" -v
.\.venv\Scripts\python.exe -m unittest tests.test_early_stop_server tests.test_central_validation_selection tests.test_v7_comparison.TrainingInvariantTests -v
.\.venv\Scripts\python.exe -m ruff check src/rewards/registry.py src/rewards/schema.py tests/test_reward_registry.py
.\.venv\Scripts\python.exe -m ruff format --check src/rewards/registry.py src/rewards/schema.py tests/test_reward_registry.py
```

All registry tests use synthetic identity strings and reference records. The V7
mapping test reads its constant through Python's syntax parser without importing
the training module. The import-isolation test checks that training, blockchain,
network, and ledger packages are not loaded by registry import and creation.

## Step 3: offline training and round evidence

`src/rewards/runner.py` provides `run_offline()`. This is a separate Python API,
not a live server or a payment command. It takes an approved frozen V7 bundle,
its expected manifest SHA-256, a run identity, the Step 2 registry, and a fresh
output directory. Identity labels must be supplied by the research controller.
It accepts simulation and comparison records, not payable entitlements.

The runner checks the frozen inputs before training. It uses the existing
`FlowerClient.fit`, `V7Strategy.aggregate_fit`, central validation, best-model
selection, and stopping rules. The controller calls Calyx (0), BeZero (1), then
Sylvera (2). All three updates are required. Each later round starts from the
actual previous global model. Round 1 has no previous trained model.

The runner does not start the live server, use blockchain round closure, score
coalitions, or invoke generic final-test output code. It refuses enabled
`V7_PHASE_GATEWAY` telemetry and unsupported runtime versions. Bundle paths are
limited to the existing portable V7 input filenames. A locked-test reference is
metadata only; it never authorizes reading final-test features. Frozen bundles
and their serialized preprocessors must come from a trusted source.

### What is saved

`src/rewards/evidence.py` saves the exact raw model JSON and the original
submitted transport payload. It records tree groups, iteration pointers, base
scores, feature metadata, row counts, hashes, run/round references, and the
controller's observed client association. It also records dependency versions
and hashes of Python sources, including nested `src/rewards/` files.

Example output (the other two agencies have the same four update files):

```text
output/
  run_manifest.json
  registry.json
  configuration.json
  input_references.json
  provenance.json
  run_status.json
  rounds/
    round_000001/
      state.json
      updates/
        0_calyx.json
        0_calyx.payload
        0_calyx_identity.json
        0_calyx_acceptance.json
        ... BeZero and Sylvera files ...
      aggregated_model.json
      validation.json
      validation_predictions.json
      manifest.json
    round_000002/
      starting_model.json
      ... same remaining files ...
  training_diagnostics/
  final_model.json
  selected_model.json
  history.json
  run_result.json
```

There is no `starting_model.json` in Round 1. The run manifest links the policy,
configuration, registry, frozen input references, and source/version information.
The round manifest links every required round file. Validation results are the
existing training measurements, not a new reward evaluator.

### Safe publication and verification

Files are first written inside `.staging/round_000001/`, using temporary files
and atomic replacement. Before publication, the collector checks all files,
rebuilds the full three-agency aggregate using the existing append method, and
checks model predictions and validation results. It then renames the complete
round directory into `rounds/`. Incomplete staging directories never count as
completed evidence. Identical observations reuse one slot; conflicting ones
cannot complete a round. Existing output directories cannot be reused.

`validate_round_evidence()` checks hashes, references, safe paths, model format,
agency order, controller bindings, Step 2 participation, and full aggregation.
Later-round starting models must match the previous committed global model.
Pass `validation_matrix` to also check saved predictions and metrics against
the loaded model. Without that matrix, file/structure checking alone does not
prove prediction equivalence. Pass `bundle_root` to recheck the original frozen
validation, preprocessing, feature-schema, and bundle-manifest files.

Pass trusted `expected_run_manifest_sha256` and
`expected_round_manifest_sha256` values to detect rewritten manifests.
Hashes detect changes relative to trusted references. They do not prove honest
training or protect against an attacker who replaces both files and all trusted
hashes. Source hashes record provenance; they are not digital signatures.
The evidence directory and controller remain trusted local research components.

Controller identity evidence is explicitly **simulated**. It comes from the
actual client instance called by the controller, not just a claimed partition
inside a client message. It is not real organization or wallet authentication.

On failure or interruption, previously completed rounds remain saved; partial
files remain staged, and the run status records the failure. Successful early
stopping uses existing V7 rules. These are offline training outcomes, not final
settlement approval. No rewards or balances are calculated here.

Immutable evidence is deterministic for identical inputs in the pinned runtime.
Existing training diagnostics contain timing information and are kept separate.
`capture_evidence=False` skips round evidence capture; synthetic tests verify
that this leaves models, predictions, validation history, and selection unchanged.

### Step 3 verification

The runner tests use tiny synthetic frozen bundles. An independent reference
follows the existing offline V7 comparison path. Tests compare exact per-round
model bytes/hashes, validation predictions/history, best-model selection, and
early-stopping round counts. They also guard forbidden network and blockchain
calls. Evidence tests damage files and references, interrupt writes, and compare
loaded models and predictions. No full real-data replay has been performed.

```powershell
.\.venv\Scripts\python.exe -m unittest discover -s tests -p "test_reward_runner.py" -v
.\.venv\Scripts\python.exe -m unittest discover -s tests -p "test_reward_evidence.py" -v
.\.venv\Scripts\python.exe -m ruff check src/rewards/runner.py src/rewards/evidence.py tests/test_reward_runner.py tests/test_reward_evidence.py
.\.venv\Scripts\python.exe -m ruff format --check src/rewards/runner.py src/rewards/evidence.py tests/test_reward_runner.py tests/test_reward_evidence.py
```

## Step 4: exact rounding and Round 1 allocation

`src/rewards/rounding.py` provides four reusable functions:

- `to_smallest_units(Decimal("100.00"), Decimal("0.01"))` returns `10000`.
- `from_smallest_units(3334, Decimal("0.01"))` returns `Decimal("33.34")`.
- `tie_break_order()` sorts stable agency IDs and rotates left by
  `(round_id - 1) % agency_count`. Display names and arrival order are not inputs.
- `largest_remainder()` divides an integer budget using exact integer, Decimal,
  or Fraction weights. It rounds down first, then gives remaining units to the
  largest fractional remainders. The declared order breaks exact ties.

No binary floating-point amount is accepted. Conversion rejects amounts that
are not exact multiples of the precision. Large amounts do not depend on the
current Decimal arithmetic context. The weighted utility is ready for later
basic and bonus pools; adaptive allocation itself is not implemented.

The default sorted order in Round 1 is BeZero, Calyx, Sylvera. Round 2 rotates
to Calyx, Sylvera, BeZero; Round 3 rotates to Sylvera, BeZero, Calyx. The reference
fixture explicitly declares `(calyx, bezero, sylvera)` instead, giving Calyx the
extra unit. A reference override is the complete declared order, not another
rotation. Callers must declare the order before inspecting results; this stateless
utility cannot prove when a caller chose it. The actual order is saved in the
returned record, and changing it changes the deterministic allocation ID.

`src/rewards/allocation.py` provides `allocate_round1()`:

1. Receive the run identity, registry, integer budget, and trusted run/round
   manifest hashes. Load or receive the approved policy. Only Round 1 is allowed.
2. Validate Step 3 files and replay bindings using `validate_round_evidence()`.
   That verifier reuses the Step 2 participation checker and still requires all
   three accepted updates. The pinned registry and policy must match the caller.
3. Optionally apply explicit controller-supplied reward exclusions, each with an
   agency ID and reason. These remove eligibility only. They never repair absent
   identity evidence, reject a training update, or relax three-agency completion.
4. Give the whole budget equally to the remaining eligible agencies, using exact
   largest remainders. If none remain eligible, retain the whole budget.
5. Return an immutable `RoundRewardAllocation` with `finalized_unpaid` status,
   precision, tie order, method, exclusions, reason, evidence hash, and amounts.
   Bonuses are zero. Contributions, Contribution Gini, and the adaptive split
   are `None` (not applicable). `AgencyAllocation.total_units` and
   `RoundRewardAllocation.eligible_agency_ids` provide derived views.

Example call with the reference tie order:

```python
from src.rewards.allocation import allocate_round1

allocation = allocate_round1(
    evidence_root=output,
    identity=identity,
    registry=registry,
    budget_units=10000,
    expected_run_manifest_sha256=result.run_manifest.sha256,
    expected_round_manifest_sha256=result.round_manifests[0].sha256,
    reference_tie_order=("calyx", "bezero", "sylvera"),
)
```

`output`, `identity`, `registry`, and `result` are supplied by the trusted offline
controller from Step 3. An optional `bundle_root` rechecks original frozen input
files; an optional approved `validation_matrix` also rechecks predictions/metrics.
No new coalition, Shapley, or Gini scoring is performed. The evidence verifier's
existing full-aggregate reconstruction is an integrity check, not attribution.

Examples at precision 0.01 and a 100.00 budget:

| Situation | Calyx | BeZero | Sylvera | Retained | Status |
|---|---:|---:|---:|---:|---|
| Complete, all eligible, reference order | 33.34 | 33.33 | 33.33 | 0.00 | finalized_unpaid |
| Complete, Sylvera explicitly excluded | 50.00 | 50.00 | 0.00 | 0.00 | finalized_unpaid |
| Complete, all explicitly excluded | 0.00 | 0.00 | 0.00 | 100.00 | finalized_unpaid |
| Complete, zero budget | 0.00 | 0.00 | 0.00 | 0.00 | finalized_unpaid; zero_budget |
| Missing update or unreliable identity | pending | pending | pending | pending | held |

Held results have no allocations and no finalized retained amount. A zero budget
does not bypass evidence checks. Invalid arguments, such as a negative budget or
Round 2, raise `RewardValidationError`. Evidence verification failures return a
held record with a reason. Simulation and comparison scopes remain distinct;
neither is authorized to receive tokens.

The Step 3 collector currently records all accepted updates as basic-eligible.
An exclusion is a separate, trusted research-controller decision, saved in the
allocation rather than written into model evidence. It is not a new automatic
penalty, real-world identity verification, or signed approval process. Duplicate
or unknown exclusions are rejected. Later operational authorization remains open.

Repeated calculations return equal records for identical inputs. The allocation
ID includes the policy, precision, budget, evidence hashes, scope, order, and
exclusions. This is not persistent duplicate-entitlement protection: the SQLite
ledger remains later work. No files, balances, settlements, or transfers are
created by the allocator. Budget plus retained amounts reconcile exactly.

Step 4 tests use exact arithmetic fixtures and real Step 3 synthetic evidence
folders. They cover held evidence, exclusions, duplicates, configurable precision,
scope isolation, file immutability, and forbidden network/blockchain calls.

```powershell
.\.venv\Scripts\python.exe -m unittest discover -s tests -p "test_reward_rounding.py" -v
.\.venv\Scripts\python.exe -m unittest discover -s tests -p "test_reward_round1.py" -v
.\.venv\Scripts\python.exe -m ruff check src/rewards/rounding.py src/rewards/allocation.py src/rewards/schema.py tests/test_reward_rounding.py tests/test_reward_round1.py
.\.venv\Scripts\python.exe -m ruff format --check src/rewards/rounding.py src/rewards/allocation.py src/rewards/schema.py tests/test_reward_rounding.py tests/test_reward_round1.py
```

## Step 5: reconstruct eight temporary coalition models

`src/rewards/coalitions.py` adds `reconstruct_coalitions()` for completed rounds
starting at Round 2. It checks the trusted run and round manifest hashes using
the existing Step 3 evidence verifier. That verifier checks the actual previous
global model, all three update slices, controller identity evidence, and Step 2
participation. The supplied registry and full policy must match the pinned files.
Round 1 requests raise `RewardValidationError`; its equal-payment rule is unchanged.

Each coalition starts with the **actual pre-round global model**, not the best
selected model. The existing `_aggregate_multiclass_bagging()` appends selected
updates in Calyx, BeZero, Sylvera order. No agency is trained again. No numerical
model averaging or raw JSON concatenation is used.

| Coalition ID | New updates appended to the same starting model |
|---|---|
| `empty` | None |
| `calyx` | Calyx |
| `bezero` | BeZero |
| `sylvera` | Sylvera |
| `calyx+bezero` | Calyx, then BeZero |
| `calyx+sylvera` | Calyx, then Sylvera |
| `bezero+sylvera` | BeZero, then Sylvera |
| `calyx+bezero+sylvera` | Calyx, then BeZero, then Sylvera |

Checks ensure that the starting trees occur exactly once and remain unchanged.
New tree contents must match the selected update slices, with only tree IDs
renumbered by V7. Class groups, iteration pointers, feature metadata, base score,
and the rest of the starting model configuration must remain compatible.
The empty coalition must preserve the starting bytes exactly. The full coalition
must match the saved post-round model bytes and metadata exactly. No approximate
prediction check can override a structural or byte mismatch.

```python
from src.rewards.coalitions import reconstruct_coalitions

coalitions = reconstruct_coalitions(
    evidence_root=output,
    identity=identity,
    registry=registry,
    round_id=2,
    expected_run_manifest_sha256=result.run_manifest.sha256,
    expected_round_manifest_sha256=result.round_manifests[1].sha256,
)
```

The frozen `CoalitionReconstruction` record contains the run identity (including
policy version and calculation scope), round, run/evidence/configuration references,
status, models, verification details, and failure reason. `policy_reference`
points to the pinned configuration file containing the complete reward policy.
Each frozen `CoalitionModel` contains its stable ID, agency tuple, immutable raw
model bytes, SHA-256, and metadata. `.metadata` returns a fresh view so callers
cannot change the stored metadata. These in-memory objects are ready for Step 6.
There is no automatic model publication or file writing.

The lower-level `build_coalition_model()` can build one requested subset from
bytes. It rejects duplicate/unknown agency IDs and canonicalizes order. It does
not establish trusted round evidence by itself: use `reconstruct_coalitions()`
for the checked eight-model result. A failed verification returns `held` with
no accepted models. Bad caller arguments, such as Round 1 or an invalid hash
format, are rejected rather than treated as valid evidence.

The API does not read training or validation CSVs, compute macro-F1, Shapley,
Gini, or rewards, call a live training wrapper, or change stopping/selection.
Synthetic integration tests run Step 3 first, then check Round 2 and Round 3.
They compare full-coalition bytes, tree structures, metadata, and exact validation
predictions against the saved ordinary V7 outputs. Empty-coalition predictions
also match exactly. Other subset models load and predict successfully. Predictions
in these tests check model compatibility only; they are not contribution scores.

The format limits are those of Step 3: XGBoost 3.1.3 JSON `gbtree`, three-class
`multi:softprob`, complete class tree groups, and compatible feature/base-score
metadata. Other formats are rejected or held, not silently converted. Hash pins
must still come from a trusted controller; hashes do not prove honest training.
No full real-data replay has been performed in this step.

```powershell
.\.venv\Scripts\python.exe -m unittest discover -s tests -p "test_reward_coalitions.py" -v
.\.venv\Scripts\python.exe -m ruff check src/rewards/coalitions.py tests/test_reward_coalitions.py
.\.venv\Scripts\python.exe -m ruff format --check src/rewards/coalitions.py tests/test_reward_coalitions.py
```

## Step 6: frozen human-validation Macro-F1

`src/rewards/evaluation.py` adds a separate reward evaluator. It does not use
Rizemind's loss-based contribution scorer or change historical V7 reporting.

```python
from src.rewards.evaluation import evaluate_coalitions

evaluation = evaluate_coalitions(
    coalitions=coalitions,
    evidence_root=output,
    bundle_root=frozen_bundle,
    registry=registry,
)
report = evaluation.to_dict()  # JSON-ready; no files are written automatically
```

The evaluator rechecks the Step 5 evidence and models against the supplied
trusted manifest references. It loads only the pinned bundle manifest,
`shared_human_validation.csv`, `feature_schema.json`, and `preprocessor.joblib`.
It does not instantiate the full `Bundle`, which would also hash training files.
It reuses `Bundle.matrix()` and `human_only()` for the existing transform and
human-validation conventions. The saved preprocessor is loaded from verified
bytes and only transformed; no fit/refit is performed. Serialized preprocessors
must still come from a trusted controller: a matching hash is not a sandbox for
untrusted Python objects.

Checks cover the human/split/CADT flags, complete labels in 0/1/2, duplicate
columns, project-group identifiers, feature order, transformed feature count,
finite transformed values, model metadata, and frozen input hashes. Labels are
checked before V7's integer conversion, so a fractional label cannot be silently
truncated. One validation matrix and one label array are used for all eight
models and the post-round compatibility check. The result saves a fingerprint
of the validation hash, ordered project groups, and labels.

Supported predictions are three-class `multi:softprob` probabilities with shape
`N x 3` or flattened length `3N`. Values must be finite, within 0–1, and each row
must sum to one within floating-point tolerance. Decoding uses argmax in class
order 0, 1, 2; an exact tie chooses the first class, as in V7. Class-label vectors,
binary outputs, margins, and other shapes are rejected instead of guessed.

### Exact metric and utility

For every coalition, the evaluator counts an integer 3-by-3 confusion matrix.
Rows are true classes; columns are predicted classes. For each class:

`F1 = 2 * correct / (true-class count + predicted-class count)`

If that denominator is zero, its F1 is zero. The three class F1 values are
averaged using `Fraction`. Each result is checked against:

```python
f1_score(y_true, y_pred, labels=[0, 1, 2], average="macro", zero_division=0)
```

Utility is the coalition's exact Macro-F1 minus the empty coalition's exact
Macro-F1. The empty utility is exactly zero. Positive, zero, and negative
utilities are preserved without clipping, thresholds, or score rounding.
These are coalition utilities, not individual Shapley values.

The frozen `CoalitionEvaluation` record holds the run/round/policy identity,
evidence and validation/preprocessing/schema references, metric settings,
baseline, eight `CoalitionScore` records, sample count/fingerprint, status,
verification details, and hold reason. Each score holds its model hash,
confusion counts, exact Macro-F1, and exact utility. `to_dict()` exports fractions
as numerator/denominator pairs so JSON reporting need not lose precision.

Input coalition order does not change the result. Step 5's reconstruction record
now accepts the same eight unique models in any order; reconstruction and
evaluation outputs still use canonical order. No agency append order or model
construction behavior changed.

### Compatibility and failure handling

The full coalition's probability array must match both the saved post-round
model's predictions on this same matrix and Step 3's saved validation predictions
exactly. A mismatch holds the entire evaluation. There is no partial finalized
utility set if a model, input, metric check, or prediction fails. Keyboard
interruption also returns a held result. Round 1 remains excluded.

Historical V7 uses sklearn Macro-F1 without an explicit class list. If a class
is absent from both true and predicted labels, that historical average can
differ from the reward average. For example, perfect predictions containing only
class 0 have historical Macro-F1 1.0 but fixed-three-class Macro-F1 1/3. The new
record keeps the historical reported full-model score and an agreement/difference
note; that historical value is never substituted into reward utilities.

Tests use genuine Step 3 synthetic evidence and Step 5 models for Rounds 2 and 3.
They also test exact arithmetic, missing classes, small signed differences,
tampered validation/prediction files, feature incompatibility, interruptions,
read-only behavior, and forbidden training/network/blockchain calls. No real-data
replay or locked final-test evaluation has been run. This step creates no ledger,
Shapley scores, Gini, payments, balances, or settlement approvals.

```powershell
.\.venv\Scripts\python.exe -m unittest discover -s tests -p "test_reward_evaluation.py" -v
.\.venv\Scripts\python.exe -m ruff check src/rewards/evaluation.py src/rewards/coalitions.py tests/test_reward_evaluation.py
.\.venv\Scripts\python.exe -m ruff format --check src/rewards/evaluation.py src/rewards/coalitions.py tests/test_reward_evaluation.py
```

## Step 6.5: reusable reward framework

There are now two layers. `framework.py`, `metrics.py`, and the existing exact
rounding functions provide general records and mathematics. `adapters/v7.py`
connects those records to the existing V7 reward modules. V7 remains the first
real supported integration. A separate synthetic label-vector adapter exists
only in tests; it is not a claim of support for another production FL algorithm.

### Inspection and boundary decisions

| Existing module | Reusable part | V7-specific part and decision |
|---|---|---|
| `schema.py` | Run identity, status enums, hash/precision/type checks | Agency, allocation, accumulated and settlement records retain their original three-agency validation as legacy V7 records. New dynamic records live in `framework.py`. |
| `policy.py` | Agreed Version 1 allocation rules | Existing JSON binds V7 agencies/classes; its parser stays strict. `FrameworkPolicy` expresses the same allocation rules without names or class count. |
| `registry.py` | Identity/eligibility separation and duplicate-checking rules | Original agency/partition mapping remains strict. Generic registries and full-snapshot participation checks are separate typed records. |
| `runner.py` | Offline capture pattern | Original client training, stopping and model selection are V7 integration work; no generic training algorithm is invented. |
| `evidence.py` | Hash/reference verification pattern | Bundle paths, model JSON metadata and three-update acceptance remain V7 verification code. |
| `rounding.py` | Conversion, rotating tie order and weighted largest remainder already support arbitrary IDs/counts | No rewrite needed. |
| `allocation.py` | Equal-payment mathematics uses shared exact rounding | Legacy V7 evidence and result format remain compatible; `allocate_initial_round()` supplies the dynamic engine API. |
| `coalitions.py` | Selected-participant concept | JSON tree append, base scores, tree IDs and V7 order remain behind the V7 adapter; generic enumeration is separate. |
| `evaluation.py` | Exact confusion-count Macro-F1 now delegates to `metrics.py` | Validation loading, softprob decoding and historical-score comparison remain V7-specific. |

No saved V7 evidence has been renamed, rewritten, or reinterpreted. Existing
APIs still work. The new request contract declares `schema_version=framework_v1`;
unknown versions are rejected. It is not a database or a migration of old files.
Future persistent formats will need their own explicit serialization/versioning.

### General records and APIs

- `ParticipantRegistry` binds stable participant IDs and optional client IDs to
  one run. Client IDs may be strings, integers, or absent. Display names do not
  set identity or priority. Duplicate IDs, identity labels, or client slots fail.
- `Participation` separates registered identity, controller-observed simulated
  identity evidence, update acceptance, basic eligibility, and bonus eligibility.
  `check_participation()` requires a complete snapshot of all registered slots.
  Identical retries collapse; conflicting retries, unknown IDs, wrong contexts,
  missing evidence, and rejected required updates fail closed. These functions
  do not authenticate real organizations or wallets. Externally verified claims
  remain unsupported until a real verification adapter is implemented.
- `RoundRequest` carries the identity, registry, round, policy, adapter ID, and
  trusted run/round references. `VerifiedRound` is an adapter result, not a way
  to replace actual file checking with a Boolean flag.
- `allocate_initial_round()` verifies the round through its adapter, then makes
  equal unpaid basic allocations using existing largest remainders. It supports
  zero/one/many registered or eligible participants, explicit exclusions, small
  budgets, and configurable precision. No eligible participants retains the full
  budget; missing evidence produces a held result, including with zero budget.
  Returned amounts are validated against eligibility and exact rounding again.
- `enumerate_coalitions()` works for arbitrary stable IDs, sorted canonically.
  JSON-array identifiers avoid ambiguous names such as `a+b`. Empty and full
  groups are explicit. Ten participants produce 1,024 groups. Enumeration does
  not combine any models.
- `CoalitionArtifact` holds immutable opaque model bytes, their format name,
  source participant tuple, and SHA-256. Only an adapter knows how to build or
  decode those bytes. `reconstruct_round()` checks the complete participant set
  and returns canonical groups; it contains no XGBoost aggregation.
- `UtilitySet` holds verified round context, evaluation specification, frozen
  validation/preprocessing references, sample fingerprint, model references,
  exact confusion counts, metric values and signed utilities for every group.
  Missing groups, wrong population, inconsistent counts or utilities are rejected.
  Step 7 can consume this record without knowing the FL algorithm.

Model references produced for in-memory artifacts are logical content-hash
references, not claims that new model files were written. The actual source V7
models and manifests are separately verified by the adapter. No new storage
or duplicate-entitlement database is created in this checkpoint.

### Adapter responsibilities

The explicit `FLAdapter` protocol has three operations:

1. `verify_round`: verify completion, input hashes, policy, identity, run and round.
2. `reconstruct_round`: use that algorithm's valid aggregation to produce models.
3. `evaluate_round`: use one approved frozen validation set and preprocessing to
   produce a complete `UtilitySet` under the declared supported metric.

Providers are trusted local integration code. The engine checks records and
bindings, but cannot prove an adapter is honest or detect a malicious provider
that fabricates all its source evidence. Adapters must not train, change source
models, refit preprocessing, access locked final-test data, or submit payments.
Missing evidence must raise a clear validation error; the allocation API returns
held amounts, while reconstruction/evaluation APIs propagate that error and
return no partial accepted result. There is no automatic adapter discovery or
fallback to a different algorithm.

`V7Adapter` reuses the tested legacy verification, coalition reconstruction and
evaluation APIs. It still requires Calyx/0, BeZero/1 and Sylvera/2, preserves
their append order, requires all three accepted updates, and supports only the
original frozen three-class specification. It does not call live round closure.
Its generic coalition tuple order is sorted by stable ID; that does not change
the V7 order used inside each model's tree aggregation.

Example for a completed V7 round:

```python
from src.rewards.adapters.v7 import V7Adapter, participant_registry
from src.rewards.framework import FrameworkPolicy, RoundRequest, evaluate_round
from src.rewards.metrics import EvaluationSpec

adapter = V7Adapter(output, frozen_bundle, registry)
request = RoundRequest(
    identity=identity,
    round_id=2,
    registry=participant_registry(identity, registry),
    policy=FrameworkPolicy(),
    adapter_id=adapter.adapter_id,
    run_reference=result.run_manifest,
    evidence_reference=result.round_manifests[1],
)
utilities = evaluate_round(adapter, request, EvaluationSpec("macro_f1", (0, 1, 2)))
```

The references come from the trusted Step 3 controller, not from an unverified
participant. With a different approved precision, pass the same configured
precision to both the V7 policy and `FrameworkPolicy`.

### Evaluation and resource limits

`EvaluationSpec` supports implemented Macro-F1 for declared distinct integer
classes, including two, three, five, and noncontiguous classes. Zero division is
fixed at zero. Generic mathematics does not decode model predictions or open
datasets. The V7 evaluator delegates to it using the unchanged `(0,1,2)` spec.

Macro-F1 must be maximized. `directed_utility()` also supports exact subtraction
in the opposite direction for future lower-is-better metric integrations, but
no regression metric is implemented. Unknown metric names and a minimizing
Macro-F1 specification fail explicitly.

`ExactLimits` defaults to at most 12 participants and 4,096 coalitions. Limits
are checked before model reconstruction/evaluation. They are configurable
resource ceilings, not a promise that every allowed job will be cheap. Exact
enumeration remains exponential. `ApproximationSettings` is a separate,
disabled/unconfigured placeholder. No sampling, uncertainty estimate, Shapley
formula, or automatic exact-to-approximate fallback is implemented.

Version 1 allocation rules are unchanged: full equal basic pay in Round 1;
later basic fraction 0.20 + 0.20 times normalized Contribution Gini; valid
nonpositive contributors keep basic pay but no bonus; no-positive fallback is
20% basic and 80% retained with unavailable Gini. No threshold or automatic
penalty/ban is added. Future Gini must use the basic-eligible population including
zeros, explicitly handling N=0 (unavailable) and N=1 (zero when positive;
all-zero input unavailable). That Gini implementation remains later work.

### Verification and remaining roadmap

New tests cover N=0/1/2/3/4/5/10, duplicates, identity limitations, exact budgets,
excluded participants, deterministic order, bounded enumeration, class counts,
metric direction, and exact signed utilities. The non-V7 label-vector fixture
tests the same provider contract with four participants and five classes. It
does not demonstrate a new real FL training algorithm or validate another dataset.
V7 adapter tests compare Round 1 payments and Round 2/3 model bytes and exact
utilities to the original APIs, and guard forbidden calls and source mutation.

```powershell
.\.venv\Scripts\python.exe -m unittest discover -s tests -p "test_reward*.py" -v
.\.venv\Scripts\python.exe -m unittest tests.test_early_stop_server tests.test_central_validation_selection tests.test_v7_comparison.TrainingInvariantTests -v
.\.venv\Scripts\python.exe -m ruff check src/rewards/framework.py src/rewards/metrics.py src/rewards/adapters src/rewards/evaluation.py tests/test_reward_framework.py
.\.venv\Scripts\python.exe -m ruff format --check src/rewards/framework.py src/rewards/metrics.py src/rewards/adapters src/rewards/evaluation.py tests/test_reward_framework.py
```

Steps 1–6 keep their V7 compatibility entry points. Step 6.5 adds the generic
contract without changing their saved formats. The next step is **Step 7:
General N-Participant Signed Shapley Contribution Calculation**, consuming a
complete `UtilitySet` under explicit exact resource limits. Step 8 will implement
generic Gini and adaptive allocation. Steps 9–18 will use the dynamic registry
for ledger, unpaid totals, completion/settlement checks, fairness, attack studies,
comparisons and reporting. These are future implementations; the old V7-only
accumulated/settlement schemas are not claimed to be generic implementations.
The five fairness areas remain Reward Gini, alignment, equal treatment, stability,
and manipulation tests. No Jain index, ledger, accumulation, settlement approval,
real payment, or full real-data campaign was added here.

## Step 7: general exact signed Shapley contributions

`src/rewards/shapley.py` consumes the general `UtilitySet`, not XGBoost models,
agency names, partitions, or datasets. The source game includes every registered
accepted participant, including participants who are not eligible for payments.
No source utility is changed and no model evaluation is performed here.

```python
from src.rewards.shapley import calculate_shapley, utility_set_sha256

# Obtain and retain this pin when receiving the trusted evaluator output.
game_hash = utility_set_sha256(utilities)
attribution = calculate_shapley(
    utilities,
    expected_request=request,
    expected_utility_sha256=game_hash,
)
report = attribution.to_dict()
```

The expected request comes from the trusted controller. It binds the experiment,
run, round, scope, registry, policy, adapter, and trusted run/round references.
The utility hash additionally pins the evaluation specification, validation and
preprocessing references, sample fingerprint, completion and policy references,
all model references, confusion counts, metrics, utilities, and participation
decisions. Computing a new hash from an untrusted replacement does not establish
trust. This pure function cannot re-authenticate source files or dishonest
adapters; those remain responsibilities of Steps 3–6 and the trusted controller.

### Calculation and checks

For each participant, consider every group that does not contain that participant.
Measure the change in utility when that participant joins the group. Take a
weighted average of these changes. The weights account for the different group
sizes, so a group size that has many possible groups does not dominate simply
because there are more combinations.

The exact weight for a group of size k is:

`1 / (N * choose(N - 1, k))`

This equals `k! * (N-k-1)! / N!`. The implementation caches these N weights and
uses the coalition formula, not an N! permutation loop. Every value is a
`Fraction`; no float conversion, intermediate rounding, epsilon, or negative
clipping is used in attribution.

Before calculation, nested records and the complete canonical `2^N` game are
checked again. Missing/duplicate/unknown groups, wrong context, changed hashes,
invalid exact values, absent identity/update evidence, and nonzero empty utility
produce a `held` result with no finalized contributions. A resource-limit hold
also returns no contributions. Invalid caller settings, such as a malformed
trusted hash, raise `RewardValidationError`.

The sum of signed contributions must equal the full utility minus the empty
utility **exactly**. Since the empty utility is zero, the sum must equal the full
utility. An efficiency failure holds the entire result. A negative full utility
is valid and does not by itself cause a hold or a penalty.

Round 1 is held as not applicable. Zero participants is explicitly held: no
completed attribution game is claimed. One participant gets the full-minus-empty
utility through the same general formula.

### Signed attribution and bonus preparation are separate

Each frozen `ParticipantContribution` records the original signed value,
`positive_score=max(signed_value, 0)`, basic eligibility, bonus permission,
resolved bonus eligibility, payable bonus score, and a reason. The payable
score is positive only when the signed value is positive and the participant
is basic-eligible and allowed a bonus. Ineligible participants keep their signed
attribution; they are not removed from the game or assigned invented zero values.

The general `Participation` record now has an optional `bonus_allowed=True`
field. This separates an explicit permission restriction from the existing
`bonus_eligible=False` while scoring is pending. The Shapley result resolves
eligibility without mutating source participation. An explicit false permission
must come from the trusted participation provider; it is never inferred from
one or repeated negative scores. V7 continues to use the default permission.
Legacy V7 evidence and its record format remain unchanged. General in-memory
constructors remain compatible; fingerprints generated by the new Shapley
helper include this field, so pins must be retained for the exact supplied record.

Actual additive synthetic reference test:

| Coalition | Utility |
|---|---:|
| Empty | 0.00 |
| A | +0.08 |
| B | +0.01 |
| C | -0.02 |
| A+B | +0.09 |
| A+C | +0.06 |
| B+C | -0.01 |
| A+B+C | +0.07 |

The calculator returns A=+0.08, B=+0.01, C=-0.02 exactly. With all participants
basic-eligible and bonus-allowed, bonus scores are 0.08, 0.01, 0.00. The signed
sum is 0.07; the positive-score sum is 0.09. These sums measure different things.
A negative score describes measured harm under this utility, not proof of cheating.
These are synthetic test values, not research results or reward amounts.

### Output, resources, and limitations

`ShapleyResult` records the expected request, canonical participant IDs, method
`exact`, applied limits, source utility hash, per-participant contributions,
signed sum, full utility, efficiency result, status, and hold reason. A complete
result retains the original immutable `UtilitySet`, including every model,
policy, validation, and evaluation reference. `to_dict()` exports exact values
as numerator/denominator pairs using result format `shapley_v1`; no output files
or permanent ledger entries are written automatically.

The evaluator's approved limits remain the ceiling. A call can tighten those
limits but cannot silently expand them. Defaults remain N<=12 and at most 4,096
coalitions. Approximation remains disabled. The tests exercise 1/2/3/4/5/10
participants. Ten participants require 1,024 utilities and 5,120 marginal terms;
twelve require 4,096 utilities and 24,576 terms. These are counts, not claims
that a larger real FL evaluation will be cheap.

Attribution uses O(N * 2^N) exact arithmetic terms. Python subset-key operations
add set-construction/hash overhead; large fraction denominators also increase
arithmetic cost. Game validation, hashing, and reports grow with the full source
game and its confusion counts. Model evaluation is usually a separate major
cost, and is not rerun by this calculator. No exact-to-approximate fallback or
uncertainty estimate has been implemented.

Tests cover additive and interaction games, symmetry, dummy participants,
additivity, signed/tiny/zero values, efficiency, eligibility, malformed games,
resource holds, reproducibility, immutable inputs, and lossless export. Genuine
V7 synthetic Round 2/3 utility records are checked against an independent small-N
permutation oracle in tests only. No real-data campaign is run here.

```powershell
.\.venv\Scripts\python.exe -m unittest discover -s tests -p "test_reward_shapley.py" -v
.\.venv\Scripts\python.exe -m unittest discover -s tests -p "test_reward*.py" -v
.\.venv\Scripts\python.exe -m ruff check src/rewards/shapley.py src/rewards/framework.py tests/test_reward_shapley.py
.\.venv\Scripts\python.exe -m ruff format --check src/rewards/shapley.py src/rewards/framework.py tests/test_reward_shapley.py
```

Step 8 will calculate general Contribution Gini and adaptive allocation from
these checked signed contributions and eligible nonnegative bonus scores.
No Gini, reward amount, ledger, accumulation, settlement, or transfer is computed
in Step 7. The Round 1 equal-payment code is unchanged.

## Step 8: general Contribution Gini and adaptive unpaid allocation

`gini.py` and the new `allocate_adaptive()` API in `allocation.py` calculate
virtual allocations for completed adaptive rounds. The existing Round 1 function
and its policy are unchanged. These functions use general Step 7 records; they
do not load models, datasets, or V7 runtime objects.

```python
from src.rewards.allocation import allocate_adaptive, shapley_result_sha256

# Retain the hash at the trusted Step 7 output boundary.
attribution_hash = shapley_result_sha256(attribution)
allocation = allocate_adaptive(
    attribution,
    expected_request=request,
    expected_attribution_sha256=attribution_hash,
    budget_units=10000,
    # Optional complete reference order; otherwise use the round-dependent rule.
    reference_tie_order=request.registry.ids,
)
report = allocation.to_dict()
```

All finalized amounts are integer smallest units. Precision comes from the
pinned request policy; 10000 units means 100.00 at precision 0.01. Configurable
precision is supported by the existing framework and conversion functions.
The optional reference order is an explicit override; default order still sorts
stable IDs and rotates by round. Display names and submission order do not
determine payment priority.

### Contribution Gini population and formula

The population contains every **basic-payment-eligible** participant, including
those with a zero payable bonus score. Accepted but payment-ineligible participants
remain in the source Shapley game, but are excluded from this Gini population.
Explicitly bonus-denied basic-eligible participants remain in it with score zero.

The standard Gini measures differences between these nonnegative payable scores:

`G = sum(abs(q_i-q_j) for every pair) / (2 * N * sum(q))`

For N>1 and positive total score, normalized Gini is `N/(N-1) * G`. It ranges
from zero (equal scores) to one (one participant has all the positive score).
The implementation uses the equivalent sorted formula in O(N log N) and exact
`Fraction` arithmetic; tests compare it to the pairwise formula.

- No eligible participants: both Gini values are unavailable; retain the budget.
- One eligible participant with a positive score: both values use zero, with an
  explicit single-participant convention reason. This is not a meaningful
  comparison of inequality between multiple people.
- Zero total payable score: both values are unavailable, including for N=1.
  This is different from equal positive contributions.

The standalone `contribution_gini()` accepts exact Fraction scores or integers
(converted losslessly), rejects negatives/floats/Decimal/missing values and
duplicate IDs, and grants no eligibility by itself. Allocation selects the
population only from verified Step 7 contributions. Signed values are never
fed into ordinary Gini or overwritten.

### Budget calculation and exact rounding

For positive payable scores:

`alpha = 1/5 + (1/5 * normalized_contribution_gini)`

The exact basic fraction is between 20% and 40%; the bonus fraction is its
complement. Reward Gini is not used or calculated here.

1. Calculate exact basic and bonus pool sizes as Fractions of smallest units.
2. Apportion the two pools to integer units with the existing largest-remainder
   utility. An exact pool-remainder tie favours `basic` before `bonus`.
3. Split the integer basic pool equally among basic-eligible participants using
   the recorded participant tie order.
4. Split the integer bonus pool using verified payable scores as weights.
5. Check that participant amounts plus retained budget exactly equal the budget.

For bonus remainder ties, rotate the eligible basic tie order by
`basic_pool_units % eligible_count` before applying the same largest-remainder
utility. This passes equal-score bonus ties beyond those who received extra
basic units. Both actual orders are saved. For example, equal three-participant
scores at budget 10000 produce 3334/3333/3333, rather than giving the same two
participants an extra unit from both pools. This is deterministic pool and
participant apportionment, not a second rounding algorithm or random choice.

Small budgets can make effective rounded percentages differ from the exact
fractions, or give an eligible participant zero units. Exact fractions, exact
pool sizes, actual integer pool sizes, pool order, and both participant orders
remain recorded so that this is visible and reproducible.

### Fallbacks, holds, and resolved eligibility

If the eligible payable-score total is zero, allocate 20% as equal basic payments,
no bonuses, and retain 80%. The `basic` and `retained` pools use largest remainders
with basic-first exact pool ties. Gini remains unavailable. If signed positives
exist but all belong to ineligible or bonus-denied participants, the same fallback
applies with a separate reason. No eligible participants retains 100%.

A complete Step 7 result is required even for zero budgets and no-eligible cases.
Raw utility sets, held/missing contributions, unresolved eligibility, changed
hashes, wrong run/round/scope/policy, and incompatible limits hold allocation.
The calculator does not silently supply zero contributions. Round 1 requests
are held as not applicable. An empty registered attribution game is already held
by Step 7; an eligible population of zero here means a completed nonempty game
whose accepted participants are payment-ineligible. This distinction preserves
V7's requirement for three accepted updates.

`bonus_allowed=False` is an explicit source permission restriction. A complete
Step 7 `bonus_eligible=False` is a resolved zero/negative/ineligible outcome.
Pending/unknown decisions are not valid complete contributions and cause a hold.
The pending source participation flag is not treated as a resolved veto; Step 7's
checked per-participant decision is required. No new automatic penalty is added.

### Records and examples

The immutable `AdaptiveAllocation` contains its request/context, trusted Shapley
hash, source attribution and all source provenance, allocation ID, budget,
Contribution Gini, exact basic fraction and three exact pools, integer pool sizes,
participant payments, rounding orders, method, reason, status, transfer status,
and reconciliation result. Each immutable `ParticipantPayment` preserves the
signed contribution, basic/bonus eligibility, payable bonus score and share,
basic units, bonus units, and derived `total_units`. Precision is available from
the policy-backed `.precision` property. `to_dict()` retains exact fractions as
numerator/denominator pairs. No result files are written automatically.

Held records have no finalized payments, pool amounts, retained budget, Gini,
or accepted source attribution. Complete records are `finalized_unpaid` with
transfer status `not_submitted`; simulation/comparison scopes do not become real
token entitlements. Allocation IDs include request, trusted attribution hash,
budget, declared tie order and rounding-rule version. Durable duplicate-round
protection remains Step 9 work.

Actual synthetic reference results at budget 10000, reference participant order:

| Signed scores / ratio | Normalized Gini | Basic fraction | Integer basic / bonus | Final participant units | Retained |
|---|---|---|---|---|---|
| Positive ratio 8:1:1 | 7/10 | 17/50 | 3400 / 6600 | 6414, 1793, 1793 | 0 |
| +0.08, +0.01, -0.02 | 8/9 | 17/45 | 3778 / 6222 | 6791, 1950, 1259 | 0 |
| -0.02, -0.01, 0 | unavailable | 1/5 fallback | 2000 / 0 | 667, 667, 666 | 8000 |
| +0.001, +0.002, +0.003, +0.004, +0.005 | 1/3 | 4/15 | 2667 / 7333 | 1023, 1512, 2000, 2488, 2977 | 0 |

The 8:1:1 allocation test uses genuine bounded synthetic utilities with signed
scores 0.08/0.01/0.01; a separate Gini test directly verifies integer [8,1,1].
Those ratios are identical. Five equal positive contributors each receive 2000.
The negative signed score remains -0.02, while its participant gets basic only.
These are synthetic tests, not research results or transferred tokens.

The tests cover N=1/2/3/4/5/10, arbitrary IDs, different class sets, zero/negative
scores, explicit exclusions, unresolved eligibility, budget extremes, exact pool
ties, tampered results, reproducibility and read-only behavior. Genuine synthetic
V7 Round 2/3 tests run Step 3 evidence through coalitions, utilities, Shapley and
adaptive allocation, with training/network/blockchain calls guarded during the
reward path. The same general math handles five-participant non-V7 games.

Known policy weaknesses remain: valid nonproductive participants may earn basic
payments, and tiny positive contributions can obtain the same rewards as larger
contributions with the same ratios. A negative full-game improvement can still
contain positive individual scores and distribute bonuses. These are recorded
behaviors for later manipulation studies, not guarantees of economic fairness.

```powershell
.\.venv\Scripts\python.exe -m unittest discover -s tests -p "test_reward_gini.py" -v
.\.venv\Scripts\python.exe -m unittest discover -s tests -p "test_reward_adaptive.py" -v
.\.venv\Scripts\python.exe -m unittest discover -s tests -p "test_reward_fallback.py" -v
.\.venv\Scripts\python.exe -m unittest discover -s tests -p "test_reward*.py" -v
.\.venv\Scripts\python.exe -m unittest tests.test_early_stop_server tests.test_central_validation_selection tests.test_v7_comparison.TrainingInvariantTests -v
.\.venv\Scripts\python.exe -m ruff check src/rewards/gini.py src/rewards/allocation.py tests/test_reward_gini.py tests/test_reward_adaptive.py tests/test_reward_fallback.py
.\.venv\Scripts\python.exe -m ruff format --check src/rewards/gini.py src/rewards/allocation.py tests/test_reward_gini.py tests/test_reward_adaptive.py tests/test_reward_fallback.py
```

Step 9 will add durable SQLite storage for unpaid round allocations. No ledger,
accumulated balances, settlement approval, transactions, or real-data campaign
is implemented or executed in Step 8.

## Step 9: durable offline SQLite storage

`src/rewards/storage.py` adds `RewardLedger`. It saves the existing immutable
Round 1 and adaptive allocation records without changing their calculations.
It uses Python's standard `sqlite3`; no extra database package is needed.
All records remain offline, virtual and unpaid. `finalized_unpaid` means a
finished calculation, not an authorized token entitlement.

The database has seven tables:

- `policies` saves the exact frozen policy, its hash, scope and precision.
- `runs` binds experiment, attempt, seed, scope, policy, registry, adapter and
  controller configuration reference. Another attempt stays separate.
- `participants` stores stable IDs, identity labels and optional client IDs.
  Names are for display. Clients may use strings, integers, or no client ID.
- `round_evidence` stores the original evidence, completion, policy and Shapley
  references. It does not store private training records or model contents.
- `allocations` stores the complete original typed allocation and its content
  hash, method, integer budget, allocated amount and retained amount.
- `allocation_lines` stores every registered participant, including zero-paid
  participants, with eligibility, signed scores, bonus scores and payment parts.
- `audit_events` records holds, retries, conflicts, invalid input and integrity
  failures. An audit event never creates payment lines.

The original record contains exact Gini values, pool calculations, eligibility
evidence, score references, exclusions and rounding orders. Reads rebuild the
same record type and check it against the separate database rows. Round 1's
Shapley and Gini remain unavailable. Fallback rounds retain their reason,
unavailable Gini and retained budget.

### Safe writes and retries

`register_run(request)` can freeze the run before saving any round. Otherwise,
the first successful save freezes it in the same transaction as the allocation.
The controller must supply an approved request; storage does not authenticate
the controller or recheck source files. The adapters remain responsible for
verifying source evidence before reward calculation.

`save_allocation(result)` starts an immediate write transaction. It saves the
policy/run references, round evidence, header and all participant lines, checks
the totals, and commits together. Failure rolls everything back. SQL foreign
keys, uniqueness constraints and finalization triggers also enforce these rules.
Finalized rows cannot be updated or deleted through the normal schema.

Each experiment/run/scope has at most one finalized allocation per round:

- An identical retry returns the saved record and adds only an audit event.
- Different amounts, evidence, eligibility or attribution cause an error.
- A changed policy, registry, seed, adapter or configuration cannot overwrite
  the frozen run or create another allocation for its work.
- A held result creates only an audit event and returns `None`.

Simulation and comparison have separate scope-bound run keys. Comparison
listing requires `include_comparison=True`. Every allocation has SQL-enforced
`payable=0`; authorized-entitlement scope is rejected by record validation and
database constraints. Alternative policies need separate comparison attempts;
the ledger does not implement the later comparison engine.

### Exact values and use

Money uses SQLite signed 64-bit `INTEGER` smallest units, never `REAL`.
Values above 9,223,372,036,854,775,807 units are rejected before insertion.
Fractions use canonical numerator/denominator strings, such as `['1','3']`.
Decimals, enums, tuples and supported immutable records have explicit type
tags. Floating-point values, unknown tags, duplicate JSON keys and unsupported
codec versions are rejected. The typed codec preserves existing record formats;
it does not change older evidence manifests.

```python
from pathlib import Path
from src.rewards.storage import RewardLedger

with RewardLedger(Path("reward_work/ledger.sqlite3")) as ledger:
    saved = ledger.save_allocation(adaptive_result)
    reloaded = ledger.get_allocation(
        adaptive_result.request.identity,
        adaptive_result.request.round_id,
        expected_content_hash=saved.content_hash,
    )
    rounds = ledger.list_allocations(adaptive_result.request.identity)
    lines = ledger.allocation_lines(adaptive_result.request.identity, 2)
```

The parent folder must already exist. For the older Step 4 V7 Round 1 record,
use `save_allocation(round1_result, request=approved_round1_request)`: that older
record does not contain the generic registry/configuration context. Storage
checks the supplied binding rather than inventing it. Generic Round 1 results
already contain their request. Its original legacy evidence reference serves as
the completion reference; no missing policy-evidence reference is invented.
The actual policy configuration is frozen in the policy table.

Use `audit_events(identity)` to inspect held rounds or conflicts.
`list_allocations` and `allocation_lines` return verified per-round records;
they do not calculate accumulated balances or create settlement records.

### Durability and limits

Schema version 1 and an application identifier are checked on opening. Unknown
versions, changed schemas, invalid foreign keys and committed incomplete writes
fail clearly. There is no automatic schema migration. The connection enables
foreign keys, WAL journaling and FULL synchronous writes. Separate writers use
database transactions, not a process-local lock. Use one ledger instance per
thread. Lock contention can time out; an identical retry is safe.

Tests cover temporary databases, another process reading committed records,
concurrent identical/conflicting writers, injected failures, integer overflow,
typed serialization and source-evidence immutability. They include 1/2/3/5/10
participants, arbitrary IDs, nonnumeric clients, and genuine synthetic V7
Round 1 and adaptive results. They do not prove recovery from every hardware
failure. Deployment still needs trusted file permissions and SQLite-aware
backup procedures, including WAL handling. Locally stored hashes and triggers
do not protect against an administrator who rewrites the database and hashes.
An independently trusted content hash can be supplied on reads. Neither a hash
nor a simulated identity proves honest training or real organization identity.

```powershell
.\.venv\Scripts\python.exe -m unittest discover -s tests -p "test_reward_storage.py" -v
.\.venv\Scripts\python.exe -m unittest discover -s tests -p "test_reward*.py" -v
.\.venv\Scripts\python.exe -m unittest tests.test_early_stop_server tests.test_central_validation_selection tests.test_v7_comparison.TrainingInvariantTests -v
.\.venv\Scripts\python.exe -m ruff check src/rewards/storage.py tests/test_reward_storage.py
.\.venv\Scripts\python.exe -m ruff format --check src/rewards/storage.py tests/test_reward_storage.py
```

Step 9 adds no accumulated balances, completion decisions, settlement records,
approval process or token execution. Step 10 below now derives totals and
contribution history from finalized round records.

## Step 10: derived unpaid totals and contribution history

`src/rewards/accumulation.py` adds `accumulate_unpaid(ledger, identity)`.
It reads the ledger again whenever totals are needed. It never increases a
stored balance and never writes an accumulated amount back to SQLite.
Finalized round records remain the source of truth.

`RewardLedger.read_run_snapshot()` reads the frozen policy, participant registry,
finalized allocations, payment lines and unresolved audit holds in one SQLite
read transaction. A concurrent writer cannot change this snapshot halfway
through the query. It reads only the selected experiment/run/scope. Existing
write methods and schema version 1 remain unchanged; no migration is needed.
The run must have been registered or have a saved finalized allocation. A hold
alone does not supply a trusted registry for an otherwise unknown run.

### What is added up

For each registered participant, including zero-paid participants, the result
contains basic-payment units, bonus units, their total, finalized round count,
and the source round IDs and allocation hashes. All amounts are integer
smallest units. Policy, registry, precision, scope, run configuration and adapter
bindings are checked. Signed fractions and attribution references stay exact.

The result verifies these equations:

- Each participant total = basic payments + bonuses.
- Total allocated = sum of participant totals.
- Included round budgets = total allocated + total retained.

Totals above the signed 64-bit limit are rejected, even if individual saved
allocations fit that limit. Retained funds are not participant rewards and are
not moved into the next round. There is no budget for an unexecuted round in
this calculation.

The three-round synthetic test reads genuine calculator results from SQLite:

| Participant | Round 1 | Round 2 | Round 3 | Accumulated |
|---|---:|---:|---:|---:|
| Calyx | 33.34 | 64.14 | 40.00 | 137.48 |
| BeZero | 33.33 | 17.93 | 30.00 | 81.26 |
| Sylvera | 33.33 | 17.93 | 30.00 | 81.26 |

The total is 300.00, with nothing retained. Round 3 uses exact synthetic signed
scores `[41936, 29032, 29032] / 1000000`. Those scores produce 40/30/30 after the
existing approved pool and participant rounding; the test does not invent or
overwrite payments. These are illustrative scores, not research results.

A separate test combines Round 1's 100.00 distribution with a Round 2 fallback:
included budget 200.00, participant rewards 120.00, retained budget 80.00.

### Missing rounds and provisional results

Only finalized-unpaid allocations count. Holds are reported with their reasons.
A hold later resolved by a finalized allocation stays in the audit table but
is not reported as an unresolved hold. Missing internal rounds are reported
separately. Neither missing nor held rounds become zero payments.

Every result has `status="provisional"`, `payable=False` and
`settlement_ready=False`. `coverage="observed_rounds_contiguous"` means there
are no gaps inside the observed range. It does not mean training finished.
`coverage="gaps"` reports missing/held rounds. A registered run without any
finalized records has `coverage="no_finalized_rounds"`; its zero sums mean no
verified allocations were included, not that participants earned nothing.

By default, the observation horizon is the highest finalized or known held
round. Unknown future rounds cannot be guessed. Supply `through_round=5` to
ask for missing rounds through Round 5. That reports coverage only; it does not
authorize budgets, assert planned rounds executed, or verify run completion.
The horizon cannot hide later rounds already known to the ledger.

### Contribution history and warnings

Each participant's `history` contains adaptive-round signed Fraction values,
positive/zero/negative classifications, payment eligibility, whether a basic or
bonus amount was actually received, and allocation/attribution/evidence references.
Round 1 payments count toward money but never enter contribution history.

History includes positive, zero and negative counts, all negative and zero
streaks, combined nonpositive streaks, current streak lengths, longest negative
and zero streaks, the most recent observed sign, and unknown adaptive rounds.
A held/missing round breaks a confirmed consecutive streak. A trailing unknown
round makes the current streak zero; the most recent observed sign remains
available with its source round and the unknown-round list.

`WarningThresholds()` has no configured cutoffs by default. Optional thresholds
can report historical streaks, including streaks that later ended. They never
change eligibility, bonus scores, finalized amounts, or participant registration.
Warnings are reporting choices, not a new penalty policy.

```python
from src.rewards.accumulation import accumulate_unpaid, WarningThresholds

result = accumulate_unpaid(
    ledger,
    run_identity,
    through_round=5,
    warning_thresholds=WarningThresholds(negative_rounds=3),
)
print(result.total_allocated_units, result.total_retained_units)
print(result.held_rounds, result.missing_round_ids)
report = result.to_dict()  # Fractions stay numerator/denominator pairs.
report_hash = result.content_sha256
```

The immutable result includes source allocation hashes, frozen policy and
registry hashes, run reference, adapter ID and precision. Its deterministic
report hash does not authenticate a dishonest producer or administrator.
Existing adapter checks and trusted ledger administration are still required.

Comparison queries require `include_comparison=True` and stay in their own
scope. They do not enter simulation totals. Authorized-entitlement scope stays
disabled. Separate experiments, attempts and seeds are never joined by a shared
participant name. A registry change within a frozen run is rejected.

The generic code imports no V7 runtime, XGBoost, dataset loader or blockchain
service. Tests cover 1/2/3/4/5/10 participants, arbitrary IDs and string clients,
read-only repeatability, restarts, duplicate imports, corruption, overflow,
concurrent append snapshots, exact tiny contributions and optional warnings.
There is also a genuine synthetic V7 evidence-to-allocation-to-accumulation test.
This is synthetic compatibility checking, not a full real-data campaign.

```powershell
.\.venv\Scripts\python.exe -m unittest discover -s tests -p "test_reward_accumulation.py" -v
.\.venv\Scripts\python.exe -m unittest discover -s tests -p "test_reward_history.py" -v
.\.venv\Scripts\python.exe -m unittest discover -s tests -p "test_reward_storage.py" -v
.\.venv\Scripts\python.exe -m unittest discover -s tests -p "test_reward*.py" -v
.\.venv\Scripts\python.exe -m unittest tests.test_early_stop_server tests.test_central_validation_selection tests.test_v7_comparison.TrainingInvariantTests -v
.\.venv\Scripts\python.exe -m ruff check src/rewards/accumulation.py src/rewards/storage.py tests/test_reward_accumulation.py tests/test_reward_history.py
.\.venv\Scripts\python.exe -m ruff format --check src/rewards/accumulation.py src/rewards/storage.py tests/test_reward_accumulation.py tests/test_reward_history.py
```

Step 10 implements no training-completion decision, failed-run payment release,
settlement draft, approval or token operation. Step 11 below now checks training
completion. A reconciled provisional total is not approval for settlement.

## Step 11: read-only training completion verification

`src/rewards/completion.py` adds `verify_completion()`. The general engine knows
about run identities, registered participants, verified rounds and unpaid reward
records. It knows nothing about XGBoost, agency names, datasets or a universal
early-stopping rule. Compatible adapters verify their own training semantics.
The first real adapter is V7. A separate hash-chained fixture adapter in tests
demonstrates other participant counts; it is not another production FL adapter.

The engine reads exactly one verified SQLite run snapshot and derives Step 10's
accumulation from that same snapshot. A small internal read-only helper in
`accumulation.py` makes this possible without changing its arithmetic or public
query behavior. SQLite schema version 1 and all write methods remain unchanged.

The adapter returns immutable `VerifiedTermination` and `CompletedRound` records.
These contain frozen configuration and terminal references, maximum rounds,
actual executed rounds, accepted participant IDs, checkpoint information and
verification details. The general engine checks their run/policy/registry/adapter
bindings and the supported one-based contiguous round sequence. Other numbering
conventions currently fail explicitly. No participant count is hardcoded.

### New terminal capture for new offline V7 runs

The Step 3 runner already saved successful `run_result.json`, selected/final
models, `history.json` and round manifests. It now also writes a separate
`terminal.json`, format `reward_terminal_v1`, after successful completion or a
caught failure/interruption. Training, aggregation, stopping and model selection
are unchanged. `OfflineRunResult.terminal_evidence` returns its reference after
success. For failed/interrupted execution, the controller can retain the new
terminal file's reference after observing the failure. A hard process kill or
storage failure may leave no terminal evidence; that remains unknown/held.

The terminal record binds the original run manifest, identity, termination
reason, committed-round list, terminal state reference and successful result
reference when present. Failure records have no invented successful result.
The mutable `run_status.json` is hash-bound by the terminal record; unsupported
later rewriting or resumption invalidates that record. No recovery procedure
is added. Existing run and round evidence formats keep their original meaning.
Old runs without this capture remain unverified; nothing manufactures a terminal
record for them or rewrites historical artifacts.

The controller must supply a trusted terminal reference. Finding a local marker
and hashing it is not independent authentication. A supplied `completed` string
or finalized rewards alone cannot establish successful completion.

### What the V7 adapter checks

The V7 adapter verifies pinned run/common/bundle/configuration references, source
provenance, its original participant slots and frozen reward policy. It reads
only approved human-validation inputs and existing preprocessing. It never fits
preprocessing, trains models or reads locked final-test records. Relevant
original V7 source hashes must match this supported local training revision;
other revisions need explicit compatibility review instead of being guessed.

For every committed round it checks the saved update slices, exact tree-append
aggregation, accepted participation and previous-to-next model continuity.
It verifies saved predictions and historical V7 validation metrics using the
existing frozen validation helper. It compares the saved history with those
per-round results. This uses the historical V7 stopping metric, not a new reward
metric or reward-policy tuning calculation.

V7's actual stopping/model-selection rule is replayed exactly:

- Monitor historical `val_f1_macro`, higher is better.
- A new best requires `score > best_score + 1e-12`.
- An improvement resets the non-improvement counter; otherwise it increases.
- Stop at the first round where the configured `minimum_cycles` is reached and
  the counter is at least `patience`.
- Select the checkpoint from the best round, which can precede the last round.

The existing offline V7 path always enables this rule. Unsupported stopping
configuration is held, not reinterpreted. Normal success requires reaching the
configured maximum. Early success requires the verified trigger before that
maximum. A trigger on the maximum round remains full completion, matching the
runner. Checkpoint bytes must match the verified selected round; final-model
bytes must match the last executed round. Their filenames alone prove nothing.

Synthetic V7 tests verify a three-round maximum-completion case, and a six-round
maximum that really stops after Round 2 while selecting Round 1. Both executed
rounds keep their allocations. They also inject a Round 2 failure/interruption
and verify that the completed Round 1 reward remains preserved.

### Training completion and reward coverage are separate

Every actual executed round needs a matching finalized-unpaid allocation with
the same evidence. Missing or held allocations are never replaced with zero.
Unexpected extra allocations, mismatched evidence or unresolved holds block
complete reward coverage. Zero-budget and valid retained-budget allocations can
still satisfy coverage. For an early stop at Round 4 of a maximum 10, only
Rounds 1–4 need allocations. Rounds 5–10 add no missing executed rounds or
retained funds. No unused future budget is added to accumulation.

`CompletionAssessment` reports training outcome, training verification, reward
coverage, missing/held/unexpected allocation rounds, terminal/configuration/
checkpoint references, accumulation and allocation hashes, stable reason codes
and explanatory messages. It preserves a failed/interrupted outcome and unpaid
totals without releasing funds. Unknown or inconsistent termination stays held.
Training may be verified while reward coverage remains incomplete.

The overall statuses are `verified_offline`, `held`, `failed` and `interrupted`.
All retain `nonpayable_scope=True`, `settlement_ready=False` and
`payment_authorized=False`. Comparison queries require explicit permission to
read that scope; they never join simulation amounts. Authorized-entitlement
scope stays disabled.

```python
from src.rewards.completion import verify_completion
from src.rewards.adapters.v7 import V7Adapter

assessment = verify_completion(
    ledger,
    run_identity,
    V7Adapter(evidence_root, frozen_bundle_root, v7_registry),
    terminal_reference=training_result.terminal_evidence,
)
print(assessment.training_completion_verified)
print(assessment.reward_coverage_verified, assessment.reason_codes)
report = assessment.to_dict()
report_hash = assessment.content_sha256
```

The caller/controller selects a trusted compatible adapter. This interface does
not authenticate arbitrary plugin code. Hashes establish consistency with
trusted references; a dishonest controller could fabricate consistent evidence
and matching hashes. The assessment states this offline simulation limitation.
Saved preprocessors also remain trusted inputs. A future settlement step must
revalidate the terminal evidence and current ledger against the assessment's
source references and accumulation hash. Completion is not permanent authority
to pay, and a later ledger change is not covered by an older snapshot.

```powershell
.\.venv\Scripts\python.exe -m unittest discover -s tests -p "test_reward_completion.py" -v
.\.venv\Scripts\python.exe -m unittest discover -s tests -p "test_reward_accumulation.py" -v
.\.venv\Scripts\python.exe -m unittest discover -s tests -p "test_reward_history.py" -v
.\.venv\Scripts\python.exe -m unittest discover -s tests -p "test_reward_storage.py" -v
.\.venv\Scripts\python.exe -m unittest discover -s tests -p "test_reward*.py" -v
.\.venv\Scripts\python.exe -m unittest tests.test_early_stop_server tests.test_central_validation_selection tests.test_v7_comparison.TrainingInvariantTests -v
.\.venv\Scripts\python.exe -m ruff check src/rewards/completion.py src/rewards/runner.py src/rewards/adapters/v7.py src/rewards/accumulation.py tests/test_reward_completion.py
.\.venv\Scripts\python.exe -m ruff format --check src/rewards/completion.py src/rewards/runner.py src/rewards/adapters/v7.py src/rewards/accumulation.py tests/test_reward_completion.py
```

Step 11 creates no settlement draft, review approval, wallet operation or
transaction. Step 12 below now derives nonpayable settlement drafts from these
verified records. No full real-data campaign is run.

## Step 12: consolidated nonpayable settlement drafts

`src/rewards/settlement.py` adds `prepare_settlement()` and
`validate_settlement_draft()`. These functions are read-only. They create no
SQLite tables, entitlement rows, balances, files, approvals, wallets or
transactions. They import no V7 adapter, model library or dataset loader.
Training evidence is still checked by the supplied compatible Step 11 adapter.

### Prepare a fresh draft

`prepare_settlement(ledger, identity, adapter, terminal_reference=...)` always
calls Step 11 completion verification again. It does not use an earlier success
flag as authority. Step 11 supplies completion and Step 10 accumulation from
one consistent SQLite snapshot. Every draft amount comes from that snapshot.
No Shapley value, Gini value, allocation or cumulative reward is calculated in
a second, competing way.

An optional `prior_assessment` is compared with the fresh assessment. A different
identity or invalid record cannot authorize a draft. A changed assessment
produces a `stale_completion_assessment` hold, even if the change fixed an older
missing allocation. The researcher can inspect that change and request a fresh
draft without supplying the outdated assessment.

Success requires verified training completion, complete reward coverage,
matching frozen policy/registry/precision and exact reconciliation. The draft
has exactly one line per registered participant, including participants with
verified zero amounts. Lines preserve basic units, bonus units, total units,
executed-round count, allocation references and the frozen registry hash.
Per-round eligibility details remain in the referenced immutable ledger records.

A final optimistic freshness check reads the current ledger again using the
existing verified snapshot and accumulation helpers. Its hash must match the
snapshot used for the draft. This second read is only a fence: it never supplies
different amounts for individual lines. A concurrent change produces a hold
instead of a draft assembled from mixed states.

This is a point-in-time review artifact, not a lock over the filesystem or a
permanent guarantee about future database state. Evidence is rechecked by the
adapter during fresh completion verification. Step 13 must check the current
evidence and ledger again before accepting any offline review decision.

### Exact amounts and retained funds

All money remains integer smallest units, bounded by the supported signed
64-bit range. The reward precision comes from the frozen policy. The unit label
`virtual_reward_units` identifies this offline study, not a token or currency
conversion. Negative/inexact amounts, unsupported precision, overflow, missing
or duplicate lines, and inconsistent totals are rejected or held.

The draft checks:

- Each participant total equals that participant's basic plus bonus amounts.
- All participant totals equal the included ledger allocations.
- Included round budgets equal participant allocations plus retained funds.

The synthetic three-round test reads actual finalized calculator records from
SQLite and obtains:

| Participant | Round 1 | Round 2 | Round 3 | Draft amount |
|---|---:|---:|---:|---:|
| Calyx | 33.34 | 64.14 | 40.00 | 137.48 |
| BeZero | 33.33 | 17.93 | 30.00 | 81.26 |
| Sylvera | 33.33 | 17.93 | 30.00 | 81.26 |

The consolidated total is 300.00. No per-round final-settlement line is added.
A separate fallback test has 200.00 of included budgets, 120.00 in participant
lines and 80.00 retained. Retained funds are never added to a participant or
carried into another run.

Valid early stopping includes every verified executed round, even if an earlier
checkpoint was selected. Planned but unexecuted rounds add no amounts or missing
allocations. Genuine synthetic V7 tests stop after Round 2 of a maximum 6,
select Round 1, and keep allocations for both executed rounds.

### Records, statuses and source identity

`SettlementLine` and `SettlementDraft` are immutable validated records.
`SettlementPreparation` contains either a successful draft and its fresh
completion assessment, or a hold/rejection with reasons and no draft lines.
A successful result has `status="draft_nonpayable"` and
`ready_for_offline_review=True`. It always has `payable=False`,
`payment_authorized=False` and `entitlement_created=False`.
Review readiness is not approval.

The draft binds experiment/run/seed/policy/scope, frozen policy and registry
hashes, adapter ID/version, original configuration and terminal references,
selected checkpoint, executed rounds, round evidence, finalized allocation
hashes, precision and all amounts. `ledger_snapshot_sha256` uses Step 10's
existing accumulation content identity. `completion_sha256` binds the complete
fresh Step 11 assessment. These are content identifiers; the functions do not
pretend to have written report files with those names.

`to_dict()` returns an exact JSON-shaped body. `to_json()` produces canonical
JSON, and `content_sha256` identifies that body. There are no timestamps or
random draft IDs. Identical verified inputs produce identical bodies and hashes.
Retry audit events that do not change the verified monetary sources do not
increase draft totals or create another entitlement.

Only simulation records from the selected frozen run policy can produce a
draft in this version. Comparison-scope requests are explicitly rejected.
Authorized-entitlement scope remains disabled. Attempts, experiments and scopes
are never joined by participant ID or a shared seed.

### Validate supplied drafts against current sources

`validate_settlement_draft()` accepts a typed draft, its dictionary body, or
strict JSON. It first prepares a fresh verified draft, then compares the actual
supplied contents with that draft. It does not accept a caller's hash as proof.
Modified amounts, participant IDs, policy/registry/scope bindings, retained
amounts, source references or unknown fields fail validation, even when someone
recomputes their own hash. Duplicate JSON keys, floats, nonfinite numbers and
noncanonical participant ordering are rejected. Dictionary key order is harmless.

```python
from src.rewards.settlement import prepare_settlement, validate_settlement_draft

prepared = prepare_settlement(
    ledger, run_identity, adapter,
    terminal_reference=trusted_terminal_reference,
    prior_assessment=earlier_completion,  # Optional; never replaces fresh checks.
)
if prepared.draft is not None:
    body = prepared.draft.to_json()
    content_hash = prepared.draft.content_sha256
    checked = validate_settlement_draft(
        body, ledger, run_identity, adapter,
        terminal_reference=trusted_terminal_reference,
    )
```

Failed, interrupted, unknown, historical-without-terminal, and incomplete runs
remain held. Their existing unpaid records are preserved. A draft is not an
operational or legal payment entitlement. No recipient mapping or production
authentication is invented. Trusted controller/adapter administration and
trusted saved preprocessors remain necessary. Matching hashes alone cannot
prove honest training or protect against a dishonest controller.

Tests use 1/2/3/4/5/10 participants, arbitrary IDs and string clients, plus
genuine synthetic V7 evidence and SQLite records. They test normal completion,
early stopping, an earlier selected model, failure, source changes, concurrent
ledger changes, serialization attacks and zero/retained budgets. A fixture
adapter demonstrates the general interface; it does not establish production
support for another FL algorithm. No full real-data replay is performed.

```powershell
.\.venv\Scripts\python.exe -m unittest discover -s tests -p "test_reward_settlement.py" -v
.\.venv\Scripts\python.exe -m unittest discover -s tests -p "test_reward_settlement_safety.py" -v
.\.venv\Scripts\python.exe -m unittest discover -s tests -p "test_reward_completion.py" -v
.\.venv\Scripts\python.exe -m unittest discover -s tests -p "test_reward_accumulation.py" -v
.\.venv\Scripts\python.exe -m unittest discover -s tests -p "test_reward_storage.py" -v
.\.venv\Scripts\python.exe -m unittest discover -s tests -p "test_reward*.py" -v
.\.venv\Scripts\python.exe -m unittest tests.test_early_stop_server tests.test_central_validation_selection tests.test_v7_comparison.TrainingInvariantTests -v
.\.venv\Scripts\python.exe -m ruff check src/rewards/settlement.py tests/test_reward_settlement.py tests/test_reward_settlement_safety.py
.\.venv\Scripts\python.exe -m ruff format --check src/rewards/settlement.py tests/test_reward_settlement.py tests/test_reward_settlement_safety.py
```

## Step 13: explicit offline review

`approval.py` now lets an allowlisted reviewer accept or reject one exact
nonpayable draft. This is research review only. It never authorizes a real
payment, creates a wallet mapping, or sends tokens. Reviewer IDs are local
claims, not authenticated people or organizations.

First call `prepare_review` to read a freshly verified Step 12 draft. Preparing
or viewing it does not accept it. Supply a `ReviewPolicy` with an explicit
version and `OfflineReviewer` entries declaring separate acceptance and rejection
permissions. There is no default reviewer or implicit permission.

Then create a `ReviewAction` with every required field: request ID, full run
identity, reviewer ID, decision, full draft SHA-256, exact total in smallest
units, explicit intent, and a nonempty note. Decisions are `accepted_nonpayable`
or `rejected_nonpayable`. The matching intent must be
`accept_exact_nonpayable_draft` or `reject_exact_nonpayable_draft`. A Boolean
confirmation, partial hash, missing amount or unknown reviewer is insufficient.
Call `submit_review` with that action, policy, actual draft body, ledger,
adapter and trusted terminal reference. Serialized drafts are checked against
fresh sources, not just their caller-supplied hashes.

`review_storage.py` uses a separate SQLite file. Its version-1 schema has
`decisions` and `audit_events` tables. A decision stores the exact reviewed draft,
claimed reviewer, note, policy, source references, canonical content hashes and
UTC recording time. It stores no private training records or model bytes.
Constraints and triggers prevent ordinary updates and deletions. Immediate
transactions, unique request/run keys and foreign keys protect concurrent writes.
The decision and its required audit event commit together or both roll back.
The reward ledger and its finalized allocations are not changed.

An identical request returns the original decision and original timestamp,
including after restart, without another audit event. Different content using
the same request ID is a conflict. Version 1 permits one final decision per run:
a second acceptance, replacement decision, or reconsideration of a rejection is
blocked. Supersession, reconsideration and optional deferral are not implemented.
A policy change cannot bypass the run boundary. Blocked requests may create
deduplicated audit events but never another reward entitlement.

Before recording, the workflow repeats Step 12 completion, allocation,
accumulation and evidence checks. Immediately after recording, it checks again.
`inspect_review` also checks current sources on every consultation. A source
change or unavailable evidence returns `historical_not_current`; the historical
decision remains intact but is not currently accepted for research review.
Only a currently verified acceptance makes `accepted_for_offline_research` true.
A verified rejection still remains a rejection. Direct store reads return
history, not a fresh source-verification claim. Use `inspect_review` when current
validity matters.

The review database, reward database and evidence files cannot be frozen in one
atomic transaction. These before/after checks detect observed changes; they
cannot prevent a later change. Do not cache acceptance as permanent approval.
The low-level `record_verified` storage method is a trusted internal boundary;
normal callers must use `submit_review`, which performs source verification.
The saved allowlist is review configuration, not cryptographic authentication
or a production role-revocation service. Local administration, trusted adapters,
saved preprocessors and independently trusted source references remain necessary.
Hashes, append-only triggers and machine-clock timestamps do not prove honest
training or protect against an administrator rewriting the whole store.

Tests cover 1/2/3/4/5/10 participants and arbitrary stable IDs, plus actual
synthetic V7 normal, early-stop and failed-run evidence. Another fixture adapter
checks general interfaces without claiming production support for another FL
algorithm. Tests cover concurrent decisions, rollback, modified drafts, stale
sources, a source change during recording, restart recovery and nonpayable safety.
No full real-data replay is performed.

```powershell
.\.venv\Scripts\python.exe -m unittest discover -s tests -p "test_reward_approval.py" -v
.\.venv\Scripts\python.exe -m unittest discover -s tests -p "test_reward_approval_safety.py" -v
.\.venv\Scripts\python.exe -m unittest discover -s tests -p "test_reward_settlement.py" -v
.\.venv\Scripts\python.exe -m unittest discover -s tests -p "test_reward_settlement_safety.py" -v
.\.venv\Scripts\python.exe -m unittest discover -s tests -p "test_reward*.py" -v
.\.venv\Scripts\python.exe -m unittest tests.test_early_stop_server tests.test_central_validation_selection tests.test_v7_comparison.TrainingInvariantTests -v
.\.venv\Scripts\python.exe -m ruff check src/rewards/approval.py src/rewards/review_storage.py tests/test_reward_approval.py tests/test_reward_approval_safety.py
.\.venv\Scripts\python.exe -m ruff format --check src/rewards/approval.py src/rewards/review_storage.py tests/test_reward_approval.py tests/test_reward_approval_safety.py
```

## Step 14: read-only fairness evaluation

`fairness_metrics.py` contains pure mathematical functions. They accept clearly
declared synthetic inputs and do not verify a training run. `fairness.py` adds
`analyze_fairness`, which reads the existing SQLite ledger, reuses Step 10 totals
and histories, and asks the supplied adapter to verify current source evidence.
No reward, contribution, eligibility decision, settlement draft or review is
changed. No additional database table or write operation is added.

```python
from src.rewards.fairness import analyze_fairness

analysis = analyze_fairness(
    ledger, run_identity, adapter,
    terminal_reference=trusted_terminal_reference,
)
if analysis.report is not None:
    report_body = analysis.report.to_dict()
    report_hash = analysis.report.content_sha256
else:
    hold_reasons = analysis.reasons
```

The five areas stay separate. There is no combined fairness score, universal
fairness threshold, automatic penalty, or manipulation-resistance score.

1. **Reward Gini.** This measures inequality in actual allocated amounts.
   Contribution Gini remains the different Step 8 input used to choose the
   basic-payment share. Reports contain standard and normalized Reward Gini for
   every finalized round and for cumulative payments. The main population is
   every frozen registered participant, including verified zero recipients.
   The secondary round population is basic-payment-eligible participants.
   The cumulative eligible-only population is participants eligible in at least
   one included finalized round; their whole included reward is measured.
   Basic-only and bonus-only diagnostics include every registered participant.
   Retained funds are reported separately and never become a Gini participant.
   `[6414, 1793, 1793]` smallest units gives standard Gini `4621/15000` and
   normalized Gini `4621/10000`. All-zero amounts return unavailable with
   `No rewards distributed`. An empty population is unavailable. One positive
   recipient alone uses the explicit single-participant zero convention.

2. **Contribution-reward alignment.** Adaptive rounds compare signed Shapley
   values with total rewards across all registered participants. Another view
   compares payable scores with actual bonuses among bonus-eligible participants,
   including those whose integer bonus rounded to zero. Spearman correlation
   uses exact average ranks for ties. Constant ranks or fewer than two
   participants produce an unavailable value, not zero correlation. Reports
   also preserve exact share differences, total-variation distance, pairwise
   concordant/discordant/tied counts, and ordering differences with eligibility
   and rounding context. For scores `[8,1,1]` and rewards `[6414,1793,1793]`,
   rank correlation is `1` but contribution-to-total-reward share distance is
   `793/5000`: basic support intentionally changes final shares. Alignment
   does not independently establish accurate or manipulation-resistant Shapley
   estimates. Round 1 has no Shapley alignment and is marked not applicable.

3. **Equal treatment.** Participants are grouped by basic eligibility, bonus
   eligibility and payable score within one round/policy/budget/precision.
   Original negative and zero contributors can correctly share a zero-score
   group. Exact policy entitlements before pool rounding are saved, as are
   per-participant entitlements from the recorded integer component pools.
   Basic and bonus rounding are checked separately using the existing
   largest-remainder utility and saved tie orders. Differences justified by
   those orders are allowed; unexplained differences identify participants
   whose amounts do not follow the recorded rule. No percentage tolerance or
   assumption of at most one unit difference in combined rewards is used.
   These are analytical checks of recorded pools, not new reward allocations.

4. **Reward stability.** Each participant has a primary Round 2 onward series
   and a secondary full-run series including Round 1. Both contain exact amounts,
   shares of the full round budget and shares of the actually allocated budget.
   Mean, population variance, adjacent-round share changes, mean absolute
   change, largest increase and largest decrease are reported. Standard
   deviation is also available. For rewards `[20,40,60]` from budgets `[100,100,100]`,
   the full-budget shares are `[1/5,2/5,3/5]`, mean `2/5`, variance `2/75`, and
   mean absolute consecutive change `1/5`. A payment of 10 from a budget of
   100 with only 20 allocated has full-budget share `1/10` but distributed-pool
   share `1/2`. Zero denominators are unavailable. Missing/held rounds remain
   gaps; Round 2 to Round 4 is not a consecutive change. Variability alone
   cannot distinguish legitimate contribution changes from undesirable behavior.

5. **Descriptive manipulation indicators.** The report reuses Step 10's longest
   consecutive zero/negative streaks; records basic-payment amounts going to
   nonpositive contributors; reports top bonus shares, recipient counts and
   bonus-only Gini; and preserves exact positive-score totals. It explains that
   proportional rescaling can leave bonuses unchanged even for tiny scores.
   Actual ledger retry/conflict events have counts and audit event references.
   They are not mislabelled as participant submission incidents. Such incidents
   and identity splitting remain unmeasurable without independent evidence.
   Missing/held allocations are reported. Each indicator says whether it was
   observed, not observed in available records, unmeasurable, or requires a
   future experiment. A repeated observation means at least two consecutive
   same-sign rounds; this is not a penalty or scientific risk threshold.
   Step 16 adversarial experiments remain unimplemented.

Exact integers/Fractions are retained for money, Gini, ranks, shares, variance
and signed contributions. Only final square-root outputs use a fresh Decimal
context with 40 significant digits and round-half-even, stored as strings for
deterministic reporting independent of the caller's Decimal settings. No floats,
epsilon, contribution threshold or premature rounding enter those inputs.
Metric populations, source rows, round scopes, definitions and limitations stay
in the immutable records. Fractions serialize as numerator/denominator pairs.

The analysis requires an explicit experiment/run/policy/scope identity and a
matching adapter. Comparison records require explicit `include_comparison=True`
and remain nonpayable and isolated. This does not implement four-policy
comparison. A single consistent verified snapshot supplies all report amounts.
Adapter completion checks must match that snapshot. Current round checks can
support partial research without terminal evidence; the training outcome then
stays unknown. An invalid supplied terminal reference is not ignored.
Failed/interrupted runs can have provisional reports for verified finalized
rounds. Missing or held allocations are excluded, not converted to zeros.
No finalized allocations means a held analysis, not an invented all-zero run.
`through_round` is an explicit observation horizon, never a planned budget or
proof of training completion. Verified terminal evidence can extend the horizon
to executed rounds whose allocations are missing.

Fresh ledger/audit and source checks fence the analysis. A changed or inconsistent
source holds the report with reasons. `expected_snapshot_sha256` optionally pins
the expected cumulative snapshot. The deterministic report hash binds exact
content, provenance, audit observations and limitations. It is an integrity
reference, not independent proof of controller honesty. Files and SQLite cannot
be atomically frozen together; a later change requires a fresh analysis.
No private training data or model bytes are copied into reports.

Populations preserve their exact participant-ID lists and values. Report, Gini,
rank and stability records expose explicit participant/round/sample counts.
Stability also lists undefined denominator rounds and distinguishes unavailable
share statistics from missing consecutive change pairs. These counts and
availability reasons are included in canonical serialization. Reward Gini uses sorting rather than a
double loop. Pairwise ranking diagnostics take O(N squared) time; stability and
history retain O(N times included rounds) observations. This is not a claim of
unlimited analysis scale, and the upstream exact-attribution limits still apply.

Tests cover 1/2/3/4/5/10 participants, arbitrary string IDs and string clients.
Synthetic non-V7 records demonstrate general interfaces. Actual synthetic V7
fixtures exercise evidence, coalitions, Macro-F1, signed Shapley, adaptive
allocation, SQLite storage, accumulation, completion, settlement drafting and
read-only fairness. Normal, early-stop, failed, missing and modified-source
cases are included. Existing nonpayable reviews remain unchanged. No claim is
made about another production FL adapter or a full real-data replay.

```powershell
.\.venv\Scripts\python.exe -m unittest discover -s tests -p "test_reward_fairness.py" -v
.\.venv\Scripts\python.exe -m unittest discover -s tests -p "test_reward_fairness_integration.py" -v
.\.venv\Scripts\python.exe -m unittest discover -s tests -p "test_reward*.py" -v
.\.venv\Scripts\python.exe -m unittest tests.test_early_stop_server tests.test_central_validation_selection tests.test_v7_comparison.TrainingInvariantTests -v
.\.venv\Scripts\python.exe -m ruff check src/rewards/fairness.py src/rewards/fairness_metrics.py tests/test_reward_fairness.py tests/test_reward_fairness_integration.py
.\.venv\Scripts\python.exe -m ruff format --check src/rewards/fairness.py src/rewards/fairness_metrics.py tests/test_reward_fairness.py tests/test_reward_fairness_integration.py
```

## Step 15: four-policy offline comparison

`comparison.compare_policies` compares four rules using the same currently
verified selected-policy ledger. It does not retrain models, recalculate
Shapley, change eligibility, or write hypothetical rewards into SQLite.
`comparison_policies.project_policy` contains the exact in-memory projections.
That lower-level function checks record structure only; it does not claim to
verify external experiment evidence. Use the ledger-backed workflow for that.

The four definitions are frozen under `four_policy_comparison_v1`:

| Policy | With positive payable scores | With no positive payable scores |
|---|---|---|
| Equal | 100% equal basic payments | Still 100% equal basic payments |
| Contribution-only | 100% proportional bonuses | Retain 100% |
| Fixed 20/80 | 20% equal basic; 80% proportional bonuses | 20% equal basic; retain 80% |
| Adaptive | Copy the verified saved Version 1 adaptive result | Copy its approved fallback: 20% basic; retain 80% |

All four retain the entire budget if no participant is basic-payment eligible.
Signed negative values stay negative in every policy's source information.
Bonus denial stays distinct from unresolved eligibility. Invalid or unresolved
required source evidence holds comparison rather than becoming zero scores.
Even Equal requires the same valid attribution evidence for adaptive rounds,
so all four alternatives have a common scientific input set.

The adaptive rule remains `1/5 + 1/5 * normalized Contribution Gini`, with the
same 20%-40% bounds. It is not reimplemented here. Existing validators verify
the saved allocation's formula, source attribution and complete rounding plan.
Adaptive output copies its exact component amounts, retained funds, pools and
orders. A mismatch holds the comparison; it never replaces the ledger record.

For a 100.00 budget and relative scores `[8,1,1]`, reference-order tests give:

| Policy | A | B | C | Retained |
|---|---:|---:|---:|---:|
| Equal | 33.34 | 33.33 | 33.33 | 0.00 |
| Contribution-only | 80.00 | 10.00 | 10.00 | 0.00 |
| Fixed 20/80 | 70.67 | 14.67 | 14.66 | 0.00 |
| Adaptive | 64.14 | 17.93 | 17.93 | 0.00 |

These are synthetic ratios, not research results or literal raw Macro-F1
contributions. With zero payable scores, allocated/retained totals become
100/0, 0/100, 20/80 and 20/80, respectively. Policies share the same *available*
budget, not necessarily the same distributed amount. Payout rate is allocated
divided by available budget; it is unavailable for a zero budget.

Every projection uses the source's stable tie order. Equal uses one basic pool;
Contribution-only uses one bonus pool. Fixed uses the same basic-first pool
ties and bonus-order rotation as Step 8. Its bonus order rotates beyond the
recipients of extra equal-basic units. Fallback pool ties favor basic over
retained, matching Step 8. The existing `largest_remainder` utility performs
every apportionment. Exact theoretical pools, integer pools, participant
entitlements, rounding adjustments and tie orders are recorded. All amounts
reconcile exactly and fit the signed 64-bit storage range, including totals.

```python
from src.rewards.comparison import compare_policies

result = compare_policies(
    ledger, run_identity, adapter,
    terminal_reference=trusted_terminal_reference,
    mode="require_complete",
)
if result.report is not None:
    primary = result.report.primary
    secondary = result.report.secondary
    exact_body = result.report.to_dict()
    content_hash = result.report.content_sha256
```

The primary view includes Round 2 onward. The secondary view includes the
identical saved Round 1 equal allocation under every policy. Round 1 never
receives Shapley attribution or contribution bonuses in this comparison.
A missing Round 1 makes only the secondary view unavailable. No adaptive
rounds means the primary view is unavailable; a valid Round 1 secondary view
can still be complete.

Default `require_complete` mode holds on a known missing or held adaptive
round. Explicit `common_finalized` mode analyzes the same available finalized
rounds under all four rules and marks the result provisional. It never invents
amounts for gaps. Valid source records from failed/interrupted runs may be
compared provisionally, preserving the run outcome. Successful early stopping
includes all executed rounds, not just the best-model round. Planned but
unexecuted future rounds do not become missing rewards or included budgets.

Step 14 now exposes pure `describe_distribution` and `describe_risks` helpers;
the original ledger-backed fairness path uses these same calculations.
Comparison calls those helpers directly on in-memory analytical rows. It never
creates fake finalized ledger records. Each policy gets round and cumulative
Reward Gini, eligible-only/basic-only/bonus-only views, rank alignment, equal
treatment, stability and descriptive risks. Populations follow Step 14's
definitions. Cumulative alignment sums signed scores and payable scores over
the included adaptive rounds, then compares with cumulative payments in that
view. Secondary totals include the common Round 1 basic support. There is no
Round 1 signed contribution invented for that sum.

Equal-treatment checks use each rule's declared component pools. Comparisons
preserve the original eligibility and payable scores even when a policy does
not use them for payment. Stability uses full-budget and distributed-budget
shares with the same common round set. Missing rounds interrupt changes.
Risk counts for hypothetical payments describe that projection; source
contribution histories and actual ledger audit incidents remain factual.
They do not establish observed participant behavior or attack resistance.

Each view also reports alternatives **minus Adaptive**: participant amounts,
allocated/retained totals, standard/normalized Reward Gini, rank alignment when
defined, and both share-variance differences. An unavailable metric stays
unavailable. No sign is automatically interpreted as better.

One important limitation appears even in the reference fixture: Equal's extra
smallest unit happens to go to A, giving a perfect rank correlation despite
nearly equal amounts. With a divisible budget and equal payments, that
correlation is unavailable. Rank alignment ignores payment magnitude and can
reflect rounding. Reward inequality, share differences, eligibility and
rounding context must therefore be read alongside it.

The report's scope is always `comparison`. Source identities and hashes keep
their original simulation context. Rows distinguish saved factual results
from counterfactuals; all Round 1 copies and Adaptive amounts are factual
references, while alternative adaptive-round payments are hypothetical.
Results are new analytical types, not accepted allocation or settlement types.
They cannot be stored as selected-policy rewards or validated as settlement
drafts. No entitlement ledger, accumulated balance, draft or approval is written.
Counterfactual amounts must not be described as rewards already earned.

The workflow first reuses Step 14's current-source checks, binds another
consistent snapshot to that assessment, and checks current sources again after
calculation. Frozen policy, registry, identities, budgets, precision, attribution
and audit references must match. `expected_snapshot_sha256` can pin the expected
source snapshot. A changed or incompatible source returns held, with no complete
comparison report. As before, separate files and databases cannot be atomically
frozen, and local hashes do not prove an honest controller or agency identity.

All policy amounts use integers/Fractions. Existing deterministic Decimal
statistics are reused; reported rank-statistic differences use a fresh
40-significant-digit, round-half-even context. Canonical hashes exclude new
generation timestamps. Participant and source-round ordering are stable.
Generic mathematics imports no V7 model aggregation or dataset loader.
Tests cover 1/2/3/4/5/10 participants, string IDs and string clients, plus actual
synthetic V7 normal, early-stop and failed-run evidence. Another fixture adapter
demonstrates the interface without claiming a new production FL integration.

This is a fixed-training counterfactual study. It measures distributions under
saved evidence. It cannot show that a different reward rule changes effort,
training accuracy, Macro-F1, participation, collusion or validation gaming.
No universal fairness score or automatic winning policy is introduced.
Adversarial behavior belongs to Step 16; a general CLI belongs to Step 17.

```powershell
.\.venv\Scripts\python.exe -m unittest discover -s tests -p "test_reward_comparison.py" -v
.\.venv\Scripts\python.exe -m unittest discover -s tests -p "test_reward_comparison_integration.py" -v
.\.venv\Scripts\python.exe -m unittest discover -s tests -p "test_reward_fairness.py" -v
.\.venv\Scripts\python.exe -m unittest discover -s tests -p "test_reward_fairness_integration.py" -v
.\.venv\Scripts\python.exe -m unittest discover -s tests -p "test_reward*.py" -v
.\.venv\Scripts\python.exe -m unittest tests.test_early_stop_server tests.test_central_validation_selection tests.test_v7_comparison.TrainingInvariantTests -v
.\.venv\Scripts\python.exe -m ruff check src/rewards/comparison.py src/rewards/comparison_policies.py src/rewards/fairness.py tests/test_reward_comparison.py tests/test_reward_comparison_integration.py
.\.venv\Scripts\python.exe -m ruff format --check src/rewards/comparison.py src/rewards/comparison_policies.py src/rewards/fairness.py tests/test_reward_comparison.py tests/test_reward_comparison_integration.py
```

## Later steps

Step 3 now checks actual update/model files while keeping training separate from
reward evaluation and legacy blockchain functions. Step 4 now adds exact rounding
and Round 1 equal reward allocation. Step 5 now reconstructs eight temporary
coalition models for adaptive rounds. Step 6 now evaluates them using frozen
human-labelled validation data and exact Macro-F1. Step 7 now calculates signed
Shapley contributions and prepare positive bonus scores. Step 8 now adds general
Contribution Gini and adaptive unpaid allocation. Step 9 now adds SQLite
storage. Step 10 now derives provisional totals and contribution history.
Step 11 now verifies offline training completion and reward coverage.
Step 12 now derives consolidated nonpayable settlement drafts.
Step 13 now adds explicit, durable nonpayable offline review.
Step 14 now adds the first four fairness evaluations and descriptive indicators
for the fifth area. Step 15 now adds four-policy in-memory comparisons.
Step 16 now adds isolated manipulation experiments and immutable research reports.
Step 17 now adds offline commands and exportable reports. Step 18 will perform
the separately approved final evaluation. Step 18 is not implemented.

Fairness evaluation uses exactly five areas: Reward Gini, contribution-reward
alignment, equal treatment, reward stability, and manipulation tests. Jain's
Fairness Index will not be implemented. The main Reward Gini will include all
registered participants (all three agencies for V7); an eligible-only view is separate. All-zero payments will
be reported as "No rewards distributed."

## Step 1 tests

From `rizemind-carbon-blueprint` in PowerShell:

```powershell
$Python = (Resolve-Path ".venv\Scripts\python.exe").Path
& $Python -m unittest discover -s tests -p "test_reward_schema.py" -v
& $Python -m unittest discover -s tests -p "test_reward_policy.py" -v
& $Python -m ruff check src/rewards tests/test_reward_schema.py tests/test_reward_policy.py
& $Python -m ruff format --check src/rewards tests/test_reward_schema.py tests/test_reward_policy.py
```

Tests use supplied synthetic records, not real training runs or locked data.
They also check that importing the package and loading its policy do not import
the training, network, or ledger packages.

## Step 16: manipulation and adversarial experiments

`manipulation_scenarios.py` declares synthetic games and the 14 threat areas.
`manipulation.py` runs exact economic comparisons and small real workflow probes.
Neither file changes the Version 1 policy, historical evidence, training, or
approval rules. Reports are `manipulation_v1`, comparison-scope and nonpayable.
They are not ledger allocations, settlements, approvals, or payment instructions.

### Three kinds of evidence

- **A, mathematical:** declared utility games, exact Shapley recomputation, and
  all four existing policy projections. These study incentives, not actual FL
  model quality or participant honesty.
- **B, workflow:** actual registry checks, temporary SQLite replay/restart and
  conflict checks, current completion/draft checks, and review freshness checks.
  The integration tests also exercise real offline approval conflicts and races.
- **C, adapter:** the real V7 adapter reads genuine small synthetic offline
  training evidence. Isolated tests change copied labels, features, feature
  schema, preprocessing, model and terminal files, or remove required evidence.
  The original synthetic source fixture and historical outputs are not attacked.

A participant may control submitted updates and attempt extra registrations.
An external caller may replay records or supply altered draft/review inputs.
A compromised controller may alter evidence and references. These are different
privileges. Consistency checks against trusted references do not independently
prove controller honesty, agency ownership, reviewer identity, or genuine effort.

### Reusable APIs

```python
from fractions import Fraction as F
from src.rewards.manipulation_scenarios import additive_game, split_identity
from src.rewards.manipulation import compare_attack, ManipulationReport

base = additive_game((("org/a", F(8, 100)), ("org/b", F(1, 100)),
                      ("org/c", F(1, 100))))
expanded = split_identity(base, "org/a", ("alias/a1", "alias/a2"))
experiment = compare_attack("two_identities", base, expanded,
                            ("org/a",), ("alias/a1", "alias/a2"))
report = ManipulationReport(base.content_sha256, economic=(experiment,))
exact_document = report.to_dict()  # Fractions become numerator/denominator pairs.
report_hash = report.content_sha256
```

`additive_game` supports explicit positive or negative unanimity interactions.
An interaction becomes active only when every named member is present.
`SyntheticGame` also accepts a complete exact canonical coalition table.
`calculate_game` builds clearly simulated framework utility records, recomputes
exact signed Shapley, checks efficiency, and calls the existing allocation code.
No saved participant score is divided and passed off as a new Shapley result.
The synthetic metric tables encode declared games; they are not model predictions.
This encoding uses baseline Macro-F1 1/2 and utilities between -1/2 and 1/2.
That bound applies to this illustration builder, not to all future FL adapters.

`split_identity` uses one declared model: k of m aliases provide k/m of the
original owner's marginal benefit for each coalition of other participants.
All other coalition values and full-coalition utility are conserved. This is
not the only possible Sybil model. Distinct apparently valid identities can
have one hidden owner; registry uniqueness cannot discover that by itself.

`compare_attack` recomputes each game separately. Both games have the same
budget. Each of the four policy outcomes preserves exact signed contributions,
eligibility, basic/bonus/total payments, retained budget, Reward Gini and share
alignment. Attacker and honest combined gains are exact smallest units. Relative
attacker gain is unavailable when the baseline reward is zero. Useful cooperation
is not automatically malicious. No overall security score or policy winner is
chosen. `initial_game_allocation` separately exercises Round 1 equal payments;
no Shapley is used for those payments.

### Measured economic examples

With 100.00 units, baseline contributions [0.08,0.01,0.01], and the first owner's
benefit split across two fractional substitute identities, participant count
changes from 3 to 4. Exact Shapley is recomputed from 8 then 16 coalitions.

| Policy | Owner before | Both aliases after | Gain | Honest group change |
|---|---:|---:|---:|---:|
| Equal | 33.34 | 50.00 | 16.66 | -16.66 |
| Contribution-only | 80.00 | 80.00 | 0.00 | 0.00 |
| Fixed 20/80 | 70.67 | 74.00 | 3.33 | -3.33 |
| Adaptive | 64.14 | 71.60 | 7.46 | -7.46 |

Retained budget is zero in both games. These are conditional synthetic results,
not proof of real Sybil identities. With three aliases, the equal-policy owner
receives 60.00. In Round 1 the two-alias combined amount is also 50.00. In the
all-zero adaptive fallback, one owner's 6.67 becomes 10.00 across two aliases;
80.00 remains retained. Independent registration/beneficial-owner checks would
be needed outside the current formula.

For [0.08,0.01,0] or [0.08,0.01,-0.02], the third participant's payment is:

| Policy | Basic | Bonus |
|---|---:|---:|
| Equal | 33.33 | 0.00 |
| Contribution-only | 0.00 | 0.00 |
| Fixed 20/80 | 6.66 | 0.00 |
| Adaptive | 12.59 | 0.00 |

The negative signed value is preserved. Zero benefit does not prove malicious
intent. Repeated completed negative/zero rounds are tested through actual
SQLite accumulation, exact contribution history and existing fairness reports.
They still receive the approved basic payments, without a new ban or penalty.

Scaling [0.08,0.01,0.01] to [0.00008,0.00001,0.00001] leaves all four policies'
reward distributions unchanged. Under adaptive allocation, moving from all-zero
scores to even one payable score of 1/10^30 changes distributed budget from
20.00 to 100.00 and retained budget from 80.00 to zero. No minimum threshold is
added. These measured weaknesses remain research findings.

Collusion examples compare independent games with positive synergy and negative
interactions. Some interactions increase the coordinating group's share; others
decrease it. They do not establish real communication, hidden ownership or fraud.
`validation_overfitting(seed=42, samples=100)` uses independent locally seeded
synthetic labels: memorized validation Macro-F1 is 1, independent synthetic
Macro-F1 is exactly 101/176. This is a methodological illustration, not a newly
trained model, locked-test evaluation, or deployment estimate. Hash checking
rejects altered validation evidence but does not prevent statistical overfitting.

### Actual workflow probes and test protections

- `probe_participation` calls the real registry checker. Unknown aliases, missing
  identity evidence, conflicting duplicates, wrong runs/rounds and missing
  required participants fail. Identical retries preserve one slot per identity.
  Clock-based lateness is not measured without adapter deadline evidence.
- `probe_ledger_replay` creates its own temporary database, imports real validated
  calculator outputs, retries, derives accumulation, closes/reopens, and checks
  unchanged totals and source references. A supplied conflicting record must be
  rejected. It never accepts a path to a user's existing ledger for mutation.
- `probe_settlement` only reads a supplied ledger through existing fresh
  completion/draft APIs. Failed, interrupted, unknown and incomplete cases remain
  blocked; earlier valid selected models retain every executed round's reward.
  Modified draft identities and unsupported recipient fields are rejected.
- `probe_review_state` only consults existing review history and current sources.
  Stale acceptance is reported as detected, while the historical decision remains
  unchanged. Separate temporary-database tests exercise identical retries,
  conflicting/rejected decisions, unknown reviewers, altered amounts/hashes,
  and concurrent requests. No automatic acceptance is added.
- `probe_adapter_evaluation` invokes the actual generic evaluation boundary and
  approved adapter. It does not alter files. Test-created V7 evidence changes
  fail trusted-reference checks. V7 still requires its original three updates.
- V7's eta=0 synthetic fixture has genuine nonempty update trees with unchanged
  validation predictions. Empty-tree payloads are not supported. This does not
  claim arbitrary no-op payloads are accepted.
- `wallet_boundary` explicitly returns not applicable. There is no wallet map,
  recipient binding, payment authority, signing, or transaction execution to test.
  Rejecting unexpected fields is not proof of future wallet security.

Experiments record actual outcomes: blocked by validation/storage/completion or
review; profitable/unprofitable; detected but not prevented; not observed;
not measurable; not applicable; or inconclusive. A passing fixture is never a
Boolean claim of complete security. Workflow observations are research records,
not independent authenticated attestations of the experimenter's honesty.

### Rounding sensitivity

`rounding_sensitivity` compares exact theoretical entitlements already produced
by Step 15 with realized integer payments. It reports both rank correlations,
new rank distinctions caused by rounding, and strict pairwise order reversals.
No epsilon or arbitrary tolerance erases small differences.

Equal rewards of 10000/3 smallest units have constant theoretical ranks, so
Spearman is unavailable. Rounded [3334,3333,3333] against signed [0.08,0.01,0.01]
has Spearman 1. This is an extra-cent rank artifact, not substantive evidence
that equal rewards follow quality. A divisible 9999-unit budget leaves realized
ranks constant too. Existing versioned fairness and comparison metrics remain
unchanged; their historical future-experiment wording does not itself constitute
Step 16 evidence. The new experiment report supplies separate observed evidence.

### Limits, reproducibility and next steps

Records are frozen, deterministically ordered and canonically hashed. Volatile
generation timestamps are absent. Exact Fractions remain numerator/denominator
pairs and money stays integer smallest units. Local seeded randomness leaves
global random state untouched. Reports preserve source games, source hashes,
participant counts/IDs, policy settings, eligibility, exact attribution and
payment detail. No private training dataset is copied into a report.

Exact experiments use the existing default maximum of 12 participants and 4096
coalitions. Expansion checks limits before enumeration. `sybil_experiment`
returns an inconclusive/not-evaluated observation on resource refusal; it never
substitutes approximate attribution. Other strict builders raise explicit errors.
No general claim is made about unsupported algorithms, production identity,
controller honesty, reviewer authentication, real financial behaviour, future
wallet binding, or blockchain security. V7 is still the only real FL adapter.

The three new test files cover pure economic games, actual workflow checks, and
genuine synthetic V7 integration. All adversarial file/SQL/review changes occur
only in disposable test resources. No CLI or final research campaign is added.
Step 17 will expose safe offline commands and human-readable exports.

Run from the project directory:

```powershell
.\.venv\Scripts\python.exe -m unittest discover -s tests -p "test_reward_manipulation.py" -v
.\.venv\Scripts\python.exe -m unittest discover -s tests -p "test_reward_manipulation_integration.py" -v
.\.venv\Scripts\python.exe -m unittest discover -s tests -p "test_reward_manipulation_safety.py" -v
.\.venv\Scripts\python.exe -m unittest discover -s tests -p "test_reward_comparison.py" -v
.\.venv\Scripts\python.exe -m unittest discover -s tests -p "test_reward_fairness.py" -v
.\.venv\Scripts\python.exe -m unittest discover -s tests -p "test_reward*.py" -v
.\.venv\Scripts\python.exe -m unittest tests.test_early_stop_server tests.test_central_validation_selection tests.test_v7_comparison.TrainingInvariantTests -v
.\.venv\Scripts\python.exe -m ruff check src/rewards/manipulation.py src/rewards/manipulation_scenarios.py tests/test_reward_manipulation.py tests/test_reward_manipulation_integration.py tests/test_reward_manipulation_safety.py
.\.venv\Scripts\python.exe -m ruff format --check src/rewards/manipulation.py src/rewards/manipulation_scenarios.py tests/test_reward_manipulation.py tests/test_reward_manipulation_integration.py tests/test_reward_manipulation_safety.py
```

## Step 17: offline commands and research reports

The entry point is `python -m src.rewards`. It uses argparse and calls the
existing reward APIs. It does not contain another Shapley, Gini, allocation,
accumulation, completion, fairness or comparison implementation.

`cli.py` handles arguments and existing APIs. `reporting.py` formats exact
records and safely exports them. `adapters/configuration.py` contains a fixed
adapter allowlist. Only the existing V7 adapter is externally configurable today.
Generic formatting and command orchestration support arbitrary participant IDs
and counts; tests also exercise an injected five-participant synthetic adapter.
That testing hook is a Python argument, not a command-line plugin loader.
No arbitrary Python import path can be supplied through CLI arguments.
Adapter bindings declare protected source paths. The generic CLI does not need
V7-specific configuration keys to protect a different adapter's evidence.

`cli_scenarios.py` selects existing Step 16 operations. `demo.py` creates a small,
explicitly synthetic V7 input bundle in an internally owned temporary directory.
It runs the real offline runner, coalition evaluator, signed Shapley, allocation,
ledger, completion, settlement, fairness and comparison APIs. It does not invent
successful completion. Normal and approved early-stop demonstrations are tested.
The temporary demo evidence is deleted afterward: exported hashes describe that
synthetic execution, but do not preserve the disposable source folder for later
audit. An actual reproducibility study must retain its approved source evidence.

### Actual commands

| Command | Purpose |
|---|---|
| `help`, `--help`, `--version` | Show the available interface |
| `inspect-run` | Current completion, registry, finalized/held rounds and sources |
| `verify-run` | Existing completion and reward-coverage verifier |
| `show-allocations` | Saved Round 1/adaptive allocation headers and participant lines |
| `accumulate` | Existing exact, derived virtual unpaid totals |
| `contribution-history` | Signed history, counts, streaks and source references |
| `fairness` | Existing five-area descriptive fairness report |
| `compare-policies` | Existing primary Round 2+ and secondary full-run comparison |
| `manipulation` | Allowlisted isolated mathematical/workflow scenarios |
| `settlement-draft` | Fresh nonpayable draft or existing draft revalidation |
| `inspect-review` | Historical review plus fresh current-source verification |
| `submit-review` | Explicit accepted/rejected **nonpayable** review action |
| `export-report` | Existing report command with mandatory explicit destination |
| `demo` | Small genuine synthetic V7 workflow, always temporary |

No command saves rewards into a user's ledger, trains real data, maps wallets,
creates payment entitlements, or sends transactions. `demo` is the only training
command and creates its own tiny synthetic data. Manipulation commands do not
accept evidence-directory or ledger attack targets.

### Run configuration

Use a trusted local JSON file with exactly this shape. Fill the identity and
pinned terminal reference from the approved existing run, not from an invented
status marker. Paths are relative to the configuration file or absolute.

```json
{
  "schema_version": "reward_run_cli_v1",
  "ledger": "virtual_rewards.sqlite3",
  "identity": {
    "experiment_id": "your_experiment",
    "run_id": "your_distinct_attempt",
    "policy_version": "adaptive_v1",
    "scope": "simulation",
    "seed": 42
  },
  "adapter": {
    "id": "v7_xgboost_v1",
    "evidence_root": "approved_offline_run",
    "bundle_root": "approved_frozen_bundle"
  },
  "terminal_reference": {
    "path": "terminal.json",
    "sha256": "replace_with_the_actual_full_64_character_trusted_hash"
  },
  "evidence_label": "offline_unverified_origin"
}
```

`terminal_reference` may be null. That reports incomplete completion; it does
not infer success. `seed` may be null when the actual frozen run has no seed.
Use `evidence_label: synthetic` only for known synthetic inputs. This label is a
local declaration, not independent proof of origin. Evidence is still checked.
An unsupported adapter, unknown configuration field, changed identity or wrong
registry/policy binding fails explicitly. Selected-run inspection currently
accepts simulation scope only. Counterfactual comparisons remain nonpayable
comparison results. Authorized-entitlement scope remains disabled.

The V7 configuration loader verifies the pinned run manifest and registry, then
creates the existing V7 adapter. Dataset/preprocessing and metric specifications
come from supported frozen evidence, not arbitrary CLI substitutions. V7 keeps
its approved three-class Macro-F1 conventions. No other real FL adapter or new
metric implementation is claimed. There is no `--metric` override that bypasses
source verification.

### Windows PowerShell usage

From `rizemind-carbon-blueprint`:

```powershell
.\.venv\Scripts\python.exe -m src.rewards --help
.\.venv\Scripts\python.exe -m src.rewards --version
.\.venv\Scripts\python.exe -m src.rewards demo --format json
.\.venv\Scripts\python.exe -m src.rewards demo --early-stop --format text
.\.venv\Scripts\python.exe -m src.rewards manipulation --scenario sybil --format text
.\.venv\Scripts\python.exe -m src.rewards manipulation --scenario tiny-positive --format json
.\.venv\Scripts\python.exe -m src.rewards manipulation --scenario rounding --participants 5 --format markdown
.\.venv\Scripts\python.exe -m src.rewards manipulation --scenario validation --seed 42 --format json
```

For an existing run, after creating its correct local configuration:

```powershell
$RunConfig = "C:\path\to\reward_run.json"
.\.venv\Scripts\python.exe -m src.rewards inspect-run --config $RunConfig
.\.venv\Scripts\python.exe -m src.rewards verify-run --config $RunConfig --format json
.\.venv\Scripts\python.exe -m src.rewards show-allocations --config $RunConfig --round 1
.\.venv\Scripts\python.exe -m src.rewards accumulate --config $RunConfig
.\.venv\Scripts\python.exe -m src.rewards contribution-history --config $RunConfig
.\.venv\Scripts\python.exe -m src.rewards fairness --config $RunConfig --format markdown
.\.venv\Scripts\python.exe -m src.rewards compare-policies --config $RunConfig --format json
.\.venv\Scripts\python.exe -m src.rewards compare-policies --config $RunConfig --mode common_finalized --format json
.\.venv\Scripts\python.exe -m src.rewards settlement-draft --config $RunConfig --format json
```

`show-allocations` and `contribution-history` also accept `--participant` with an
exact stable registered ID. Unknown aliases are rejected. Round 1 still has no
Shapley, Contribution Gini or bonus. `settlement-draft --candidate existing.json`
revalidates a plain Step 12 draft document against current sources. A CLI report
envelope is not itself a draft or an approvable artifact.

### Formats and safe export

All report commands accept `--format text|json|markdown|csv`. Use `--table rounds`
for round-level CSV; participant tables are the default. CSV uses explicit
smallest-unit columns, precision, source context, policy/view/round when present,
and the semantic report hash. Missing values and unavailable metrics are named,
not changed to zero. Full nested provenance belongs in JSON. JSON preserves
Fractions as numerator/denominator pairs and final money as integer units.
Text/Markdown also show reward-unit amounts when the precision is known.

Choose an existing, separate export directory. Every file must be new:

```powershell
$ExportDir = "C:\path\to\separate_existing_report_directory"
.\.venv\Scripts\python.exe -m src.rewards export-report --config $RunConfig --report accumulate --format json --output "$ExportDir\accumulated.json"
.\.venv\Scripts\python.exe -m src.rewards export-report --config $RunConfig --report fairness --format markdown --output "$ExportDir\fairness.md"
.\.venv\Scripts\python.exe -m src.rewards show-allocations --config $RunConfig --format csv --table rounds --output "$ExportDir\rounds.csv"
.\.venv\Scripts\python.exe -m src.rewards accumulate --config $RunConfig --format csv --output "$ExportDir\participants.csv"
```

No export defaults to artifacts. Existing files are never overwritten. Export
refuses source/model/evidence directories, the source configuration, databases,
project artifacts, source, tests, configuration, data and environment paths.
Traversal and existing symlinks/Windows junctions are rejected.
UNC/device-network destinations and Windows alternate-stream filenames are also
rejected. Sources and exports are intended for trusted local filesystems.
An operating-system mapped drive remains an administration trust responsibility.
A complete, flushed temporary file is published with an atomic no-replacement hard link,
then the temporary name is removed. A concurrent writer's file is preserved.
The destination filesystem must support hard links. Privileged directory races
and hostile administrators remain outside the trusted local filesystem model.

CSV protects formula-triggering participant strings, including whitespace-hidden
formulas. JSON preserves the original IDs. Markdown escapes HTML and table/link
syntax, and terminal output escapes control characters. Human views identify
repeated source games/request objects as retained in JSON rather than printing
all exponentially many input utilities again.

Each envelope is `research_report_v1`: report type, identity, adapter/version,
frozen policy and registry references, source scope and report scope, participant
count/IDs, included rounds, precision, unit definition, source reference, snapshot
identity, completeness/evidence label, exact result and trust limits. Result
records retain their original calculation versions, metric definitions and hashes.
No generated timestamp enters the semantic hash. Different formats share the
same canonical analytical content hash. A content hash is not an authentication
signature. Repeated unchanged source reads do not change amounts or identities.
`draft_content_sha256` and `draft_confirmation_total_units` separately identify a
fresh successful Step 12 draft. Use these for review, never the CLI envelope's
`result_content_sha256`. JSON retains the unchanged draft body under `result.draft`.

### Explicit nonpayable review

Inspection never records a decision. `submit-review` requires every confirmation,
including the exact full draft hash and exact smallest-unit total. There is no
`--yes`, automatic acceptance, payment authorization, silent supersession or
historical overwrite. Reviewer IDs are local allowlist claims, not cryptographic
authentication. Protect the local review-policy file through trusted administration.

A local review-policy JSON has `version` and a `reviewers` list, with each entry
containing `reviewer_id`, `can_accept` and `can_reject`. No real reviewer values
are invented by the package. A writable review store must be separate from the
reward ledger and protected evidence. Only this explicit command opens it writable.

```powershell
.\.venv\Scripts\python.exe -m src.rewards inspect-review --config $RunConfig --review-store "C:\path\to\separate_reviews.sqlite3" --request-id "your-review-id" --format json

# Inspect the returned draft before explicitly submitting a decision.
$DraftReport = (& .\.venv\Scripts\python.exe -m src.rewards settlement-draft --config $RunConfig --format json) | ConvertFrom-Json
if ($LASTEXITCODE -ne 0) { throw "Draft verification is held; do not submit review." }
$DraftHash = $DraftReport.draft_content_sha256
$DraftTotalUnits = $DraftReport.draft_confirmation_total_units
.\.venv\Scripts\python.exe -m src.rewards submit-review --config $RunConfig --review-store "C:\path\to\separate_reviews.sqlite3" --request-id "your-review-id" --review-policy "C:\path\to\trusted_review_policy.json" --reviewer "your_allowlisted_reviewer" --decision accepted_nonpayable --confirm-draft-sha256 $DraftHash --confirm-total-units $DraftTotalUnits --note "Explicit review of this nonpayable research draft" --confirm-nonpayable --format json
```

Use `--decision rejected_nonpayable` for explicit rejection with the same exact
confirmation requirements. Identical retries return original history. Conflicting
requests do not replace it. Stale decisions cease to be currently accepted.
CLI review does not turn a simulation reward into money owed or transferred.

### Read-only and fresh-state guarantees

The optional `read_only=True` constructors on RewardLedger and ReviewStore open
SQLite with `mode=ro` and `query_only=ON`, validate existing schema/integrity and
never initialize a missing database. Existing default writer behavior is unchanged.
No schema or monetary-record migration is introduced. Normal SQLite WAL/SHM
coordination may still be managed by SQLite; the application performs no writes
through these read-only connections. No unsafe `immutable=1` option hides WAL data.

CLI records come from the existing source-verifying APIs. Before publication,
the CLI checks that the run snapshot and completion assessment are still the same.
Observed changes prevent publishing a mixed-state successful report. This does
not atomically freeze arbitrary source files with SQLite, or protect against an
administrator who can rewrite both sources and every trusted reference.
Accumulation passes the verified executed-round horizon to Step 10. A missing
last executed allocation therefore appears as missing, rather than being hidden
behind the last finalized round. No unexecuted planned budgets are added.

### Manipulation findings remain visible

Supported named scenarios are `sybil`, `nonproductive`, `tiny-positive`,
`collusion`, `validation`, `rounding`, `duplicate`, `missing`, `accumulation`, and
`wallet-boundary`. Groups are `economic`, `workflow`, and `all`. They accept a
participant count and local random seed, with the existing exact limits checked
before allocating participant lists or coalition games. No approximation is used.
With one participant, collusion is explicitly not applicable. Expanded Sybil
scenarios that exceed limits are inconclusive/not evaluated, never called secure.

The reference Sybil scenario still reports adaptive 64.14 becoming 71.60 across
two identities (gain 7.46). The zero-to-tiny scenario still shows 20.00 versus
100.00 distributed. Validation memorization is synthetic, not a real deployment
failure. Theoretical equal-payment rank correlation remains unavailable even
when cent-rounded payments give an apparent Spearman 1. Basic support for valid
nonpositive contributors remains a policy tradeoff. No policy is changed to
make these findings disappear. There is no overall fairness/security score or
automatic winning policy.

The standalone scenario CLI exposes this safe subset of Step 16. Destructive
V7 evidence-tampering, failed-run and review-concurrency attack suites remain
isolated automated integration tests; they are not redirected onto arbitrary
user data by a CLI attack flag. The demo verifies actual V7 completion and uses
the existing comparison's source fairness report, but does not automatically
run destructive attacks or create an offline approval.

### Exit codes and remaining work

| Code | Meaning |
|---:|---|
| 0 | Successful inspection/research operation; still nonpayable |
| 2 | Invalid arguments, configuration, identity/participant or confirmation |
| 3 | Missing/inaccessible source |
| 4 | Held, failed, interrupted, incomplete or stale verification |
| 5 | Ledger/schema integrity mismatch or observed source change during command |
| 6 | Storage/review conflict |
| 7 | Unsupported/incompatible adapter |
| 8 | Exact resource limit; approximation disabled |
| 9 | Unsafe output destination |
| 10 | Unexpected internal error; no successful verification claimed |

Errors avoid dumping credentials, model contents or arbitrary exception payloads.
Held JSON reports preserve the existing verifier's reasons and exact partial
records. Accumulated totals remain virtual and provisional at Step 10 even when
a separate completion assessment is verified. No command silently promotes
comparison results or approved research drafts to real payment entitlements.

Step 18 must separately authorize and perform real-data replay, compare unchanged
training outputs, retain the approved evidence and evaluate the chosen seeds.
Step 17 does not expose an automatic real-data training or full-campaign command.
New FL adapters/metrics, real authentication, payment authority, wallet binding
and transaction execution are not implemented. Synthetic results cannot prove
real incentive behaviour or deployment security.

Step 17 checks:

```powershell
.\.venv\Scripts\python.exe -m unittest discover -s tests -p "test_reward_cli.py" -v
.\.venv\Scripts\python.exe -m unittest discover -s tests -p "test_reward_reporting.py" -v
.\.venv\Scripts\python.exe -m unittest discover -s tests -p "test_reward_cli_integration.py" -v
.\.venv\Scripts\python.exe -m unittest discover -s tests -p "test_reward_cli_safety.py" -v
.\.venv\Scripts\python.exe -m unittest discover -s tests -p "test_reward*.py" -v
.\.venv\Scripts\python.exe -m unittest tests.test_early_stop_server tests.test_central_validation_selection tests.test_v7_comparison.TrainingInvariantTests -v
.\.venv\Scripts\python.exe -m ruff check src/rewards/cli.py src/rewards/reporting.py src/rewards/cli_scenarios.py src/rewards/demo.py src/rewards/adapters/configuration.py src/rewards/__main__.py src/rewards/storage.py src/rewards/review_storage.py tests/test_reward_cli.py tests/test_reward_reporting.py tests/test_reward_cli_integration.py tests/test_reward_cli_safety.py
.\.venv\Scripts\python.exe -m ruff format --check src/rewards/cli.py src/rewards/reporting.py src/rewards/cli_scenarios.py src/rewards/demo.py src/rewards/adapters/configuration.py src/rewards/__main__.py src/rewards/storage.py src/rewards/review_storage.py tests/test_reward_cli.py tests/test_reward_reporting.py tests/test_reward_cli_integration.py tests/test_reward_cli_safety.py
```
# Step 18: staged research validation

The new `src.rewards.replay` command is an explicit, single-seed integration
operation. Ordinary unit tests never train on real research records. It requires
a pinned frozen input manifest, a fresh output directory, an explicit virtual
round budget and acknowledgement that synthetic checks passed. Only seed 42 is
enabled. It cannot start the remaining seed campaign.

The replay runs the existing offline V7 runner twice: with capture disabled and
enabled. It requires exact equality of model bytes, per-round model hashes,
validation predictions, history, stopping outcome and selected checkpoint.
It also checks the selected model against the pinned historical model. These
checks do not independently authenticate the local controller or input origin.

After parity passes, the existing adapters and calculators reconstruct the
coalitions, evaluate frozen human validation, calculate exact signed Shapley and
allocate virtual unpaid rewards. Existing ledger, completion, accumulation,
settlement, fairness and comparison APIs perform their usual checks. The output
contains a new SQLite ledger and separate reports; it never creates a review
decision or payment authority. Training floats remain unchanged in the input
configuration record; reward fractions and money use their existing exact forms.

Use a separate folder under `reward_validation/`, never historical `artifacts/`.
Reports use JSON, Markdown, text and CSV. The CLI configuration saved with a
successful replay supports the existing inspection and reporting commands.
The caller's phase acknowledgement is an operational gate, not authentication.

`src.rewards.validation.verify_training_parity` is model-independent.
`src.rewards.reproducibility.prepare_seed_plan` reads the declared seed list and
produces a plan with execution disabled. The frozen V7 execution file lists
42, 123, 2026, 777 and 1001. Additional real seeds require separate user approval;
the current replay entry point deliberately does not execute them.

Independent new databases have different timestamped audit events. Reports retain
the resulting audit hashes rather than pretending that distinct source histories
are identical. Repeated presentation of the same verified source is deterministic;
synthetic tests separately compare calculated outcomes across independent runs.

Reward validation reuses data that already influences V7 stopping and selection.
Its results are not independent final-test performance estimates. Locked final-test
records are excluded. Hashes do not prevent validation gaming, identity splitting
or dishonest controller evidence. Tiny positive scores can activate the full bonus
pool, and valid nonproductive participants can earn basic payments. These remain
known policy limits, not evidence that an actual agency cheated.

Step 18 remains incomplete until the required real replay and subsequently
approved multi-seed study pass. Synthetic passing tests alone do not complete it.



## Step 18: supplementary research budget authorization

A research budget may be approved after training. It is separate from the frozen training configuration and original reward formula. `budget.py` checks the manifest canonical payload hash against a caller-supplied trusted pin. It checks the source run, original policy and registry references, integer schedule, total, precision and nonpayable simulation scope. This is content verification, not a signature or real-world payment authorization.

`RoundRequest` version `framework_budget_v2` requires a `BudgetBinding`. Canonical allocation hashes include it. The approved run catalog in `reward_configs/budget_requirements_v1.json` prevents historical-format downgrade for designated runs. Missing, changed or unavailable approvals fail verification. Budget arguments must equal the authorized schedule. Round 1 uses the existing generic equal allocator; no reward mathematics changed.

Historical `framework_v1` records omit the new field from canonical serialization, retain their original hashes, and do not acquire retrospective approvals. SQLite v1 remains readable and is still the default for historical runs. The first explicitly budget-bound registration transaction adds `run_budget_bindings` and changes the schema version to 2. It does not rewrite existing allocation or audit rows. SQLite v2 freezes the binding in the run hash and rechecks it on opening and every snapshot/allocation read. Failed transactions roll back the schema upgrade too.

Accumulation, completion, settlement, review inspection, fairness and comparisons use those verified snapshots. V7 completion carries the supplementary binding separately while preserving the captured policy and run references. Completion also requires the approved round set to match the verified executed rounds. New research reports include serialized budget provenance and reject stale authorization when reopened for export. Offline review acceptance is not part of the analysis workflow.

`python -m scripts.analyze_reward_capture --analysis-root reward_validation/step18_seed42_reward_analysis_01` performs preflight only. `--execute-approved-analysis` is required for the authorized analysis. It never invokes FL training, uses fresh `results_v1`, validates all 19 round calculations before creating SQLite allocations, tests idempotent saves, then derives the existing completion, settlement, fairness and comparison reports. All outputs remain virtual and nonpayable. Source capture files are read-only inputs.

An administrator able to rewrite trusted pins, code, manifests and the ledger can defeat local integrity checks. No organization authentication, wallet mapping, signatures, blockchain execution or real entitlement is supplied. Validation reused for early stopping and reward attribution is not independent final-test evidence.
# V7 completion metadata compatibility

The V7 completion adapter accepts the historical `patience`/`minimum_cycles`
stopping metadata, or that same metadata with explicit `min_delta: 1e-12`.
The explicit value must decode to exactly the Python binary64 float literal
used by the original V7 runtime. No tolerance or string conversion is used.
Boolean, nonfinite, negative, zero, nearby thresholds and unknown fields are
rejected. This is metadata recognition, not a configurable stopping algorithm.
The original strict `score > best_score + 1e-12` history replay, minimum-cycle
gate, patience counter and checkpoint checks remain unchanged. Generic adapters
do not inherit this V7-specific rule. Completion still requires current evidence,
ledger coverage and supplementary budget verification; it authorizes no payment.

# Prospective research budgets and guarded capture v2

`ProspectiveAuthorization` in `src/rewards/prospective.py` freezes an approved
positive integer rate before capture. It pins the intended run/seed, original
configuration, reward policy, registry, complete input bundle, training sources,
precision, scope and permitted execution bounds. The maximum comes from the
frozen configuration. It contains no executed-round count or aggregate budget.
`create_prospective_authorization` publishes a validated, closed, flushed JSON
file atomically without replacing an existing different approval.

After capture, `resolve_budget_schedule` obtains the actual contiguous round
set from an allowlisted training-evidence verifier. It creates an independently
hashed `resolved_research_budget_v1` schedule linked to the original approval
and terminal evidence. No CLI count, best-checkpoint number or success boolean
sets the budget. Failed/interrupted terminal status is retained; such a schedule
does not enable settlement. Zero completed rounds remain unresolved.

Historical `framework_v1` and exact-bound `framework_budget_v2` records retain
their canonical bytes. New `framework_prospective_v3` requests require a
`ResolvedBudgetBinding`. Both hashes are included in allocation content and the
existing SQLite v2 immutable binding payload; no SQL migration or balance table
is added. The separate prospective requirements catalog prevents protected runs
from downgrading through either historical request or legacy Round 1 APIs.

Read-time validation checks both live manifests and source bytes. Repeated
validation of identical new bindings within one operation is deduplicated, with
full checks at entry and exit. The training-verification cache is keyed by full
capture content hashes and verifier source hashes, never file counts or mtimes.
Registry, budget, source, or terminal changes invalidate subsequent verification.
This does not create an atomic filesystem/database snapshot or authenticate a
privileged administrator; trusted reference administration is still required.

Only the V7 training-evidence provider is implemented. V7-specific input roles
and model verification stay in its adapter; the monetary schedule is integer
rate times verified executed rounds. Other providers fail explicitly.

`scripts.guarded_reward_capture_v2` is a separate wrapper; the original pinned
seed-42 wrapper is unchanged. V2 permits only a specifically allowlisted seed-123
configuration with a matching same-seed exact baseline, pinned source/input and
prospective references, new isolated output, and separate diagnostics. An atomic
attempt-directory claim prevents automatic second attempts. Preflight is the
default; execution also requires an enabled trusted approval entry. This
checkpoint leaves the real execution allowlist empty and runs no real training.

The seed-123 historical baseline assessment and prospective manifest are under
`reward_validation/step18_seed123_compatibility_01/`. Its historical metrics and
selected model can be compared, but the inspected exports lack full per-round
hashes and independent historical source pins. Readiness is `blocked_baseline`.
No exact schedule or ready real execution command is created before that gate.

## Matched capture-disabled seed-123 baseline

`scripts.seed123_baseline` provides a separately pinned, explicitly acknowledged
single-attempt baseline. Its default command performs preflight only. The
execution flag is an operator acknowledgement, not authenticated identity or
payment authority. It calls the existing offline runner with
`capture_evidence=False` and refuses any reward-round capture call.

An external wrapper around the existing strategy factory delegates aggregation
and validation unchanged, then copies the resulting immutable model bytes and
records ordering, continuity, validation and stopping state. Synthetic tests
compare the entire observed trajectory with an unobserved same-seed run. No V7
training source, RNG, aggregation, stopping or selection logic is edited.
Independent reopening verifies every model, probability array, original metric,
terminal reference and stopping counter. Observation changes timing and disk
use; it does not claim timing parity.

The matched baseline is separate from reward capture and budget resolution.
Its actual round count cannot resolve a budget for the future capture run.
Future capture must independently reproduce the pinned same-seed baseline and
needs a separate explicit execution approval. A prepared configuration with
`execution_enabled=False` never authorizes capture, rewards or settlement.

Historical selected-model JSON can use XGBoost's native serialization, while
the offline baseline preserves untouched aggregation JSON bytes. Reports must
distinguish raw byte hashes, exact JSON structure, in-memory native
reserialization and prediction/metric parity. Observable agreement does not
recover missing historical source provenance.

