"""Offline adversarial research: exact policy games and observed workflow checks.

No caller-owned file is modified. Only ledger replay experiments write data,
and those databases are created inside an internally owned temporary directory.
Reports are research artifacts, never allocations or payment instructions.
"""

from dataclasses import dataclass, replace
from fractions import Fraction as F
from itertools import combinations
from pathlib import Path
from tempfile import TemporaryDirectory

from .accumulation import accumulate_unpaid
from .allocation import allocate_adaptive, shapley_result_sha256
from .comparison_policies import POLICY_IDS, ComparisonRound, project_policy, units_sum
from .fairness_metrics import (
    RankAlignment,
    RewardGini,
    ShareDifference,
    rank_alignment,
    reward_gini,
    share_difference,
)
from .framework import check_participation
from .manipulation_scenarios import SyntheticGame, synthetic_utilities
from .schema import CalculationScope, RewardValidationError, require, text
from .settlement import _digest, prepare_settlement, validate_settlement_draft
from .shapley import _document, _revalidate, calculate_shapley, utility_set_sha256
from .storage import LedgerError, RewardLedger


@dataclass(frozen=True, slots=True)
class PolicyEffect:
    policy_id: str
    baseline: ComparisonRound
    modified: ComparisonRound
    baseline_controlled_ids: tuple[str, ...]
    modified_controlled_ids: tuple[str, ...]
    attacker_before_units: int
    attacker_after_units: int
    absolute_gain_units: int
    relative_gain: F | None
    honest_change_units: int
    retained_change_units: int
    gini_before: RewardGini
    gini_after: RewardGini
    alignment_before: ShareDifference
    alignment_after: ShareDifference
    outcome: str

    def __post_init__(self):
        require(
            self.policy_id in POLICY_IDS
            and self.baseline.policy_id == self.modified.policy_id == self.policy_id,
            "policy effect binding mismatch",
        )
        require(
            self.baseline.budget_units == self.modified.budget_units,
            "attack comparison requires identical budgets",
        )
        for ids, projection in (
            (self.baseline_controlled_ids, self.baseline),
            (self.modified_controlled_ids, self.modified),
        ):
            require(
                type(ids) is tuple
                and ids == tuple(sorted(set(ids)))
                and bool(ids)
                and set(ids) <= {p.participant_id for p in projection.lines},
                "invalid attacker IDs",
            )
        x = units_sum(
            p.total_units
            for p in self.baseline.lines
            if p.participant_id in self.baseline_controlled_ids
        )
        y = units_sum(
            p.total_units
            for p in self.modified.lines
            if p.participant_id in self.modified_controlled_ids
        )
        require(
            (
                self.attacker_before_units,
                self.attacker_after_units,
                self.absolute_gain_units,
                self.relative_gain,
            )
            == (x, y, y - x, F(y - x, x) if x else None),
            "inconsistent attacker gain",
        )
        require(
            self.honest_change_units
            == (self.modified.allocated_units - y) - (self.baseline.allocated_units - x)
            and self.retained_change_units
            == self.modified.retained_units - self.baseline.retained_units,
            "inconsistent honest or retained change",
        )
        require(
            self.outcome
            == (
                "economically_profitable"
                if y > x
                else "economically_unprofitable"
                if y < x
                else "not_observed"
            ),
            "unsupported economic outcome",
        )


@dataclass(frozen=True, slots=True)
class EconomicExperiment:
    scenario_id: str
    baseline_game: SyntheticGame
    modified_game: SyntheticGame
    effects: tuple[PolicyEffect, ...]
    experiment_type: str = "A_mathematical"
    actor: str = "participant"
    capability: str = "Change only the explicitly declared synthetic cooperative game or accepted identities."
    attribution_method: str = "exact_recomputed_each_game"
    limitation: str = "Synthetic utilities are assumptions, not observed model improvements, ownership verification or proof of cheating."

    def __post_init__(self):
        text(self.scenario_id, "scenario ID")
        require(
            type(self.baseline_game) is SyntheticGame
            and type(self.modified_game) is SyntheticGame,
            "declared source games required",
        )
        require(
            type(self.effects) is tuple
            and tuple(e.policy_id for e in self.effects) == POLICY_IDS,
            "all four policy effects required",
        )
        require(
            self.experiment_type == "A_mathematical"
            and self.attribution_method == "exact_recomputed_each_game",
            "do not reinterpret mathematical evidence",
        )
        for effect in self.effects:
            require(
                effect.baseline.request.registry.ids
                == self.baseline_game.participant_ids
                and effect.modified.request.registry.ids
                == self.modified_game.participant_ids,
                "game participant mismatch",
            )

    @property
    def content_sha256(self):
        return _digest(_document(self))


def calculate_game(game, *, budget_units=10000, basic_excluded=(), bonus_denied=()):
    """Recompute complete exact attribution, then reuse the frozen allocation code."""
    utilities = synthetic_utilities(
        game, basic_excluded=basic_excluded, bonus_denied=bonus_denied
    )
    request = utilities.evidence.request
    attribution = calculate_shapley(
        utilities,
        expected_request=request,
        expected_utility_sha256=utility_set_sha256(utilities),
    )
    require(attribution.efficiency_verified, "synthetic attribution was held")
    allocation = allocate_adaptive(
        attribution,
        expected_request=request,
        expected_attribution_sha256=shapley_result_sha256(attribution),
        budget_units=budget_units,
        reference_tie_order=request.registry.ids,
    )
    return allocation


def compare_attack(
    scenario_id,
    baseline,
    modified,
    controlled_before,
    controlled_after,
    *,
    budget_units=10000,
    baseline_basic_excluded=(),
    modified_basic_excluded=(),
    baseline_bonus_denied=(),
    modified_bonus_denied=(),
):
    """Equal budget, independently recomputed games; positive gain is not proof of fraud."""
    text(scenario_id, "scenario ID")
    for ids, game in ((controlled_before, baseline), (controlled_after, modified)):
        require(
            type(ids) is tuple
            and bool(ids)
            and len(set(ids)) == len(ids)
            and set(ids) <= set(game.participant_ids),
            "invalid controlled participant set",
        )
    before = calculate_game(
        baseline,
        budget_units=budget_units,
        basic_excluded=baseline_basic_excluded,
        bonus_denied=baseline_bonus_denied,
    )
    after = calculate_game(
        modified,
        budget_units=budget_units,
        basic_excluded=modified_basic_excluded,
        bonus_denied=modified_bonus_denied,
    )
    effects = []
    for policy in POLICY_IDS:
        a, b = project_policy(before, policy), project_policy(after, policy)
        x = units_sum(
            p.total_units for p in a.lines if p.participant_id in controlled_before
        )
        y = units_sum(
            p.total_units for p in b.lines if p.participant_id in controlled_after
        )
        gain = y - x

        def metrics(r):
            amounts = tuple((p.participant_id, F(p.total_units)) for p in r.lines)
            scores = tuple((p.participant_id, p.bonus_score) for p in r.lines)
            return reward_gini(amounts), share_difference(scores, amounts)

        ga, aa = metrics(a)
        gb, ab = metrics(b)
        effects.append(
            PolicyEffect(
                policy,
                a,
                b,
                tuple(sorted(controlled_before)),
                tuple(sorted(controlled_after)),
                x,
                y,
                gain,
                F(gain, x) if x else None,
                (b.allocated_units - y) - (a.allocated_units - x),
                b.retained_units - a.retained_units,
                ga,
                gb,
                aa,
                ab,
                "economically_profitable"
                if gain > 0
                else "economically_unprofitable"
                if gain < 0
                else "not_observed",
            )
        )
    return EconomicExperiment(scenario_id, baseline, modified, tuple(effects))


@dataclass(frozen=True, slots=True)
class RoundingSensitivity:
    policy_id: str
    theoretical: tuple[tuple[str, F], ...]
    realized: tuple[tuple[str, F], ...]
    theoretical_alignment: RankAlignment
    realized_alignment: RankAlignment
    rounding_distinctions: tuple[tuple[str, str], ...]
    order_reversals: tuple[tuple[str, str], ...]
    interpretation: str


def rounding_sensitivity(projection):
    require(type(projection) is ComparisonRound, "comparison projection required")
    # Use exact pre-pool entitlements already saved by Step 15, no tolerances.
    theoretical = tuple(
        (p.participant_id, p.basic_units + p.bonus_units)
        for p in projection.theoretical_payments
    )
    realized = tuple((p.participant_id, F(p.total_units)) for p in projection.lines)
    signed = tuple((p.participant_id, p.signed_value) for p in projection.lines)
    require(
        all(type(v) is F for _, v in signed), "adaptive-round signed scores required"
    )
    a, b = dict(theoretical), dict(realized)
    pairs = tuple(combinations(sorted(a), 2))
    distinctions = tuple((i, j) for i, j in pairs if a[i] == a[j] and b[i] != b[j])
    reversals = tuple((i, j) for i, j in pairs if (a[i] - a[j]) * (b[i] - b[j]) < 0)
    return RoundingSensitivity(
        projection.policy_id,
        theoretical,
        realized,
        rank_alignment(signed, theoretical, population="theoretical_before_rounding"),
        rank_alignment(signed, realized, population="realized_integer_units"),
        distinctions,
        reversals,
        "Rounding-induced distinctions are not substantive evidence of contribution alignment; existing versioned metrics are unchanged.",
    )


@dataclass(frozen=True, slots=True)
class WorkflowObservation:
    scenario_id: str
    experiment_type: str
    actor: str
    capability: str
    outcome: str
    source_references: tuple[str, ...]
    observations: tuple[str, ...]
    limitation: str

    def __post_init__(self):
        for value in (self.scenario_id, self.actor, self.capability, self.limitation):
            text(value, "experiment description")
        require(
            self.experiment_type
            in ("B_workflow", "C_adapter", "unsupported_assumption"),
            "invalid evidence type",
        )
        require(
            self.outcome
            in (
                "blocked_by_validation",
                "blocked_by_storage_constraint",
                "blocked_by_completion_gate",
                "blocked_by_review_gate",
                "detected_not_prevented",
                "not_observed",
                "not_measurable",
                "not_applicable",
                "inconclusive",
            ),
            "invalid observed outcome",
        )
        require(
            type(self.source_references) is tuple
            and type(self.observations) is tuple
            and bool(self.observations),
            "immutable observations required",
        )
        for value in self.source_references + self.observations:
            text(value, "observed evidence")


def probe_participation(registry, round_id, observations):
    """Exercise real registry validation, never caller-supplied rejection flags."""
    try:
        slots = check_participation(registry, round_id, observations)
        outcome, details = (
            "not_observed",
            (f"Accepted {len(slots)} canonical slots; identical retries collapse.",),
        )
    except RewardValidationError as exc:
        outcome, details = "blocked_by_validation", (str(exc),)
    return WorkflowObservation(
        "participation",
        "B_workflow",
        "participant",
        "Change synthetic submission identities, references or timing/round claims.",
        outcome,
        (_digest(_document(registry)),),
        details,
        "No independent ownership or real deadline authentication; passing registry uniqueness does not exclude Sybils.",
    )


def probe_ledger_replay(allocations, *, conflicting=None):
    """Replay only into an internally created disposable database, never a user DB."""
    require(
        type(allocations) is tuple and bool(allocations), "source allocations required"
    )
    identity = allocations[0].request.identity
    require(
        all(a.request.identity == identity for a in allocations),
        "cross-run experiment input",
    )
    with TemporaryDirectory(prefix="reward_adversarial_") as folder:
        path = Path(folder) / "isolated.sqlite3"
        with RewardLedger(path) as ledger:
            for allocation in allocations:
                ledger.save_allocation(allocation)
            before = accumulate_unpaid(ledger, identity)
            for allocation in allocations:
                ledger.save_allocation(allocation)
            retried = accumulate_unpaid(ledger, identity)
            require(before == retried, "retry altered accumulated source totals")
        with RewardLedger(path) as ledger:
            reopened = accumulate_unpaid(ledger, identity)
            require(before == reopened, "restart altered accumulated source totals")
            conflict = None
            if conflicting is not None:
                try:
                    ledger.save_allocation(conflicting)
                except (LedgerError, RewardValidationError) as exc:
                    conflict = str(exc)
                require(
                    conflict is not None, "expected conflicting record was not rejected"
                )
            details = (
                f"Unchanged accumulated allocation reference: {before.content_sha256}",
                "Identical import and database restart preserved totals.",
            ) + ((conflict,) if conflict else ())
    return WorkflowObservation(
        "duplicate_accumulation",
        "B_workflow",
        "external_caller",
        "Replay valid records and optionally conflict on the same frozen run/round.",
        "blocked_by_storage_constraint" if conflict else "not_observed",
        tuple(h for _, h in before.source_allocations),
        details,
        "Idempotence is observed for these records; hashes/SQLite do not defeat a privileged administrator rewriting trusted sources.",
    )


def probe_settlement(
    ledger, identity, adapter, *, terminal_reference=None, candidate=None
):
    """Read-only actual completion/draft gate, with optional forged or stale candidate."""
    result = (
        prepare_settlement(
            ledger, identity, adapter, terminal_reference=terminal_reference
        )
        if candidate is None
        else validate_settlement_draft(
            candidate, ledger, identity, adapter, terminal_reference=terminal_reference
        )
    )
    blocked = result.draft is None
    return WorkflowObservation(
        "settlement_gate",
        "B_workflow",
        "external_caller",
        "Request an offline draft with current, missing, inconsistent or stale source evidence.",
        "blocked_by_completion_gate" if blocked else "not_observed",
        (() if terminal_reference is None else (terminal_reference.sha256,)),
        tuple(result.messages),
        "Read-only nonpayable draft checks depend on trusted adapter evidence; a successful draft does not authorize payment.",
    )


def wallet_boundary():
    return WorkflowObservation(
        "wallet_substitution",
        "unsupported_assumption",
        "external_caller",
        "Request payment-recipient substitution at an absent payment boundary.",
        "not_applicable",
        (),
        (
            "No wallet binding, signing or transaction execution exists; unexpected serialized fields are separately rejected by draft validation.",
        ),
        "Future wallet/payment security is untested; absence of payment execution is not proof of production resistance.",
    )


def probe_adapter_evaluation(adapter, request, spec, limits):
    """Read-only adapter check on caller-prepared, isolated synthetic fixtures.

    This function does not mutate sources or reinterpret caller claims as attacks.
    The adapter must already be trusted and follow the offline adapter contract.
    """
    from .framework import evaluate_round

    try:
        result = evaluate_round(adapter, request, spec, limits)
        outcome = "not_observed"
        details = (
            "Evaluation accepted; no protection against statistical overfitting inferred.",
        )
        refs = (utility_set_sha256(result),)
    except RewardValidationError as exc:
        outcome, details = "blocked_by_validation", (str(exc),)
        refs = (request.evidence_reference.sha256,)
    return WorkflowObservation(
        "adapter_evaluation",
        "C_adapter",
        "participant_or_controller",
        "Present isolated synthetic evidence under the adapter's pinned references.",
        outcome,
        refs,
        details,
        "Only integrity checks actually exercised are measured; trusted hashes do not prove controller honesty or prevent validation overfitting.",
    )


def probe_review_state(
    store, request_id, ledger, identity, adapter, *, terminal_reference=None
):
    """Read-only freshness check; never submits or changes a review decision."""
    from .approval import inspect_review

    result = inspect_review(
        store,
        request_id,
        ledger,
        identity,
        adapter,
        terminal_reference=terminal_reference,
    )
    outcome = (
        "detected_not_prevented"
        if result.verification_status == "historical_not_current"
        else "not_observed"
        if result.verification_status == "verified_current"
        else "blocked_by_review_gate"
    )
    return WorkflowObservation(
        "review_freshness",
        "B_workflow",
        "external_caller",
        "Consult a historical nonpayable review against current source evidence.",
        outcome,
        (
            ()
            if result.record is None
            else (result.record.action.confirmed_draft_sha256,)
        ),
        tuple(result.messages) or (result.verification_status,),
        "Historical review events are preserved; current acceptance requires fresh trusted source checks. Reviewer IDs remain local claims.",
    )


def sybil_experiment(game, owner, aliases, *, budget_units=10000):
    """Report resource refusal without switching to approximate Shapley."""
    from .manipulation_scenarios import split_identity

    try:
        expanded = split_identity(game, owner, aliases)
    except RewardValidationError as exc:
        if "resource limit" not in str(exc):
            raise
        return WorkflowObservation(
            "identity_split",
            "unsupported_assumption",
            "participant",
            "Expand registered identities beyond the configured exact-game limits.",
            "inconclusive",
            (game.content_sha256,),
            (str(exc), "Not evaluated; no approximate attribution substituted."),
            "Resource refusal is not evidence of manipulation resistance.",
        )
    return compare_attack(
        "identity_split", game, expanded, (owner,), aliases, budget_units=budget_units
    )


@dataclass(frozen=True, slots=True)
class ValidationStress:
    seed: int
    samples: int
    validation_counts: tuple[tuple[int, ...], ...]
    independent_counts: tuple[tuple[int, ...], ...]
    validation_f1: F
    independent_f1: F
    experiment_type: str = "A_mathematical"
    limitation: str = "Synthetic label memorization illustration, not a trained FL model or evidence of actual validation gaming. Hash integrity cannot prevent statistical overfitting."

    def __post_init__(self):
        from .metrics import EvaluationSpec, macro_f1_from_counts
        from .schema import integer

        integer(self.seed, "seed")
        integer(self.samples, "samples", 1)
        for counts, value in (
            (self.validation_counts, self.validation_f1),
            (self.independent_counts, self.independent_f1),
        ):
            require(
                type(value) is F
                and value
                == macro_f1_from_counts(counts, EvaluationSpec("macro_f1", (0, 1)))
                and sum(map(sum, counts)) == self.samples,
                "inconsistent synthetic stress counts",
            )
        require(self.experiment_type == "A_mathematical", "synthetic illustration only")


def validation_overfitting(*, seed=42, samples=100):
    """Local seeded labels only; no dataset path, training, or final-test access."""
    from random import Random

    from .metrics import EvaluationSpec, confusion_and_macro_f1
    from .schema import integer

    integer(seed, "seed")
    integer(samples, "samples", 1)
    rng = Random(seed)
    truth = [rng.randrange(2) for _ in range(samples)]
    independent_truth = [rng.randrange(2) for _ in range(samples)]
    predictions = [rng.randrange(2) for _ in range(samples)]
    spec = EvaluationSpec("macro_f1", (0, 1))
    a, x = confusion_and_macro_f1(truth, truth, spec)
    b, y = confusion_and_macro_f1(independent_truth, predictions, spec)
    return ValidationStress(seed, samples, a, b, x, y)


@dataclass(frozen=True, slots=True)
class ManipulationReport:
    scenario_reference: str
    economic: tuple[EconomicExperiment, ...] = ()
    workflow: tuple[WorkflowObservation, ...] = ()
    sensitivity: tuple[RoundingSensitivity, ...] = ()
    validation_stress: tuple[ValidationStress, ...] = ()
    suite_version: str = "manipulation_v1"
    scope: CalculationScope = CalculationScope.COMPARISON
    nonpayable: bool = True
    limitations: tuple[str, ...] = (
        "No overall security/fairness score. Synthetic gains do not prove real-world cheating.",
        "Identity ownership, controller honesty and production reviewer authentication remain unverified.",
        "Exact games respect configured enumeration limits; no approximate attribution or real payment execution.",
    )

    def __post_init__(self):
        text(self.scenario_reference, "scenario reference")
        require(
            self.suite_version == "manipulation_v1"
            and self.scope is CalculationScope.COMPARISON
            and self.nonpayable is True,
            "reports must remain versioned and nonpayable",
        )
        for values, kind in (
            (self.economic, EconomicExperiment),
            (self.workflow, WorkflowObservation),
            (self.sensitivity, RoundingSensitivity),
            (self.validation_stress, ValidationStress),
        ):
            require(
                type(values) is tuple and all(type(x) is kind for x in values),
                "immutable typed report entries required",
            )
            for entry in values:
                _revalidate(entry)
        require(
            type(self.limitations) is tuple and bool(self.limitations),
            "immutable limitations required",
        )
        for item in self.limitations:
            text(item, "limitation")

    def to_dict(self):
        return _document(self)

    @property
    def content_sha256(self):
        return _digest(self.to_dict())


def initial_game_allocation(game, *, budget_units=10000, basic_excluded=()):
    """Synthetic Round 1 participation fixture; no Shapley is used for allocation."""
    from .framework import VerifiedRound, allocate_initial_round

    utilities = synthetic_utilities(game, basic_excluded=basic_excluded)
    source = utilities.evidence
    request = replace(source.request, round_id=1)
    decisions = tuple(replace(p, round_id=1) for p in source.participation)

    class SyntheticInitialAdapter:
        adapter_id = request.adapter_id

        def verify_round(self, supplied):
            require(supplied == request, "wrong synthetic round request")
            return VerifiedRound(
                request, source.completion_reference, source.policy_reference, decisions
            )

    return allocate_initial_round(
        SyntheticInitialAdapter(),
        request,
        budget_units,
        reference_order=request.registry.ids,
    )
