"""Read-only, nonpayable fairness analysis of verified finalized allocations.

One source snapshot supplies every amount. Fresh adapter verification and a
final read fence detect observed source changes. Files and SQLite cannot share
an atomic snapshot, and local hashes do not prove honest training or identity.
"""

from dataclasses import dataclass, field
from fractions import Fraction

from .accumulation import AccumulationResult, _accumulate_snapshot
from .allocation import AdaptiveAllocation
from .completion import verify_completion
from .fairness_metrics import (
    EqualTreatment,
    RankAlignment,
    RewardGini,
    RewardStability,
    ShareDifference,
    StabilityPoint,
    TreatmentInput,
    equal_treatment,
    rank_alignment,
    reward_gini,
    reward_stability,
    share_difference,
)
from .framework import VerifiedRound
from .prospective import verification_scope
from .schema import (
    ArtifactReference,
    CalculationScope,
    RunIdentity,
    TrainingStatus,
    require,
)
from .settlement import _digest
from .shapley import _document, _revalidate
from .storage import StoredLine

LIMITATIONS = (
    "Read-only nonpayable research analysis, not settlement approval.",
    "High or low inequality alone does not establish fairness.",
    "Alignment does not independently validate Shapley estimates.",
    "Negative contributions are not proof of malicious behavior.",
    "No observed attack is not proof of manipulation resistance; Step 16 experiments remain unimplemented.",
    "Trusted controller/adapter references are required; local hashes do not authenticate identities or honest training.",
    "Evidence files and databases cannot be atomically frozen; this report describes verified observations only.",
)


@dataclass(frozen=True, slots=True)
class OrderingDifference:
    participants: tuple[str, str]
    kind: str
    payment_restriction_present: bool
    rounding_present: bool
    interpretation: str = "Descriptive ordering difference; restrictions and component rounding may explain it, not a verdict of unfairness."


@dataclass(frozen=True, slots=True)
class AlignmentReport:
    availability: str
    signed_vs_total: RankAlignment | None
    payable_vs_bonus: RankAlignment | None
    payable_vs_total_shares: ShareDifference | None
    payable_vs_bonus_shares: ShareDifference | None
    ordering_differences: tuple[OrderingDifference, ...]


@dataclass(frozen=True, slots=True)
class RoundFairness:
    round_id: int
    allocation_sha256: str
    evidence_reference: ArtifactReference
    attribution_sha256: str | None
    method: str
    budget_units: int
    retained_units: int
    lines: tuple[StoredLine, ...]
    all_registered: RewardGini
    eligible_only: RewardGini
    basic_only: RewardGini
    bonus_only: RewardGini
    alignment: AlignmentReport
    equal_treatment: EqualTreatment
    exact_basic_pool_units: Fraction
    exact_bonus_pool_units: Fraction
    policy_basic_entitlements: tuple[tuple[str, Fraction], ...]
    policy_bonus_entitlements: tuple[tuple[str, Fraction], ...]


@dataclass(frozen=True, slots=True)
class RiskIndicator:
    name: str
    status: str
    population: tuple[str, ...]
    round_ids: tuple[int, ...]
    observations: tuple[tuple[str, str | int | Fraction], ...]
    sources: tuple[str, ...]
    limitation: str

    def __post_init__(self):
        require(
            self.status
            in (
                "observed_from_verified_records",
                "not_observed_in_available_records",
                "not_measurable_with_current_evidence",
                "requires_future_manipulation_experiment",
            ),
            "invalid risk evidence classification",
        )


@dataclass(frozen=True, slots=True)
class FairnessReport:
    identity: RunIdentity
    accumulation: AccumulationResult
    ledger_snapshot_sha256: str
    audit_snapshot_sha256: str
    training_status: TrainingStatus
    completion_assessment_sha256: str | None
    completion_verified: bool
    provisional: bool
    rounds: tuple[RoundFairness, ...]
    cumulative_all_registered: RewardGini
    cumulative_eligible_only: RewardGini
    cumulative_basic_only: RewardGini
    cumulative_bonus_only: RewardGini
    adaptive_stability: tuple[RewardStability, ...]
    full_run_stability: tuple[RewardStability, ...]
    manipulation_indicators: tuple[RiskIndicator, ...]
    verification_details: tuple[str, ...]
    eligible_population_definition: str = "Cumulative eligible-only includes participants basic-eligible in at least one included finalized round; their entire included reward is measured."
    schema_version: str = "fairness_analysis_v1"
    nonpayable: bool = True
    trust_limitations: tuple[str, ...] = LIMITATIONS
    participant_count: int = field(init=False)
    included_round_count: int = field(init=False)

    def __post_init__(self):
        object.__setattr__(
            self, "participant_count", len(self.accumulation.participants)
        )
        object.__setattr__(self, "included_round_count", len(self.rounds))
        require(
            self.nonpayable is True and self.schema_version == "fairness_analysis_v1",
            "invalid research report",
        )
        require(
            self.identity == self.accumulation.identity
            and self.ledger_snapshot_sha256 == self.accumulation.content_sha256,
            "fairness snapshot binding mismatch",
        )
        require(
            tuple(r.round_id for r in self.rounds)
            == self.accumulation.included_round_ids,
            "fairness round mismatch",
        )

    def to_dict(self):
        return _document(self)

    @property
    def content_sha256(self):
        return _digest(self.to_dict())


@dataclass(frozen=True, slots=True)
class FairnessAnalysis:
    identity: RunIdentity
    status: str
    report: FairnessReport | None
    reasons: tuple[str, ...]

    def __post_init__(self):
        require(
            self.status in ("verified_descriptive", "held"), "invalid analysis status"
        )
        require(
            (self.report is not None) == (self.status == "verified_descriptive"),
            "held analysis cannot publish finalized metrics",
        )


def _component_treatment(lines, basic_order, bonus_order):
    return equal_treatment(
        tuple(
            TreatmentInput(
                p.participant_id,
                p.basic_eligible,
                p.bonus_eligible,
                p.bonus_score or Fraction(),
                p.basic_units,
                p.bonus_units,
            )
            for p in lines
        ),
        basic_pool_units=sum(p.basic_units for p in lines),
        bonus_pool_units=sum(p.bonus_units for p in lines),
        basic_order=basic_order,
        bonus_order=bonus_order,
    )


def _alignment(lines, treatment, round_id):
    if round_id == 1:
        return AlignmentReport("not_applicable_round1", None, None, None, None, ())
    signed = tuple((p.participant_id, p.signed_value) for p in lines)
    score = tuple((p.participant_id, p.bonus_score) for p in lines)
    total = tuple((p.participant_id, p.total_units) for p in lines)
    bonus_ids = {p.participant_id for p in lines if p.bonus_eligible}
    bonus_scores = tuple(p for p in score if p[0] in bonus_ids)
    bonuses = tuple(
        (p.participant_id, p.bonus_units) for p in lines if p.bonus_eligible
    )
    rounded = {
        p.participant_id: bool(p.basic_adjustment or p.bonus_adjustment)
        for g in treatment.groups
        for p in g.lines
    }
    differences = []
    for i, a in enumerate(lines):
        for b in lines[i + 1 :]:
            x, y = a.signed_value - b.signed_value, a.total_units - b.total_units
            if x * y < 0 or (x == 0) != (y == 0):
                differences.append(
                    OrderingDifference(
                        (a.participant_id, b.participant_id),
                        "inversion"
                        if x * y < 0
                        else "reward_tie"
                        if y == 0
                        else "contribution_tie_reward_difference",
                        (a.basic_eligible, a.bonus_eligible)
                        != (b.basic_eligible, b.bonus_eligible),
                        rounded[a.participant_id] or rounded[b.participant_id],
                    )
                )
    return AlignmentReport(
        "available",
        rank_alignment(signed, total, population="all_registered"),
        rank_alignment(bonus_scores, bonuses, population="bonus_eligible"),
        share_difference(score, total, population="all_registered"),
        share_difference(bonus_scores, bonuses, population="bonus_eligible"),
        tuple(differences),
    )


def _round(stored, lines):
    a, r = stored.allocation, stored.request.round_id
    eligible_count = sum(p.basic_eligible for p in lines)
    exact_basic = (
        a.exact_basic_units
        if type(a) is AdaptiveAllocation
        else Fraction(a.budget_units if eligible_count else 0)
    )
    exact_bonus = a.exact_bonus_units if type(a) is AdaptiveAllocation else Fraction()
    eligible = {p.participant_id for p in lines if p.basic_eligible}
    if type(a) is AdaptiveAllocation:
        basic_order, bonus_order = a.basic_order, a.bonus_order
    else:
        order = getattr(a, "tie_order", getattr(a, "tie_break_order", ()))
        basic_order = bonus_order = tuple(p for p in order if p in eligible)
    return describe_distribution(
        round_id=r,
        allocation_sha256=stored.content_hash,
        evidence_reference=stored.request.evidence_reference,
        attribution_sha256=a.attribution_sha256
        if type(a) is AdaptiveAllocation
        else None,
        method=getattr(a.method, "value", a.method),
        budget_units=a.budget_units,
        retained_units=a.retained_units,
        lines=lines,
        basic_order=basic_order,
        bonus_order=bonus_order,
        exact_basic_pool_units=exact_basic,
        exact_bonus_pool_units=exact_bonus,
    )


def describe_distribution(
    *,
    round_id,
    allocation_sha256,
    evidence_reference,
    attribution_sha256,
    method,
    budget_units,
    retained_units,
    lines,
    basic_order,
    bonus_order,
    exact_basic_pool_units,
    exact_bonus_pool_units,
):
    """Pure analysis of declared amounts, factual or hypothetical.

    This helper verifies no external source and creates no finalized allocation.
    Callers must label their source trust and comparison scope separately.
    """
    treatment = _component_treatment(lines, basic_order, bonus_order)
    eligible_count = sum(p.basic_eligible for p in lines)
    scores = sum((p.bonus_score for p in lines if p.bonus_eligible), Fraction())
    return RoundFairness(
        round_id,
        allocation_sha256,
        evidence_reference,
        attribution_sha256,
        method,
        budget_units,
        retained_units,
        lines,
        reward_gini(tuple((p.participant_id, p.total_units) for p in lines)),
        reward_gini(
            tuple((p.participant_id, p.total_units) for p in lines if p.basic_eligible),
            population="basic_eligible",
        ),
        reward_gini(
            tuple((p.participant_id, p.basic_units) for p in lines),
            population="all_registered_basic_only",
        ),
        reward_gini(
            tuple((p.participant_id, p.bonus_units) for p in lines),
            population="all_registered_bonus_only",
        ),
        _alignment(lines, treatment, round_id),
        treatment,
        exact_basic_pool_units,
        exact_bonus_pool_units,
        tuple(
            (
                p.participant_id,
                exact_basic_pool_units / eligible_count
                if p.basic_eligible
                else Fraction(),
            )
            for p in lines
        ),
        tuple(
            (
                p.participant_id,
                exact_bonus_pool_units * p.bonus_score / scores
                if p.bonus_eligible and scores
                else Fraction(),
            )
            for p in lines
        ),
    )


def _risks(accumulated, rounds, audits):
    return describe_risks(
        tuple(p.history for p in accumulated.participants),
        rounds,
        audits,
        included_round_ids=accumulated.included_round_ids,
        missing_round_ids=accumulated.missing_round_ids,
        held_rounds=accumulated.held_rounds,
    )


def describe_risks(
    histories, rounds, audits, *, included_round_ids, missing_round_ids, held_rounds
):
    """Pure descriptive indicators; no incident or identity verification implied."""
    ids = tuple(p.participant_id for p in histories)
    adaptive = tuple(r for r in rounds if r.round_id >= 2)
    sources = tuple(r.allocation_sha256 for r in adaptive)
    round_ids = tuple(r.round_id for r in adaptive)
    risks = []
    for sign in ("zero", "negative"):
        values = tuple(
            (p.participant_id, getattr(p, f"longest_{sign}_streak")) for p in histories
        )
        risks.append(
            RiskIndicator(
                f"repeated_{sign}_contributions",
                "observed_from_verified_records"
                if any(v >= 2 for _, v in values)
                else "not_observed_in_available_records"
                if adaptive
                else "not_measurable_with_current_evidence",
                ids,
                round_ids,
                values,
                sources,
                "Longest consecutive same-sign streak; a repeated observation is not proof of malicious behavior or an automatic penalty.",
            )
        )
    nonpositive_basic = sum(
        p.basic_units for r in adaptive for p in r.lines if p.signed_value <= 0
    )
    risks.append(
        RiskIndicator(
            "basic_payments_without_positive_contribution",
            "observed_from_verified_records"
            if nonpositive_basic
            else "not_observed_in_available_records"
            if adaptive
            else "not_measurable_with_current_evidence",
            ids,
            round_ids,
            (("basic_units", nonpositive_basic),),
            sources,
            "Allowed by Version 1; not automatically fraud.",
        )
    )
    concentration = tuple(
        (
            f"round_{r.round_id}_top_bonus_share",
            Fraction(
                max(p.bonus_units for p in r.lines), sum(p.bonus_units for p in r.lines)
            ),
        )
        for r in adaptive
        if any(p.bonus_units for p in r.lines)
    )
    counts = tuple(
        (
            f"round_{r.round_id}_positive_bonus_recipients",
            sum(p.bonus_units > 0 for p in r.lines),
        )
        for r in adaptive
    )
    risks.append(
        RiskIndicator(
            "bonus_concentration",
            "observed_from_verified_records"
            if concentration
            else "not_measurable_with_current_evidence",
            ids,
            round_ids,
            concentration + counts,
            sources,
            "Top share, recipient counts and bonus-only Gini describe concentration; no attack or fairness threshold is inferred.",
        )
    )
    totals = tuple(
        (
            f"round_{r.round_id}_positive_payable_total",
            sum((p.bonus_score for p in r.lines), Fraction()),
        )
        for r in adaptive
    )
    risks.append(
        RiskIndicator(
            "tiny_positive_scale_sensitivity",
            "requires_future_manipulation_experiment",
            ids,
            round_ids,
            totals,
            sources,
            "No minimum threshold: proportional rescaling of all positive scores leaves relative bonuses unchanged. Economic exploitation is not tested here.",
        )
    )
    incidents = tuple(e for e in audits if e[3] in ("identical_retry", "conflict"))
    risks.append(
        RiskIndicator(
            "ledger_duplicate_or_conflict_requests",
            "observed_from_verified_records"
            if incidents
            else "not_observed_in_available_records",
            ids,
            included_round_ids,
            (("count", len(incidents)),),
            tuple(str(e[0]) for e in incidents),
            "Ledger request events are not participant-submission incidents. No incidents outside this audit are inferred.",
        )
    )
    risks.append(
        RiskIndicator(
            "duplicate_or_conflicting_participation",
            "not_measurable_with_current_evidence",
            ids,
            round_ids,
            (),
            (),
            "No standardized participant-submission incident history in finalized ledger snapshots; a successful allocation does not prove no attempt occurred.",
        )
    )
    gaps = missing_round_ids + tuple(r for r, _ in held_rounds)
    risks.append(
        RiskIndicator(
            "missing_or_held_allocations",
            "observed_from_verified_records"
            if gaps
            else "not_observed_in_available_records",
            ids,
            tuple(sorted(gaps)),
            (("count", len(gaps)),),
            (),
            "Unknown future rounds cannot be inferred without trusted terminal evidence or an explicit observation horizon.",
        )
    )
    risks.append(
        RiskIndicator(
            "identity_splitting",
            "not_measurable_with_current_evidence",
            ids,
            included_round_ids,
            (),
            (),
            "Stable IDs and replay identity evidence do not independently establish real organizations; Sybil detection and attack experiments remain future work.",
        )
    )
    return tuple(risks)


@verification_scope()
def analyze_fairness(
    ledger,
    identity,
    adapter,
    *,
    terminal_reference=None,
    through_round=None,
    expected_snapshot_sha256=None,
    include_comparison=False,
):
    """Verify current records, then describe them; never write or approve anything.

    Terminal verification is optional for partial-round research. Without a
    pinned terminal, the adapter must verify every finalized round directly and
    the run outcome remains unknown. Invalid supplied terminal evidence holds
    the analysis rather than being silently ignored.
    """
    require(type(identity) is RunIdentity, "explicit run identity required")
    _revalidate(identity)
    try:
        snapshot = ledger.read_run_snapshot(
            identity, include_comparison=include_comparison
        )
        require(
            bool(snapshot.allocations),
            "no finalized allocations available; missing payments are unknown, not zero",
        )
        accumulated = _accumulate_snapshot(snapshot, through_round=through_round)
        require(
            identity.scope
            in (CalculationScope.SIMULATION, CalculationScope.COMPARISON),
            "only nonpayable research scopes supported",
        )
        require(
            getattr(adapter, "adapter_id", None) == snapshot.adapter_id,
            "wrong fairness adapter",
        )
        audits = ledger.audit_events(identity)
        completion = None
        verified_rounds = {}
        training_status = TrainingStatus.UNKNOWN
        if terminal_reference is not None:
            completion = verify_completion(
                ledger,
                identity,
                adapter,
                terminal_reference=terminal_reference,
                include_comparison=include_comparison,
            )
            require(
                completion.termination is not None
                and completion.accumulation is not None,
                "current terminal evidence could not be verified",
            )
            # The source of every numerical amount stays the first snapshot.
            baseline = _accumulate_snapshot(snapshot)
            require(
                completion.accumulation.content_sha256 == baseline.content_sha256,
                "completion and analysis snapshots differ",
            )
            by_round = {r.round_id: r for r in completion.termination.rounds}
            require(
                all(
                    a.request.round_id in by_round
                    and a.request.evidence_reference
                    == by_round[a.request.round_id].evidence_reference
                    for a in snapshot.allocations
                ),
                "allocation differs from verified executed-round evidence",
            )
            training_status = completion.training_status
            horizon = max(
                accumulated.through_round, completion.last_executed_round or 0
            )
            accumulated = _accumulate_snapshot(snapshot, through_round=horizon)
        else:
            require(
                callable(getattr(adapter, "verify_round", None)),
                "partial analysis requires a current round evidence verifier",
            )
            for a in snapshot.allocations:
                verified = adapter.verify_round(a.request)
                require(
                    type(verified) is VerifiedRound and verified.request == a.request,
                    "adapter returned incompatible round verification",
                )
                _revalidate(verified)
                verified_rounds[a.request.round_id] = verified
        require(
            expected_snapshot_sha256 is None
            or expected_snapshot_sha256 == accumulated.content_sha256,
            "stale expected ledger snapshot",
        )
        rounds = tuple(
            _round(a, lines)
            for a, (_, lines) in zip(snapshot.allocations, snapshot.lines)
        )
        eligible = {
            p.participant_id for r in rounds for p in r.lines if p.basic_eligible
        }
        stability, full_stability = [], []
        for p in accumulated.participants:
            points = tuple(
                StabilityPoint(
                    r.round_id,
                    next(
                        line.total_units
                        for line in r.lines
                        if line.participant_id == p.participant_id
                    ),
                    r.budget_units,
                    r.budget_units - r.retained_units,
                )
                for r in rounds
            )
            stability.append(
                reward_stability(
                    p.participant_id, points, through_round=accumulated.through_round
                )
            )
            full_stability.append(
                reward_stability(
                    p.participant_id,
                    points,
                    adaptive_only=False,
                    through_round=accumulated.through_round,
                )
            )
        complete = (
            completion is not None
            and completion.status == "verified_offline"
            and not accumulated.held_rounds
            and not accumulated.missing_round_ids
        )
        report = FairnessReport(
            identity,
            accumulated,
            accumulated.content_sha256,
            _digest(_document(audits)),
            training_status,
            completion.content_sha256 if completion else None,
            bool(complete),
            not complete,
            rounds,
            reward_gini(
                tuple(
                    (p.participant_id, p.total_units) for p in accumulated.participants
                )
            ),
            reward_gini(
                tuple(
                    (p.participant_id, p.total_units)
                    for p in accumulated.participants
                    if p.participant_id in eligible
                ),
                population="eligible_in_any_included_finalized_round",
            ),
            reward_gini(
                tuple(
                    (p.participant_id, p.basic_units) for p in accumulated.participants
                ),
                population="all_registered_basic_only",
            ),
            reward_gini(
                tuple(
                    (p.participant_id, p.bonus_units) for p in accumulated.participants
                ),
                population="all_registered_bonus_only",
            ),
            tuple(stability),
            tuple(full_stability),
            _risks(accumulated, rounds, audits),
            (
                "verified finalized allocation snapshot",
                "current adapter source checks",
                "exact integer reconciliation",
                "separate component rounding audit",
            ),
        )
        fence = _accumulate_snapshot(
            ledger.read_run_snapshot(identity, include_comparison=include_comparison),
            through_round=accumulated.through_round,
        )
        require(
            fence.content_sha256 == accumulated.content_sha256
            and audits == ledger.audit_events(identity),
            "source ledger changed during fairness analysis",
        )
        # Check source files again as an optimistic freshness fence.
        if terminal_reference is not None:
            current = verify_completion(
                ledger,
                identity,
                adapter,
                terminal_reference=terminal_reference,
                include_comparison=include_comparison,
            )
            require(
                current.content_sha256 == completion.content_sha256,
                "terminal evidence changed during analysis",
            )
        else:
            for a in snapshot.allocations:
                verified = adapter.verify_round(a.request)
                require(
                    type(verified) is VerifiedRound
                    and verified == verified_rounds[a.request.round_id],
                    "round evidence changed during analysis",
                )
                _revalidate(verified)
        final_fence = _accumulate_snapshot(
            ledger.read_run_snapshot(identity, include_comparison=include_comparison),
            through_round=accumulated.through_round,
        )
        require(
            final_fence.content_sha256 == accumulated.content_sha256
            and audits == ledger.audit_events(identity),
            "source ledger changed at final fairness fence",
        )
        return FairnessAnalysis(identity, "verified_descriptive", report, ())
    except (Exception, KeyboardInterrupt) as exc:
        return FairnessAnalysis(
            identity, "held", None, (str(exc) or type(exc).__name__,)
        )
