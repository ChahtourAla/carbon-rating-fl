"""Verified, read-only four-policy counterfactual comparison.

The training trajectory, attribution game and selected ledger are fixed. Only
hypothetical allocation rules differ. No monetary record is written anywhere.
"""

from dataclasses import dataclass, field
from decimal import ROUND_HALF_EVEN, Context, Decimal, localcontext
from fractions import Fraction

from .accumulation import _accumulate_snapshot
from .comparison_policies import (
    POLICIES,
    POLICY_IDS,
    ComparisonRound,
    project_policy,
    units_sum,
)
from .fairness import (
    FairnessReport,
    RiskIndicator,
    RoundFairness,
    analyze_fairness,
    describe_distribution,
    describe_risks,
)
from .fairness_metrics import (
    RankAlignment,
    RewardGini,
    RewardStability,
    StabilityPoint,
    rank_alignment,
    reward_gini,
    reward_stability,
)
from .prospective import verification_scope
from .schema import CalculationScope, RunIdentity, require
from .settlement import _digest
from .shapley import _document

LIMITATIONS = (
    "All output is nonpayable comparison research; alternatives are hypothetical, not earned rewards.",
    "The saved adaptive allocation is authoritative; a discrepancy holds the comparison, never overwrites it.",
    "Training, validation and Shapley are fixed; this cannot establish changed effort, model quality or participant behavior under different incentives.",
    "Inequality, alignment, treatment, stability and descriptive risks are separate; no overall score or automatic winner is defined.",
    "No manipulation resistance is demonstrated; Step 16 experiments remain future work.",
    "Controller/adapter administration and pinned evidence remain trusted; hashes do not authenticate honest training or identity.",
    "Files and SQLite cannot share one atomic snapshot; source checks detect observed changes, not all possible later or malicious changes.",
)


@dataclass(frozen=True, slots=True)
class ParticipantSummary:
    participant_id: str
    basic_units: int
    bonus_units: int
    total_units: int
    signed_adaptive_contribution_sum: Fraction | None
    payable_adaptive_score_sum: Fraction | None
    basic_eligible_in_any_round: bool
    bonus_eligible_in_any_adaptive_round: bool


@dataclass(frozen=True, slots=True)
class PolicySummary:
    policy_id: str
    rounds: tuple[ComparisonRound, ...]
    round_fairness: tuple[RoundFairness, ...]
    participants: tuple[ParticipantSummary, ...]
    total_budget_units: int
    total_basic_units: int
    total_bonus_units: int
    total_allocated_units: int
    total_retained_units: int
    payout_rate: Fraction | None
    payout_availability: str
    all_registered_gini: RewardGini
    eligible_only_gini: RewardGini
    basic_only_gini: RewardGini
    bonus_only_gini: RewardGini
    cumulative_signed_vs_total: RankAlignment | None
    cumulative_payable_vs_bonus: RankAlignment | None
    cumulative_alignment_availability: str
    stability: tuple[RewardStability, ...]
    manipulation_indicators: tuple[RiskIndicator, ...]
    reconciled: bool = True
    eligible_population_definition: str = (
        "basic-eligible in any included round, measuring entire included reward"
    )
    cumulative_alignment_definition: str = "sum signed contributions and payable scores over included adaptive rounds; compare to cumulative rewards in this view"
    risk_interpretation: str = "Indicators describe this policy's computed allocation, not observed strategic behavior or real payments. Source contribution histories and ledger incidents remain the same facts."
    allocation_context: str = field(init=False)
    participant_count: int = field(init=False)
    included_round_count: int = field(init=False)

    def __post_init__(self):
        object.__setattr__(
            self,
            "allocation_context",
            "selected_factual_records"
            if self.policy_id == "adaptive"
            else "counterfactual_with_common_factual_round1",
        )
        object.__setattr__(self, "participant_count", len(self.participants))
        object.__setattr__(self, "included_round_count", len(self.rounds))
        require(
            self.policy_id in POLICY_IDS and self.reconciled is True,
            "invalid policy summary",
        )
        require(
            self.total_basic_units + self.total_bonus_units
            == self.total_allocated_units
            and self.total_allocated_units + self.total_retained_units
            == self.total_budget_units,
            "summary budget mismatch",
        )
        require(
            units_sum(p.total_units for p in self.participants)
            == self.total_allocated_units,
            "participant summary mismatch",
        )


@dataclass(frozen=True, slots=True)
class PolicyDifference:
    policy_id: str
    participant_reward_units: tuple[tuple[str, int], ...]
    allocated_units: int
    retained_units: int
    standard_reward_gini: Fraction | None
    normalized_reward_gini: Fraction | None
    signed_alignment: str | None
    stability_variance: tuple[tuple[str, Fraction | None, Fraction | None], ...]
    unavailable_reasons: tuple[str, ...]
    direction: str = "alternative minus adaptive; no preferred sign implied"


@dataclass(frozen=True, slots=True)
class ComparisonView:
    name: str
    status: str
    included_round_ids: tuple[int, ...]
    policies: tuple[PolicySummary, ...]
    differences_from_adaptive: tuple[PolicyDifference, ...]
    provisional: bool
    reasons: tuple[str, ...]

    def __post_init__(self):
        require(self.status in ("available", "unavailable"), "invalid view status")
        require(
            tuple(p.policy_id for p in self.policies)
            == (POLICY_IDS if self.status == "available" else ()),
            "view must compare all four policies or none",
        )
        require(
            all(
                tuple(r.request.round_id for r in p.rounds) == self.included_round_ids
                for p in self.policies
            ),
            "policies use different round sets",
        )


@dataclass(frozen=True, slots=True)
class ComparisonReport:
    source: FairnessReport
    definitions: tuple
    mode: str
    primary: ComparisonView
    secondary: ComparisonView
    scope: CalculationScope = CalculationScope.COMPARISON
    nonpayable: bool = True
    schema_version: str = "four_policy_report_v1"
    trust_limitations: tuple[str, ...] = LIMITATIONS
    provisional: bool = field(init=False)

    def __post_init__(self):
        object.__setattr__(
            self,
            "provisional",
            self.source.provisional
            or any(
                view.provisional
                for view in (self.primary, self.secondary)
                if view.status == "available"
            ),
        )
        require(
            self.scope is CalculationScope.COMPARISON
            and self.nonpayable is True
            and self.schema_version == "four_policy_report_v1"
            and self.definitions == POLICIES,
            "comparison cannot become a selected-policy entitlement",
        )
        require(
            self.mode in ("require_complete", "common_finalized"),
            "invalid comparison mode",
        )

    @property
    def identity(self):
        return self.source.identity

    def to_dict(self):
        return _document(self)

    @property
    def content_sha256(self):
        return _digest(self.to_dict())


@dataclass(frozen=True, slots=True)
class ComparisonAnalysis:
    identity: RunIdentity
    status: str
    report: ComparisonReport | None
    reasons: tuple[str, ...]

    def __post_init__(self):
        require(
            self.status in ("verified_nonpayable_comparison", "held"),
            "invalid comparison status",
        )
        require(
            (self.report is not None)
            == (self.status == "verified_nonpayable_comparison"),
            "held comparison cannot publish finalized results",
        )


def _round_fairness(r):
    return describe_distribution(
        round_id=r.request.round_id,
        allocation_sha256=r.content_sha256,
        evidence_reference=r.request.evidence_reference,
        attribution_sha256=r.source_attribution_sha256,
        method=r.method,
        budget_units=r.budget_units,
        retained_units=r.retained_units,
        lines=r.lines,
        basic_order=r.basic_order,
        bonus_order=r.bonus_order,
        exact_basic_pool_units=r.exact_basic_units,
        exact_bonus_pool_units=r.exact_bonus_units,
    )


def _summary(policy_id, records, factual, audits, *, full_run):
    rows = tuple(_round_fairness(r) for r in records)
    adaptive = tuple(r for r in records if r.request.round_id >= 2)
    ids = records[0].request.registry.ids
    participants = []
    stability = []
    for pid in ids:
        all_lines = tuple(
            next(p for p in r.lines if p.participant_id == pid) for r in records
        )
        adaptive_lines = tuple(
            next(p for p in r.lines if p.participant_id == pid) for r in adaptive
        )
        basic, bonus = (
            units_sum(p.basic_units for p in all_lines),
            units_sum(p.bonus_units for p in all_lines),
        )
        participants.append(
            ParticipantSummary(
                pid,
                basic,
                bonus,
                units_sum((basic, bonus)),
                sum((p.signed_value for p in adaptive_lines), Fraction())
                if adaptive
                else None,
                sum((p.bonus_score for p in adaptive_lines), Fraction())
                if adaptive
                else None,
                any(p.basic_eligible for p in all_lines),
                any(p.bonus_eligible for p in adaptive_lines),
            )
        )
        stability.append(
            reward_stability(
                pid,
                tuple(
                    StabilityPoint(
                        r.request.round_id,
                        p.total_units,
                        r.budget_units,
                        r.allocated_units,
                    )
                    for r, p in zip(records, all_lines)
                ),
                adaptive_only=not full_run,
                through_round=factual.accumulation.through_round,
            )
        )
    participants = tuple(participants)
    budget, basic, bonus, retained = (
        units_sum(getattr(r, name) for r in records)
        for name in (
            "budget_units",
            "basic_pool_units",
            "bonus_pool_units",
            "retained_units",
        )
    )
    allocated = units_sum((basic, bonus))
    risks = describe_risks(
        tuple(p.history for p in factual.accumulation.participants),
        rows,
        audits,
        included_round_ids=tuple(r.request.round_id for r in records),
        missing_round_ids=tuple(
            r for r in factual.accumulation.missing_round_ids if full_run or r >= 2
        ),
        held_rounds=tuple(
            (r, reason)
            for r, reason in factual.accumulation.held_rounds
            if full_run or r >= 2
        ),
    )
    risks += (
        RiskIndicator(
            "policy_eligibility_dependence",
            "requires_future_manipulation_experiment",
            ids,
            tuple(r.request.round_id for r in records),
            tuple(
                (
                    f"round_{r.request.round_id}_basic_eligible",
                    sum(p.basic_eligible for p in r.lines),
                )
                for r in records
            ),
            tuple(r.source_allocation_sha256 for r in records),
            "All policies use the same eligibility evidence. Real-world identity and incentive responses remain untested.",
        ),
    )
    return PolicySummary(
        policy_id,
        records,
        rows,
        participants,
        budget,
        basic,
        bonus,
        allocated,
        retained,
        Fraction(allocated, budget) if budget else None,
        "available" if budget else "zero_budget",
        reward_gini(tuple((p.participant_id, p.total_units) for p in participants)),
        reward_gini(
            tuple(
                (p.participant_id, p.total_units)
                for p in participants
                if p.basic_eligible_in_any_round
            ),
            population="eligible_in_any_included_round",
        ),
        reward_gini(
            tuple((p.participant_id, p.basic_units) for p in participants),
            population="all_registered_basic_only",
        ),
        reward_gini(
            tuple((p.participant_id, p.bonus_units) for p in participants),
            population="all_registered_bonus_only",
        ),
        rank_alignment(
            tuple(
                (p.participant_id, p.signed_adaptive_contribution_sum)
                for p in participants
            ),
            tuple((p.participant_id, p.total_units) for p in participants),
        )
        if adaptive
        else None,
        rank_alignment(
            tuple(
                (p.participant_id, p.payable_adaptive_score_sum)
                for p in participants
                if p.bonus_eligible_in_any_adaptive_round
            ),
            tuple(
                (p.participant_id, p.bonus_units)
                for p in participants
                if p.bonus_eligible_in_any_adaptive_round
            ),
            population="bonus_eligible_in_any_included_adaptive_round",
        )
        if adaptive
        else None,
        "available_subject_to_rank_variance"
        if adaptive
        else "not_applicable_no_adaptive_rounds",
        tuple(stability),
        risks,
    )


def _optional_difference(a, b):
    return a - b if a is not None and b is not None else None


def _rank_difference(a, b):
    if a is None or b is None or a.spearman is None or b.spearman is None:
        return None
    with localcontext(Context(prec=40, rounding=ROUND_HALF_EVEN)):
        return str(Decimal(a.spearman) - Decimal(b.spearman))


def _difference(alternative, selected):
    require(
        tuple(p.participant_id for p in alternative.participants)
        == tuple(p.participant_id for p in selected.participants),
        "difference populations do not match",
    )
    standard = _optional_difference(
        alternative.all_registered_gini.standard, selected.all_registered_gini.standard
    )
    normalized = _optional_difference(
        alternative.all_registered_gini.normalized,
        selected.all_registered_gini.normalized,
    )
    alignment = _rank_difference(
        alternative.cumulative_signed_vs_total, selected.cumulative_signed_vs_total
    )
    return PolicyDifference(
        alternative.policy_id,
        tuple(
            (p.participant_id, p.total_units - q.total_units)
            for p, q in zip(alternative.participants, selected.participants)
        ),
        alternative.total_allocated_units - selected.total_allocated_units,
        alternative.total_retained_units - selected.total_retained_units,
        standard,
        normalized,
        alignment,
        tuple(
            (
                p.participant_id,
                _optional_difference(p.full_budget.variance, q.full_budget.variance),
                _optional_difference(
                    p.distributed_budget.variance, q.distributed_budget.variance
                ),
            )
            for p, q in zip(alternative.stability, selected.stability)
        ),
        (
            ()
            if standard is not None
            else ("reward_gini_unavailable_for_one_or_both_policies",)
        )
        + (
            ()
            if alignment is not None
            else ("alignment_unavailable_for_one_or_both_policies",)
        ),
    )


def _view(name, records, source, audits, *, full_run):
    if not records or (full_run and records[0][0].request.round_id != 1):
        return ComparisonView(
            name,
            "unavailable",
            (),
            (),
            (),
            True,
            ("missing_round1" if full_run else "no_finalized_adaptive_rounds",),
        )
    summaries = tuple(
        _summary(
            pid, tuple(row[i] for row in records), source, audits, full_run=full_run
        )
        for i, pid in enumerate(POLICY_IDS)
    )
    rounds = tuple(row[0].request.round_id for row in records)
    gaps = tuple(
        r for r in source.accumulation.missing_round_ids if full_run or r >= 2
    ) + tuple(r for r, _ in source.accumulation.held_rounds if full_run or r >= 2)
    return ComparisonView(
        name,
        "available",
        rounds,
        summaries,
        tuple(_difference(p, summaries[-1]) for p in summaries[:-1]),
        source.provisional or bool(gaps),
        ("common_finalized_rounds_only",) if gaps else (),
    )


@verification_scope()
def compare_policies(
    ledger,
    identity,
    adapter,
    *,
    terminal_reference=None,
    mode="require_complete",
    through_round=None,
    expected_snapshot_sha256=None,
):
    """Use one currently verified selected run; all alternatives stay in memory.

    require_complete holds on a known adaptive-round gap. common_finalized uses
    the same verified available round set for every policy and reports the gaps.
    A missing Round 1 only makes the full-run secondary view unavailable.
    """
    require(type(identity) is RunIdentity, "explicit source run identity required")
    try:
        require(
            identity.scope is CalculationScope.SIMULATION,
            "selected source must be simulation, not a comparison or entitlement",
        )
        require(
            mode in ("require_complete", "common_finalized"),
            "unsupported comparison mode",
        )
        checked = analyze_fairness(
            ledger,
            identity,
            adapter,
            terminal_reference=terminal_reference,
            through_round=through_round,
            expected_snapshot_sha256=expected_snapshot_sha256,
        )
        require(
            checked.report is not None,
            "source analysis held: " + "; ".join(checked.reasons),
        )
        source = checked.report
        snapshot = ledger.read_run_snapshot(identity)
        require(
            _accumulate_snapshot(
                snapshot, through_round=source.accumulation.through_round
            ).content_sha256
            == source.ledger_snapshot_sha256,
            "ledger changed before comparison",
        )
        audits = ledger.audit_events(identity)
        require(
            _digest(_document(audits)) == source.audit_snapshot_sha256,
            "audit sources changed before comparison",
        )
        gaps = tuple(
            r for r in source.accumulation.missing_round_ids if r >= 2
        ) + tuple(r for r, _ in source.accumulation.held_rounds if r >= 2)
        require(
            mode == "common_finalized" or not gaps,
            "required adaptive round allocations missing or held; use explicit common_finalized mode for provisional research",
        )
        records = []
        for stored, factual in zip(snapshot.allocations, source.rounds):
            row = tuple(
                project_policy(stored.allocation, pid, request=stored.request)
                for pid in POLICY_IDS
            )
            require(
                all(r.source_allocation_sha256 == stored.content_hash for r in row),
                "comparison source hash differs from ledger",
            )
            require(
                row[-1].lines == factual.lines
                and row[-1].budget_units == factual.budget_units
                and row[-1].retained_units == factual.retained_units,
                "adaptive comparison does not exactly match selected allocation",
            )
            records.append(row)
        records = tuple(records)
        report = ComparisonReport(
            source,
            POLICIES,
            mode,
            _view(
                "adaptive_rounds_primary",
                tuple(row for row in records if row[0].request.round_id >= 2),
                source,
                audits,
                full_run=False,
            ),
            _view(
                "common_round1_full_run_secondary",
                records,
                source,
                audits,
                full_run=True,
            ),
        )
        final = analyze_fairness(
            ledger,
            identity,
            adapter,
            terminal_reference=terminal_reference,
            through_round=through_round,
        )
        require(
            final.report is not None
            and final.report.content_sha256 == source.content_sha256,
            "source state changed during policy comparison",
        )
        return ComparisonAnalysis(
            identity, "verified_nonpayable_comparison", report, ()
        )
    except (Exception, KeyboardInterrupt) as exc:
        return ComparisonAnalysis(
            identity, "held", None, (str(exc) or type(exc).__name__,)
        )
