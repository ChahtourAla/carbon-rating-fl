"""Exact hypothetical policy projections; no external source verification.

Inputs are existing calculator records. Structural validation is not proof of
training: use comparison.compare_policies for currently verified ledger sources.
No alternative is a finalized allocation or accepted by the reward ledger.
"""

from dataclasses import dataclass, field, replace
from fractions import Fraction

from .allocation import AdaptiveAllocation
from .framework import RoundRequest
from .rounding import largest_remainder
from .schema import CalculationScope, integer, require
from .settlement import _digest
from .shapley import _document
from .storage import MAX_UNITS, StoredLine, _facts, _hash, canonical_record


@dataclass(frozen=True, slots=True)
class PolicyDefinition:
    policy_id: str
    description: str
    no_positive_rule: str
    version: str = "four_policy_comparison_v1"
    round1_rule: str = "identical_saved_round1_equal_allocation"


POLICIES = (
    PolicyDefinition(
        "equal",
        "100% equal basic payments",
        "equal payments; full retention if no basic-eligible recipient",
    ),
    PolicyDefinition(
        "contribution_only", "100% proportional payable-score bonuses", "retain 100%"
    ),
    PolicyDefinition(
        "fixed_20_80",
        "20% equal basic; 80% proportional bonuses",
        "20% basic and 80% retained; full retention if no basic-eligible recipient",
    ),
    PolicyDefinition(
        "adaptive",
        "authoritative saved Version 1: basic=1/5+(1/5*normalized Contribution Gini); never replace",
        "saved 20% basic and 80% retained; full retention if no basic-eligible recipient",
    ),
)
POLICY_IDS = tuple(p.policy_id for p in POLICIES)


def units_sum(values):
    values = tuple(values)
    for value in values:
        integer(value, "comparison smallest units")
    result = sum(values)
    integer(result, "comparison smallest units")
    require(result <= MAX_UNITS, "comparison amount exceeds signed 64-bit range")
    return result


@dataclass(frozen=True, slots=True)
class TheoreticalPayment:
    participant_id: str
    basic_units: Fraction
    bonus_units: Fraction
    basic_rounding_adjustment: Fraction
    bonus_rounding_adjustment: Fraction


@dataclass(frozen=True, slots=True)
class ComparisonRound:
    policy_id: str
    request: RoundRequest
    source_allocation_sha256: str
    source_attribution_sha256: str | None
    source_method: str
    method: str
    factual_selected: bool
    budget_units: int
    exact_basic_units: Fraction
    exact_bonus_units: Fraction
    exact_retained_units: Fraction
    basic_pool_units: int
    bonus_pool_units: int
    retained_units: int
    lines: tuple[StoredLine, ...]
    theoretical_payments: tuple[TheoreticalPayment, ...]
    tie_order: tuple[str, ...]
    basic_order: tuple[str, ...]
    bonus_order: tuple[str, ...]
    pool_order: tuple[str, ...]
    fallback_reason: str | None
    scope: CalculationScope = CalculationScope.COMPARISON
    nonpayable: bool = True
    source_verification: str = "structural_only_until_ledger_workflow_verifies_sources"
    schema_version: str = "comparison_round_v1"
    participant_count: int = field(init=False)
    eligible_count: int = field(init=False)
    allocated_units: int = field(init=False)
    payout_rate: Fraction | None = field(init=False)
    payout_availability: str = field(init=False)
    reconciled: bool = field(init=False)

    def __post_init__(self):
        object.__setattr__(self, "participant_count", len(self.lines))
        object.__setattr__(
            self, "eligible_count", sum(p.basic_eligible for p in self.lines)
        )
        object.__setattr__(
            self, "allocated_units", self.basic_pool_units + self.bonus_pool_units
        )
        object.__setattr__(
            self,
            "payout_rate",
            Fraction(self.allocated_units, self.budget_units)
            if self.budget_units
            else None,
        )
        object.__setattr__(
            self,
            "payout_availability",
            "available" if self.budget_units else "zero_budget",
        )
        object.__setattr__(self, "reconciled", True)
        require(self.policy_id in POLICY_IDS, "unsupported comparison policy")
        self.request.__post_init__()
        require(
            self.scope is CalculationScope.COMPARISON
            and self.nonpayable is True
            and self.schema_version == "comparison_round_v1",
            "comparison cannot create an entitlement",
        )
        require(
            self.factual_selected
            == (self.policy_id == "adaptive" or self.request.round_id == 1),
            "wrong factual/counterfactual label",
        )
        require(
            type(self.lines) is tuple
            and tuple(p.participant_id for p in self.lines)
            == self.request.registry.ids,
            "comparison participant set mismatch",
        )
        for amount in (
            self.budget_units,
            self.basic_pool_units,
            self.bonus_pool_units,
            self.retained_units,
        ):
            units_sum((amount,))
        require(
            units_sum(p.basic_units for p in self.lines) == self.basic_pool_units
            and units_sum(p.bonus_units for p in self.lines) == self.bonus_pool_units
            and self.basic_pool_units + self.bonus_pool_units + self.retained_units
            == self.budget_units,
            "comparison budget reconciliation failed",
        )
        require(
            all(
                type(v) is Fraction and v >= 0
                for v in (
                    self.exact_basic_units,
                    self.exact_bonus_units,
                    self.exact_retained_units,
                )
            )
            and self.exact_basic_units
            + self.exact_bonus_units
            + self.exact_retained_units
            == self.budget_units,
            "invalid exact comparison pools",
        )
        for line in self.lines:
            require(
                line.total_units == line.basic_units + line.bonus_units
                and (line.basic_eligible or line.total_units == 0)
                and (line.bonus_eligible or line.bonus_units == 0),
                "inconsistent comparison line",
            )

    @property
    def content_sha256(self):
        return _digest(self.to_dict())

    def to_dict(self):
        return _document(self)


def project_policy(source, policy_id, *, request=None):
    """Apply one declared policy to a structurally validated calculator result.

    Round 1 always copies the original equal allocation. Adaptive always copies
    the original selected result, whose validator checks the Step 8 formula,
    exact provenance and rounding. This function grants no evidence authority.
    """
    require(
        type(policy_id) is str and policy_id in POLICY_IDS,
        "unsupported comparison policy",
    )
    request, status, method, original, _, _, _ = _facts(source, request)
    require(
        status == "finalized_unpaid",
        "comparison needs finalized source; missing evidence is not zero",
    )
    source_hash = _hash(canonical_record((request, source)))
    original_order = getattr(
        source, "tie_order", getattr(source, "tie_break_order", ())
    )
    eligible = tuple(
        p
        for p in original_order
        if next(x.basic_eligible for x in original if x.participant_id == p)
    )
    budget = source.budget_units
    units_sum((budget,))
    q = {p.participant_id: p.bonus_score for p in original}
    scores = (
        sum((q[p] for p in eligible), Fraction())
        if request.round_id >= 2
        else Fraction()
    )
    copied = request.round_id == 1 or policy_id == "adaptive"
    if request.round_id >= 2:
        require(
            type(source) is AdaptiveAllocation
            and source.source_attribution is not None,
            "adaptive comparison lacks signed Shapley evidence",
        )
    if copied:
        lines = original
        basic_pool, bonus_pool = (
            sum(p.basic_units for p in lines),
            sum(p.bonus_units for p in lines),
        )
        retained = source.retained_units
        exact_basic = (
            source.exact_basic_units if request.round_id >= 2 else Fraction(basic_pool)
        )
        exact_bonus = source.exact_bonus_units if request.round_id >= 2 else Fraction()
        exact_retained = (
            source.exact_retained_units if request.round_id >= 2 else Fraction(retained)
        )
        basic_order = source.basic_order if request.round_id >= 2 else eligible
        bonus_order = source.bonus_order if request.round_id >= 2 else eligible
        pool_order = (
            source.pool_order
            if request.round_id >= 2
            else ("basic",)
            if eligible
            else ("retained",)
        )
        result_method = "common_round1_equal" if request.round_id == 1 else method
        reason = (
            getattr(source, "reason", "no_basic_eligible_participants")
            if method in ("no_eligible", "no_positive_fallback") or not eligible
            else None
        )
    else:
        if not eligible:
            weights, reason = (
                {"retained": Fraction(1)},
                "no_basic_eligible_participants",
            )
        elif policy_id == "equal":
            weights, reason = {"basic": Fraction(1)}, None
        elif policy_id == "contribution_only":
            weights, reason = (
                ({"bonus": Fraction(1)}, None)
                if scores
                else (
                    {"retained": Fraction(1)},
                    "no_positive_payable_scores_retain_all",
                )
            )
        elif scores:
            weights, reason = {"basic": Fraction(1, 5), "bonus": Fraction(4, 5)}, None
        else:
            weights, reason = (
                {"basic": Fraction(1, 5), "retained": Fraction(4, 5)},
                "no_positive_payable_scores_20_basic_80_retained",
            )
        pool_order = tuple(weights)
        pools = dict(largest_remainder(budget, weights, pool_order))
        basic_pool, bonus_pool, retained = (
            pools.get(p, 0) for p in ("basic", "bonus", "retained")
        )
        exact_basic, exact_bonus, exact_retained = (
            budget * weights.get(p, Fraction()) for p in ("basic", "bonus", "retained")
        )
        basic_order = eligible
        offset = basic_pool % len(eligible) if eligible else 0
        bonus_order = eligible[offset:] + eligible[:offset]
        basic = dict(
            largest_remainder(basic_pool, dict.fromkeys(basic_order, 1), basic_order)
        )
        bonus = dict(
            largest_remainder(bonus_pool, {p: q[p] for p in bonus_order}, bonus_order)
        )
        lines = tuple(
            replace(
                p,
                basic_units=basic.get(p.participant_id, 0),
                bonus_units=bonus.get(p.participant_id, 0),
                total_units=basic.get(p.participant_id, 0)
                + bonus.get(p.participant_id, 0),
            )
            for p in original
        )
        result_method = policy_id
    ideals = tuple(
        TheoreticalPayment(
            p.participant_id,
            exact_basic / len(eligible) if p.basic_eligible else Fraction(),
            exact_bonus * q[p.participant_id] / scores
            if p.bonus_eligible and scores
            else Fraction(),
            p.basic_units
            - (exact_basic / len(eligible) if p.basic_eligible else Fraction()),
            p.bonus_units
            - (
                exact_bonus * q[p.participant_id] / scores
                if p.bonus_eligible and scores
                else Fraction()
            ),
        )
        for p in lines
    )
    return ComparisonRound(
        policy_id,
        request,
        source_hash,
        source.attribution_sha256 if request.round_id >= 2 else None,
        method,
        result_method,
        copied,
        budget,
        exact_basic,
        exact_bonus,
        exact_retained,
        basic_pool,
        bonus_pool,
        retained,
        lines,
        ideals,
        original_order,
        basic_order,
        bonus_order,
        pool_order,
        reason,
    )
