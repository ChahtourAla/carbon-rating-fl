"""Pure descriptive metrics. Synthetic inputs confer no evidence verification.

Fractions stay exact. Only final square roots (Spearman and standard deviation)
use deterministic Decimal arithmetic with 40 significant digits, saved as text.
No overall fairness score or scientific acceptance threshold is defined.
"""

from dataclasses import dataclass, field
from decimal import ROUND_HALF_EVEN, Context, Decimal, localcontext
from fractions import Fraction

from .rounding import largest_remainder
from .schema import integer, require, text


def _pairs(values, *, nonnegative=False):
    require(type(values) is tuple, "metric inputs must be an immutable tuple")
    result = {}
    for entry in values:
        require(type(entry) is tuple and len(entry) == 2, "invalid metric entry")
        participant, value = entry
        text(participant, "participant ID")
        require(participant not in result, "duplicate metric participant")
        require(type(value) in (int, Fraction), "metric requires exact numbers")
        require(not nonnegative or value >= 0, "negative metric amount")
        result[participant] = Fraction(value)
    return tuple(sorted(result.items()))


def _sqrt_text(value):
    with localcontext(Context(prec=40, rounding=ROUND_HALF_EVEN)):
        return str((Decimal(value.numerator) / Decimal(value.denominator)).sqrt())


@dataclass(frozen=True, slots=True)
class RewardGini:
    population: str
    amounts: tuple[tuple[str, Fraction], ...]
    standard: Fraction | None
    normalized: Fraction | None
    availability: str
    definition: str = "sum(abs(ri-rj))/(2*N*sum(r)); normalized=N/(N-1)*standard"
    limitation: str = (
        "Inequality alone does not establish fairness; retained funds are excluded."
    )
    participant_count: int = field(init=False)

    def __post_init__(self):
        object.__setattr__(self, "participant_count", len(self.amounts))


def reward_gini(amounts, *, population="all_registered"):
    """Include verified zeros; missing values must never be supplied as zeros."""
    text(population, "population")
    amounts = _pairs(amounts, nonnegative=True)
    n, total = len(amounts), sum((v for _, v in amounts), Fraction())
    if not n or not total:
        return RewardGini(
            population,
            amounts,
            None,
            None,
            "no_participants" if not n else "No rewards distributed",
        )
    ordered = sorted(v for _, v in amounts)
    standard = sum(
        ((2 * i - n - 1) * v for i, v in enumerate(ordered, 1)), Fraction()
    ) / (n * total)
    normalized = Fraction(n, n - 1) * standard if n > 1 else Fraction()
    return RewardGini(
        population,
        amounts,
        standard,
        normalized,
        "available" if n > 1 else "single_participant_convention",
    )


def _ranks(values):
    ordered = sorted(values.items(), key=lambda item: (item[1], item[0]))
    ranks, start = {}, 0
    while start < len(ordered):
        end = start + 1
        while end < len(ordered) and ordered[end][1] == ordered[start][1]:
            end += 1
        rank = Fraction(start + 1 + end, 2)
        for participant, _ in ordered[start:end]:
            ranks[participant] = rank
        start = end
    return ranks


@dataclass(frozen=True, slots=True)
class RankAlignment:
    population: str
    inputs: tuple[tuple[str, Fraction, Fraction], ...]
    ranks: tuple[tuple[str, Fraction, Fraction], ...]
    spearman: str | None
    availability: str
    concordant_pairs: int
    discordant_pairs: int
    tied_pairs: int
    definition: str = (
        "Pearson correlation of exact average ranks; final Decimal precision=40"
    )
    limitation: str = "Alignment can follow by construction; it does not validate contribution accuracy or attack resistance."
    participant_count: int = field(init=False)

    def __post_init__(self):
        object.__setattr__(self, "participant_count", len(self.inputs))


def rank_alignment(contributions, rewards, *, population="all_registered"):
    left, right = dict(_pairs(contributions)), dict(_pairs(rewards, nonnegative=True))
    require(left.keys() == right.keys(), "alignment populations differ")
    ids = tuple(sorted(left))
    x, y = _ranks(left), _ranks(right)
    concordant = discordant = tied = 0
    for i, a in enumerate(ids):
        for b in ids[i + 1 :]:
            product = (left[a] - left[b]) * (right[a] - right[b])
            concordant += product > 0
            discordant += product < 0
            tied += product == 0
    n = len(ids)
    mean = Fraction(n + 1, 2)
    xx = sum(((x[p] - mean) ** 2 for p in ids), Fraction())
    yy = sum(((y[p] - mean) ** 2 for p in ids), Fraction())
    xy = sum(((x[p] - mean) * (y[p] - mean) for p in ids), Fraction())
    reason = (
        "available"
        if n > 1 and xx and yy
        else "too_few_participants"
        if n < 2
        else "constant_ranks"
    )
    value = None
    if reason == "available":
        with localcontext(Context(prec=40, rounding=ROUND_HALF_EVEN)):
            magnitude = Decimal(_sqrt_text(xy * xy / (xx * yy)))
            value = str(-magnitude if xy < 0 else magnitude)
    return RankAlignment(
        population,
        tuple((p, left[p], right[p]) for p in ids),
        tuple((p, x[p], y[p]) for p in ids),
        value,
        reason,
        concordant,
        discordant,
        tied,
    )


@dataclass(frozen=True, slots=True)
class ShareDifference:
    population: str
    shares: tuple[tuple[str, Fraction, Fraction, Fraction], ...]
    total_variation: Fraction | None
    availability: str
    definition: str = (
        "half the sum of absolute contribution-share minus payment-share differences"
    )
    limitation: str = "Basic support deliberately makes total rewards differ from contribution shares."


def share_difference(scores, amounts, *, population="all_registered"):
    scores, amounts = (
        dict(_pairs(scores, nonnegative=True)),
        dict(_pairs(amounts, nonnegative=True)),
    )
    require(scores.keys() == amounts.keys(), "share populations differ")
    a, b = sum(scores.values(), Fraction()), sum(amounts.values(), Fraction())
    if not a or not b:
        return ShareDifference(population, (), None, "no_positive_scores_or_payments")
    shares = tuple(
        (p, scores[p] / a, amounts[p] / b, scores[p] / a - amounts[p] / b)
        for p in sorted(scores)
    )
    return ShareDifference(
        population,
        shares,
        sum((abs(s[3]) for s in shares), Fraction()) / 2,
        "available",
    )


@dataclass(frozen=True, slots=True)
class TreatmentInput:
    participant_id: str
    basic_eligible: bool
    bonus_eligible: bool
    bonus_score: Fraction
    basic_units: int
    bonus_units: int

    def __post_init__(self):
        text(self.participant_id, "participant ID")
        require(
            type(self.basic_eligible) is bool and type(self.bonus_eligible) is bool,
            "unresolved eligibility",
        )
        require(
            type(self.bonus_score) is Fraction and self.bonus_score >= 0,
            "invalid payable score",
        )
        integer(self.basic_units, "basic units")
        integer(self.bonus_units, "bonus units")


@dataclass(frozen=True, slots=True)
class TreatmentLine:
    participant_id: str
    intended_basic: Fraction
    intended_bonus: Fraction
    actual_basic: int
    actual_bonus: int
    basic_adjustment: Fraction
    bonus_adjustment: Fraction
    follows_recorded_rounding: bool


@dataclass(frozen=True, slots=True)
class TreatmentGroup:
    basic_eligible: bool
    bonus_eligible: bool
    bonus_score: Fraction
    lines: tuple[TreatmentLine, ...]

    @property
    def size(self):
        return len(self.lines)


@dataclass(frozen=True, slots=True)
class EqualTreatment:
    groups: tuple[TreatmentGroup, ...]
    violations: tuple[str, ...]
    follows_rule: bool
    basic_order: tuple[str, ...]
    bonus_order: tuple[str, ...]
    definition: str = "Equal component entitlements, checked against recorded largest-remainder orders separately"
    limitation: str = "Component rounding may differ by one unit; no combined-payment one-unit assumption."


def equal_treatment(
    lines, *, basic_pool_units, bonus_pool_units, basic_order, bonus_order
):
    """Audit existing component pools; never choose a split or allocate rewards."""
    require(
        type(lines) is tuple and all(type(p) is TreatmentInput for p in lines),
        "invalid treatment inputs",
    )
    ids = tuple(p.participant_id for p in lines)
    require(len(ids) == len(set(ids)), "duplicate treatment participant")
    for p in lines:
        p.__post_init__()
    integer(basic_pool_units, "basic pool")
    integer(bonus_pool_units, "bonus pool")
    by_id = {p.participant_id: p for p in lines}
    eligible = {p.participant_id for p in lines if p.basic_eligible}
    require(
        type(basic_order) is tuple
        and len(set(basic_order)) == len(basic_order)
        and set(basic_order) == eligible,
        "invalid recorded basic order",
    )
    require(
        type(bonus_order) is tuple
        and len(set(bonus_order)) == len(bonus_order)
        and set(bonus_order) == eligible,
        "invalid recorded bonus order",
    )
    basic_expected = dict(
        largest_remainder(basic_pool_units, dict.fromkeys(basic_order, 1), basic_order)
    )
    total_score = sum(
        (p.bonus_score for p in lines if p.basic_eligible and p.bonus_eligible),
        Fraction(),
    )
    weights = {
        p: by_id[p].bonus_score if by_id[p].bonus_eligible else Fraction()
        for p in bonus_order
    }
    bonus_expected = dict(largest_remainder(bonus_pool_units, weights, bonus_order))
    groups, violations = {}, []
    for p in sorted(lines, key=lambda p: p.participant_id):
        basic = (
            Fraction(basic_pool_units, len(eligible))
            if p.basic_eligible
            else Fraction()
        )
        bonus = (
            bonus_pool_units * p.bonus_score / total_score
            if p.basic_eligible and p.bonus_eligible and total_score
            else Fraction()
        )
        follows = p.basic_units == basic_expected.get(
            p.participant_id, 0
        ) and p.bonus_units == bonus_expected.get(p.participant_id, 0)
        if not follows:
            violations.append(p.participant_id)
        item = TreatmentLine(
            p.participant_id,
            basic,
            bonus,
            p.basic_units,
            p.bonus_units,
            p.basic_units - basic,
            p.bonus_units - bonus,
            follows,
        )
        groups.setdefault(
            (p.basic_eligible, p.bonus_eligible, p.bonus_score), []
        ).append(item)
    return EqualTreatment(
        tuple(
            TreatmentGroup(*key, tuple(value)) for key, value in sorted(groups.items())
        ),
        tuple(violations),
        not violations,
        basic_order,
        bonus_order,
    )


@dataclass(frozen=True, slots=True)
class StabilityPoint:
    round_id: int
    units: int
    budget_units: int
    allocated_units: int

    def __post_init__(self):
        integer(self.round_id, "round", 1)
        for amount in (self.units, self.budget_units, self.allocated_units):
            integer(amount, "stability amount")
        require(
            self.units <= self.allocated_units <= self.budget_units,
            "invalid stability denominator",
        )


@dataclass(frozen=True, slots=True)
class ShareStability:
    denominator: str
    shares: tuple[tuple[int, Fraction | None], ...]
    changes: tuple[tuple[int, int, Fraction], ...]
    mean: Fraction | None
    variance: Fraction | None
    standard_deviation: str | None
    mean_absolute_change: Fraction | None
    largest_increase: Fraction | None
    largest_decrease: Fraction | None
    definition: str = "Population variance of available shares; changes only for adjacent verified round IDs"
    finalized_round_count: int = field(init=False)
    defined_sample_count: int = field(init=False)
    undefined_round_ids: tuple[int, ...] = field(init=False)
    availability: str = field(init=False)
    change_availability: str = field(init=False)

    def __post_init__(self):
        undefined = tuple(r for r, value in self.shares if value is None)
        count = len(self.shares) - len(undefined)
        object.__setattr__(self, "finalized_round_count", len(self.shares))
        object.__setattr__(self, "defined_sample_count", count)
        object.__setattr__(self, "undefined_round_ids", undefined)
        object.__setattr__(
            self,
            "availability",
            "no_rounds"
            if not self.shares
            else "zero_denominators"
            if not count
            else "available_with_undefined_rounds"
            if undefined
            else "available",
        )
        object.__setattr__(
            self,
            "change_availability",
            "available" if self.changes else "no_consecutive_defined_pairs",
        )


@dataclass(frozen=True, slots=True)
class RewardStability:
    participant_id: str
    scope: str
    points: tuple[StabilityPoint, ...]
    missing_round_ids: tuple[int, ...]
    complete_observed_sequence: bool
    full_budget: ShareStability
    distributed_budget: ShareStability
    limitation: str = "Observed volatility is not proof of unfairness; full-run includes the Round 1 policy change."
    finalized_round_count: int = field(init=False)

    def __post_init__(self):
        object.__setattr__(self, "finalized_round_count", len(self.points))


def _stability_view(points, denominator):
    shares = tuple(
        (
            p.round_id,
            Fraction(p.units, getattr(p, denominator))
            if getattr(p, denominator)
            else None,
        )
        for p in points
    )
    defined = tuple(v for _, v in shares if v is not None)
    mean = sum(defined, Fraction()) / len(defined) if defined else None
    variance = (
        sum(((v - mean) ** 2 for v in defined), Fraction()) / len(defined)
        if defined
        else None
    )
    changes = tuple(
        (a, b, y - x)
        for (a, x), (b, y) in zip(shares, shares[1:])
        if b == a + 1 and x is not None and y is not None
    )
    return ShareStability(
        denominator,
        shares,
        changes,
        mean,
        variance,
        _sqrt_text(variance) if variance is not None else None,
        sum((abs(v) for _, _, v in changes), Fraction()) / len(changes)
        if changes
        else None,
        max((v for _, _, v in changes if v > 0), default=None),
        min((v for _, _, v in changes if v < 0), default=None),
    )


def reward_stability(participant_id, points, *, adaptive_only=True, through_round=None):
    text(participant_id, "participant ID")
    require(
        type(points) is tuple and all(type(p) is StabilityPoint for p in points),
        "invalid stability series",
    )
    for p in points:
        p.__post_init__()
    require(
        len({p.round_id for p in points}) == len(points), "duplicate stability round"
    )
    require(type(adaptive_only) is bool, "invalid stability scope")
    points = tuple(
        sorted(
            (p for p in points if not adaptive_only or p.round_id >= 2),
            key=lambda p: p.round_id,
        )
    )
    horizon = (
        max((p.round_id for p in points), default=0)
        if through_round is None
        else through_round
    )
    integer(horizon, "stability horizon")
    require(not points or horizon >= points[-1].round_id, "horizon hides rounds")
    missing = tuple(
        r
        for r in range(2 if adaptive_only else 1, horizon + 1)
        if r not in {p.round_id for p in points}
    )
    return RewardStability(
        participant_id,
        "adaptive_primary" if adaptive_only else "full_run_secondary",
        points,
        missing,
        not missing and bool(points),
        _stability_view(points, "budget_units"),
        _stability_view(points, "allocated_units"),
    )
