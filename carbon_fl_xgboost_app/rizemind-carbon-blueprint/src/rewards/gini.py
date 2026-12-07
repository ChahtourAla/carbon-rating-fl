"""Exact nonnegative Contribution Gini; no models, payments, or Reward Gini."""

from dataclasses import dataclass
from fractions import Fraction

from .schema import require, text


def _values(scores):
    require(type(scores) is tuple, "scores must be an immutable tuple")
    parsed = {}
    for item in scores:
        require(type(item) is tuple and len(item) == 2, "invalid score entry")
        participant, value = item
        text(participant, "participant ID")
        require(participant not in parsed, "duplicate Gini participant")
        require(
            type(value) in (Fraction, int) and value >= 0,
            "Gini requires exact nonnegative scores",
        )
        parsed[participant] = Fraction(value)
    return tuple(sorted(parsed.items()))


def _measure(scores):
    n = len(scores)
    total = sum((q for _, q in scores), Fraction())
    if not n:
        return None, None, "no_eligible_participants"
    if not total:
        return None, None, "no_positive_payable_scores"
    if n == 1:
        return Fraction(), Fraction(), "single_positive_participant_convention"
    # Sorted form of the double absolute-difference sum, O(N log N).
    ordered = sorted(q for _, q in scores)
    standard = sum(
        ((2 * i - n - 1) * q for i, q in enumerate(ordered, 1)), Fraction()
    ) / (n * total)
    normalized = Fraction(n, n - 1) * standard
    require(0 <= standard <= normalized <= 1, "invalid Contribution Gini bounds")
    return standard, normalized, "available"


@dataclass(frozen=True, slots=True)
class ContributionGini:
    scores: tuple[tuple[str, Fraction], ...]
    standard: Fraction | None
    normalized: Fraction | None
    reason: str

    @property
    def population(self) -> tuple[str, ...]:
        return tuple(p for p, _ in self.scores)

    def __post_init__(self):
        require(
            self.scores == _values(self.scores)
            and all(type(q) is Fraction for _, q in self.scores),
            "Gini scores must be canonical exact fractions",
        )
        require(
            (self.standard, self.normalized, self.reason) == _measure(self.scores),
            "inconsistent Contribution Gini",
        )
        require(
            all(
                value is None or type(value) is Fraction
                for value in (self.standard, self.normalized)
            ),
            "Gini must be exact or unavailable",
        )


def contribution_gini(
    scores: tuple[tuple[str, Fraction | int], ...],
) -> ContributionGini:
    """The caller selects the verified basic-eligible population, including zeros.

    Exact integers are converted losslessly. Floats, Decimal, negatives, missing
    values and duplicate IDs are rejected. This math function grants no eligibility.
    """
    parsed = _values(scores)
    return ContributionGini(parsed, *_measure(parsed))
