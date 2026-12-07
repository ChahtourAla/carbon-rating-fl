"""Exact smallest-unit conversion and deterministic largest remainders."""

from decimal import Decimal
from fractions import Fraction
from typing import Mapping

from .schema import integer, require, text, validate_precision


def to_smallest_units(amount: Decimal, precision: Decimal) -> int:
    validate_precision(precision)
    require(
        type(amount) is Decimal and amount.is_finite() and amount >= 0,
        "amount must be a finite nonnegative Decimal",
    )
    units = Fraction(amount) / Fraction(precision)
    require(units.denominator == 1, "amount is not an exact multiple of precision")
    return units.numerator


def from_smallest_units(units: int, precision: Decimal) -> Decimal:
    integer(units, "units")
    validate_precision(precision)
    # Construct directly to avoid Decimal context rounding on large budgets.
    exponent = precision.as_tuple().exponent + len(precision.as_tuple().digits) - 1
    return Decimal((0, tuple(map(int, str(units))), exponent))


def tie_break_order(
    agency_ids: tuple[str, ...],
    round_id: int,
    reference_order: tuple[str, ...] | None = None,
) -> tuple[str, ...]:
    integer(round_id, "round_id", 1)
    require(
        type(agency_ids) is tuple and len(set(agency_ids)) == len(agency_ids),
        "agency IDs must be a unique tuple",
    )
    for agency in agency_ids:
        text(agency, "agency ID")
    if reference_order is not None:
        require(
            type(reference_order) is tuple
            and len(reference_order) == len(agency_ids)
            and set(reference_order) == set(agency_ids),
            "invalid reference tie order",
        )
        return reference_order
    ordered = tuple(sorted(agency_ids))
    if not ordered:
        return ()
    offset = (round_id - 1) % len(ordered)
    return ordered[offset:] + ordered[:offset]


def largest_remainder(
    budget_units: int,
    weights: Mapping[str, int | Decimal | Fraction],
    order: tuple[str, ...],
) -> tuple[tuple[str, int], ...]:
    """Return exact integer allocations in declared order, never arrival order."""
    integer(budget_units, "budget_units")
    require(
        type(order) is tuple
        and len(order) == len(set(order))
        and set(order) == set(weights),
        "tie order must cover weights exactly",
    )
    exact = {}
    for agency in order:
        text(agency, "agency ID")
        value = weights[agency]
        require(
            type(value) in (int, Decimal, Fraction), "weights must be exact numbers"
        )
        if type(value) is Decimal:
            require(value.is_finite(), "weight must be finite")
        exact[agency] = Fraction(value)
        require(exact[agency] >= 0, "weights cannot be negative")
    total = sum(exact.values(), Fraction())
    require(total > 0 or budget_units == 0, "positive budget requires positive weights")
    ideals = {
        a: budget_units * exact[a] / total if total else Fraction() for a in order
    }
    paid = {a: v.numerator // v.denominator for a, v in ideals.items()}
    priority = {a: i for i, a in enumerate(order)}
    ranked = sorted(order, key=lambda a: (-(ideals[a] - paid[a]), priority[a]))
    for agency in ranked[: budget_units - sum(paid.values())]:
        paid[agency] += 1
    require(sum(paid.values()) == budget_units, "rounding did not reconcile")
    return tuple((a, paid[a]) for a in order)
