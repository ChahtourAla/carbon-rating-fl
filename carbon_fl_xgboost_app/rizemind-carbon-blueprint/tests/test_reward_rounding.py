import unittest
from decimal import Decimal, localcontext
from fractions import Fraction

from src.rewards.rounding import (
    from_smallest_units,
    largest_remainder,
    tie_break_order,
    to_smallest_units,
)
from src.rewards.schema import RewardValidationError


class RewardRoundingTests(unittest.TestCase):
    order = ("calyx", "bezero", "sylvera")

    def split(self, budget):
        return dict(largest_remainder(budget, dict.fromkeys(self.order, 1), self.order))

    def test_exact_division(self):
        self.assertEqual(list(self.split(99).values()), [33, 33, 33])

    def test_reference_remainder(self):
        self.assertEqual(list(self.split(10000).values()), [3334, 3333, 3333])

    def test_budget_smaller_than_population(self):
        self.assertEqual(list(self.split(2).values()), [1, 1, 0])

    def test_zero_budget(self):
        self.assertEqual(list(self.split(0).values()), [0, 0, 0])
        self.assertEqual(largest_remainder(0, {}, ()), ())

    def test_large_budget_no_decimal_context_loss(self):
        budget = 10**100 + 1
        with localcontext() as context:
            context.prec = 2
            self.assertEqual(sum(self.split(budget).values()), budget)
            amount = from_smallest_units(budget, Decimal("0.01"))
            self.assertEqual(to_smallest_units(amount, Decimal("0.01")), budget)

    def test_configurable_precision(self):
        for precision in ("1", "0.1", "0.01", "0.001", "0.010"):
            with self.subTest(precision=precision):
                p = Decimal(precision)
                self.assertEqual(to_smallest_units(from_smallest_units(123, p), p), 123)

    def test_invalid_precision(self):
        for p in (
            Decimal(0),
            Decimal(-1),
            Decimal("0.03"),
            Decimal("NaN"),
            Decimal(2),
            0.01,
        ):
            with self.subTest(p=p), self.assertRaises(RewardValidationError):
                to_smallest_units(Decimal(1), p)

    def test_rejects_negative_float_and_boolean_budget(self):
        for value in (-1, 1.0, True):
            with self.subTest(value=value), self.assertRaises(RewardValidationError):
                self.split(value)

    def test_rejects_fractional_smallest_units_and_invalid_amounts(self):
        for value in (Decimal("0.001"), Decimal(-1), Decimal("Infinity"), 1.0):
            with self.subTest(value=value), self.assertRaises(RewardValidationError):
                to_smallest_units(value, Decimal("0.01"))

    def test_repeatability_and_arrival_order(self):
        expected = largest_remainder(7, dict.fromkeys(self.order, 1), self.order)
        self.assertEqual(
            expected,
            largest_remainder(7, dict.fromkeys(reversed(self.order), 1), self.order),
        )

    def test_rotation_uses_sorted_stable_ids(self):
        first = tie_break_order(self.order, 1)
        self.assertEqual(first, ("bezero", "calyx", "sylvera"))
        self.assertEqual(tie_break_order(tuple(reversed(self.order)), 1), first)
        self.assertEqual(tie_break_order(self.order, 2), first[1:] + first[:1])
        self.assertEqual(tie_break_order(self.order, 4), first)
        winners = [
            largest_remainder(
                1, dict.fromkeys(self.order, 1), tie_break_order(self.order, r)
            )[0]
            for r in (1, 2, 3)
        ]
        self.assertEqual(set(a for a, n in winners if n == 1), set(self.order))

    def test_explicit_reference_order(self):
        self.assertEqual(tie_break_order(self.order, 1, self.order), self.order)

    def test_invalid_tie_configuration(self):
        for order in (("calyx",) * 3, ("calyx",), ("unknown", "bezero", "sylvera")):
            with self.subTest(order=order), self.assertRaises(RewardValidationError):
                tie_break_order(self.order, 1, order)
        with self.assertRaises(RewardValidationError):
            tie_break_order(self.order, 0)

    def test_weighted_exact_fraction_distribution(self):
        actual = dict(
            largest_remainder(
                11,
                {"calyx": Fraction(8, 10), "bezero": Decimal("0.1"), "sylvera": 0},
                self.order,
            )
        )
        self.assertEqual(actual, {"calyx": 10, "bezero": 1, "sylvera": 0})

    def test_remainders_take_priority_over_tie_order(self):
        self.assertEqual(
            dict(largest_remainder(2, {"a": 1, "b": 2}, ("a", "b"))), {"a": 1, "b": 1}
        )

    def test_invalid_weights(self):
        for value in (-1, 0.1, True, Decimal("NaN")):
            with self.subTest(value=value), self.assertRaises(RewardValidationError):
                largest_remainder(1, {"a": value}, ("a",))
        with self.assertRaises(RewardValidationError):
            largest_remainder(1, {"a": 0}, ("a",))

    def test_many_exact_sums_and_nonnegative_payments(self):
        for budget in range(101):
            result = largest_remainder(
                budget, {"a": 7, "b": 0, "c": 13}, ("c", "b", "a")
            )
            self.assertEqual(sum(n for _, n in result), budget)
            self.assertTrue(all(type(n) is int and n >= 0 for _, n in result))
