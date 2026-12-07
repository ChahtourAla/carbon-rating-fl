import unittest
from dataclasses import replace
from decimal import Decimal
from fractions import Fraction

from src.rewards.gini import contribution_gini
from src.rewards.schema import RewardValidationError


class ContributionGiniTests(unittest.TestCase):
    def measure(self, values):
        return contribution_gini(tuple((f"p{i}", v) for i, v in enumerate(values)))

    def test_reference_8_1_1_exact(self):
        result = self.measure((8, 1, 1))
        self.assertEqual(result.standard, Fraction(7, 15))
        self.assertEqual(result.normalized, Fraction(7, 10))

    def test_equal_positive(self):
        result = self.measure((1, 1, 1))
        self.assertEqual((result.standard, result.normalized), (Fraction(), Fraction()))

    def test_one_positive_with_zeros(self):
        result = self.measure((1, 0, 0))
        self.assertEqual(result.standard, Fraction(2, 3))
        self.assertEqual(result.normalized, Fraction(1))
        self.assertEqual(len(result.population), 3)

    def test_single_positive_special_case(self):
        result = self.measure((Fraction(1, 100),))
        self.assertEqual(result.normalized, Fraction())
        self.assertIn("convention", result.reason)

    def test_no_eligible_participants(self):
        result = self.measure(())
        self.assertIsNone(result.standard)
        self.assertIsNone(result.normalized)
        self.assertEqual(result.reason, "no_eligible_participants")

    def test_zero_totals_unavailable_including_single(self):
        for n in (1, 2, 3, 4, 5, 10):
            with self.subTest(n=n):
                result = self.measure((0,) * n)
                self.assertIsNone(result.normalized)
                self.assertEqual(result.reason, "no_positive_payable_scores")

    def test_counts_and_formula_match_pairwise_oracle(self):
        for n in (1, 2, 3, 4, 5, 10):
            values = tuple(Fraction(i, 13) for i in range(1, n + 1))
            result = self.measure(values)
            expected = sum((abs(a - b) for a in values for b in values), Fraction()) / (
                2 * n * sum(values)
            )
            self.assertEqual(result.standard, expected)
            self.assertTrue(0 <= result.normalized <= 1)

    def test_order_independence(self):
        values = (
            ("university/b", Fraction(8)),
            ("org+a", Fraction()),
            ("lab-z", Fraction(1)),
        )
        self.assertEqual(
            contribution_gini(values), contribution_gini(tuple(reversed(values)))
        )

    def test_scale_independence_tiny_scores(self):
        self.assertEqual(
            self.measure((8, 1, 1)).normalized,
            self.measure(
                (Fraction(8, 10**40), Fraction(1, 10**40), Fraction(1, 10**40))
            ).normalized,
        )

    def test_invalid_scores(self):
        for value in (-1, Fraction(-1, 10), 0.1, Decimal("0.1"), None, True):
            with self.subTest(value=value), self.assertRaises(RewardValidationError):
                self.measure((value,))

    def test_duplicate_and_missing_ids(self):
        for values in ((("same", 1), ("same", 2)), (("", 1),)):
            with self.assertRaises(RewardValidationError):
                contribution_gini(values)

    def test_forged_measurement_rejected(self):
        result = self.measure((8, 1, 1))
        with self.assertRaises(RewardValidationError):
            replace(result, normalized=Fraction())
