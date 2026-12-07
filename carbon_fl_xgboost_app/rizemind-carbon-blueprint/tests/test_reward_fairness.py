"""Exact, model-independent metric examples; these arrays are synthetic."""

import unittest
from dataclasses import FrozenInstanceError, replace
from decimal import ROUND_UP, Decimal, Inexact, localcontext
from fractions import Fraction as F

from src.rewards.fairness_metrics import (
    StabilityPoint,
    TreatmentInput,
    equal_treatment,
    rank_alignment,
    reward_gini,
    reward_stability,
    share_difference,
)
from src.rewards.schema import RewardValidationError


def pairs(values):
    return tuple((f"organization/{i}", value) for i, value in enumerate(values))


def alignment(a, b):
    return rank_alignment(pairs(a), pairs(b))


def treatment(values=(34, 33, 33), bonus=(0, 0, 0), scores=None):
    scores = scores or (F(),) * len(values)
    lines = tuple(
        TreatmentInput(p, True, bool(q), q, amount, extra)
        for (p, amount), q, extra in zip(pairs(values), scores, bonus)
    )
    order = tuple(p.participant_id for p in lines)
    return equal_treatment(
        lines,
        basic_pool_units=sum(values),
        bonus_pool_units=sum(bonus),
        basic_order=order,
        bonus_order=order,
    )


class RewardGiniTests(unittest.TestCase):
    def test_reference_exact_standard(self):
        self.assertEqual(
            reward_gini(pairs((6414, 1793, 1793))).standard, F(4621, 15000)
        )

    def test_reference_exact_normalized(self):
        self.assertEqual(
            reward_gini(pairs((6414, 1793, 1793))).normalized, F(4621, 10000)
        )

    def test_equal_five(self):
        self.assertEqual(reward_gini(pairs((20,) * 5)).standard, 0)

    def test_single_recipient(self):
        result = reward_gini(pairs((100, 0, 0, 0, 0)))
        self.assertEqual((result.standard, result.normalized), (F(4, 5), F(1)))

    def test_zero_recipients_included(self):
        self.assertEqual(len(reward_gini(pairs((100, 0, 0))).amounts), 3)

    def test_all_zero_unavailable(self):
        result = reward_gini(pairs((0, 0, 0)))
        self.assertIsNone(result.standard)
        self.assertIsNone(result.normalized)
        self.assertEqual(result.availability, "No rewards distributed")

    def test_no_participants(self):
        self.assertEqual(reward_gini(()).availability, "no_participants")

    def test_single_participant_convention(self):
        result = reward_gini((("only", 1),))
        self.assertEqual((result.standard, result.normalized), (0, 0))
        self.assertEqual(result.availability, "single_participant_convention")

    def test_single_zero_unavailable(self):
        self.assertIsNone(reward_gini((("only", 0),)).standard)

    def test_population_explicit(self):
        self.assertEqual(
            reward_gini(pairs((2, 2)), population="eligible_only").population,
            "eligible_only",
        )

    def test_order_independent(self):
        values = pairs((10, 3, 0, 1))
        self.assertEqual(reward_gini(values), reward_gini(values[::-1]))

    def test_exact_fraction_inputs(self):
        self.assertEqual(reward_gini(pairs((F(1, 3), F(2, 3)))).standard, F(1, 6))

    def test_scale_independent(self):
        self.assertEqual(
            reward_gini(pairs((1, 4))).standard, reward_gini(pairs((10, 40))).standard
        )

    def test_negative_rejected(self):
        with self.assertRaises(RewardValidationError):
            reward_gini(pairs((1, -1)))

    def test_float_rejected(self):
        with self.assertRaises(RewardValidationError):
            reward_gini(pairs((1.0,)))

    def test_bool_rejected(self):
        with self.assertRaises(RewardValidationError):
            reward_gini(pairs((True,)))

    def test_duplicate_rejected(self):
        with self.assertRaises(RewardValidationError):
            reward_gini((("a", 1), ("a", 2)))

    def test_missing_amount_not_zero(self):
        with self.assertRaises(RewardValidationError):
            reward_gini((("a", None),))

    def test_dynamic_participant_counts(self):
        for n in (1, 2, 3, 4, 5, 10):
            with self.subTest(n=n):
                self.assertEqual(reward_gini(pairs((1,) * n)).normalized, 0)

    def test_not_contribution_gini(self):
        from src.rewards.gini import contribution_gini

        self.assertEqual(contribution_gini(pairs((8, 1, 1))).normalized, F(7, 10))
        self.assertNotEqual(reward_gini(pairs((6414, 1793, 1793))).normalized, F(7, 10))


class AlignmentTests(unittest.TestCase):
    def test_perfect_positive(self):
        self.assertEqual(Decimal(alignment((1, 2, 3), (10, 20, 30)).spearman), 1)

    def test_reversed(self):
        self.assertEqual(Decimal(alignment((1, 2, 3), (30, 20, 10)).spearman), -1)

    def test_contribution_constant(self):
        self.assertIsNone(alignment((1, 1, 1), (1, 2, 3)).spearman)

    def test_reward_constant(self):
        self.assertIsNone(alignment((1, 2, 3), (1, 1, 1)).spearman)

    def test_ties_use_average_ranks(self):
        result = alignment((1, 1, 3), (1, 2, 2))
        self.assertEqual(tuple(r[1] for r in result.ranks), (F(3, 2), F(3, 2), F(3)))
        self.assertEqual(Decimal(result.spearman), F(1, 2))

    def test_negative_contribution_preserved(self):
        result = alignment((F(-2, 100), 0, F(1, 100)), (1, 1, 5))
        self.assertEqual(result.inputs[0][1], F(-2, 100))
        self.assertEqual(result.concordant_pairs, 2)

    def test_zero_contributions_unavailable(self):
        self.assertEqual(alignment((0, 0), (1, 2)).availability, "constant_ranks")

    def test_one_participant(self):
        self.assertEqual(alignment((1,), (1,)).availability, "too_few_participants")

    def test_empty_population(self):
        self.assertIsNone(alignment((), ()).spearman)

    def test_tiny_exact_values(self):
        tiny = F(1, 10**100)
        self.assertEqual(Decimal(alignment((-tiny, 0, tiny), (0, 1, 2)).spearman), 1)

    def test_different_population_rejected(self):
        with self.assertRaises(RewardValidationError):
            rank_alignment((("a", 1),), (("b", 1),))

    def test_exact_share_difference(self):
        result = share_difference(pairs((8, 1, 1)), pairs((6414, 1793, 1793)))
        self.assertEqual(result.total_variation, F(793, 5000))

    def test_no_positive_shares_unavailable(self):
        self.assertIsNone(
            share_difference(pairs((0, 0)), pairs((1, 1))).total_variation
        )

    def test_no_distributed_shares_unavailable(self):
        self.assertIsNone(
            share_difference(pairs((1, 1)), pairs((0, 0))).total_variation
        )

    def test_alignment_order_independent(self):
        a, b = pairs((1, 2, 2)), pairs((2, 3, 3))
        self.assertEqual(rank_alignment(a, b), rank_alignment(a[::-1], b[::-1]))

    def test_rounded_bonus_still_retains_exact_inputs(self):
        result = alignment((F(1, 3), F(2, 3)), (3, 7))
        self.assertEqual(result.inputs[0], ("organization/0", F(1, 3), F(3)))


class TreatmentTests(unittest.TestCase):
    def test_equal_zero_scores_basic_only(self):
        result = treatment()
        self.assertTrue(result.follows_rule)
        self.assertEqual(result.groups[0].size, 3)

    def test_exact_unrounded_entitlement(self):
        result = treatment()
        self.assertEqual(
            {p.intended_basic for p in result.groups[0].lines}, {F(100, 3)}
        )

    def test_rounding_adjustment_exact(self):
        self.assertEqual(treatment().groups[0].lines[0].basic_adjustment, F(2, 3))

    def test_unexplained_extra_detected(self):
        result = treatment((35, 32, 33))
        self.assertFalse(result.follows_rule)
        self.assertEqual(len(result.violations), 2)

    def test_equal_positive_bonus_entitlement(self):
        result = treatment((1, 1), (3, 2), (F(1), F(1)))
        self.assertTrue(result.follows_rule)
        self.assertEqual({p.intended_bonus for p in result.groups[0].lines}, {F(5, 2)})

    def test_components_checked_separately(self):
        result = treatment((2, 1), (2, 1), (F(1), F(1)))
        self.assertTrue(result.follows_rule)
        # Equal entitlements may differ by two units after two components.
        self.assertEqual(
            sum(
                (
                    result.groups[0].lines[0].actual_basic,
                    result.groups[0].lines[0].actual_bonus,
                )
            )
            - sum(
                (
                    result.groups[0].lines[1].actual_basic,
                    result.groups[0].lines[1].actual_bonus,
                )
            ),
            2,
        )

    def test_swapped_rounding_recipient_detected(self):
        self.assertFalse(treatment((33, 34, 33)).follows_rule)

    def test_ineligible_basic_payment_detected(self):
        lines = (
            TreatmentInput("x", True, False, F(), 10, 0),
            TreatmentInput("y", False, False, F(), 1, 0),
        )
        result = equal_treatment(
            lines,
            basic_pool_units=11,
            bonus_pool_units=0,
            basic_order=("x",),
            bonus_order=("x",),
        )
        self.assertFalse(result.follows_rule)

    def test_bonus_ineligible_receives_none(self):
        lines = (
            TreatmentInput("x", True, True, F(1), 1, 3),
            TreatmentInput("y", True, False, F(), 1, 0),
        )
        result = equal_treatment(
            lines,
            basic_pool_units=2,
            bonus_pool_units=3,
            basic_order=("x", "y"),
            bonus_order=("x", "y"),
        )
        self.assertTrue(result.follows_rule)
        self.assertEqual(len(result.groups), 2)

    def test_treatment_order_independent(self):
        a = TreatmentInput("a", True, False, F(), 2, 0)
        b = replace(a, participant_id="b", basic_units=1)
        arguments = dict(
            basic_pool_units=3,
            bonus_pool_units=0,
            basic_order=("a", "b"),
            bonus_order=("a", "b"),
        )
        self.assertEqual(
            equal_treatment((a, b), **arguments), equal_treatment((b, a), **arguments)
        )

    def test_duplicate_treatment_ids_rejected(self):
        a = TreatmentInput("a", True, False, F(), 0, 0)
        with self.assertRaises(RewardValidationError):
            equal_treatment(
                (a, a),
                basic_pool_units=0,
                bonus_pool_units=0,
                basic_order=("a",),
                bonus_order=("a",),
            )

    def test_no_eligible_population(self):
        self.assertTrue(
            equal_treatment(
                (),
                basic_pool_units=0,
                bonus_pool_units=0,
                basic_order=(),
                bonus_order=(),
            ).follows_rule
        )


class StabilityTests(unittest.TestCase):
    def points(
        self, rewards=(20, 40, 60), budgets=(100, 100, 100), allocated=(100, 100, 100)
    ):
        return tuple(
            StabilityPoint(r, a, b, c)
            for r, (a, b, c) in enumerate(zip(rewards, budgets, allocated), 2)
        )

    def test_constant_shares(self):
        result = reward_stability("a", self.points((20, 20, 20)))
        self.assertEqual(result.full_budget.variance, 0)

    def test_exact_variance(self):
        result = reward_stability("a", self.points())
        self.assertEqual(result.full_budget.mean, F(2, 5))
        self.assertEqual(result.full_budget.variance, F(2, 75))

    def test_largest_changes(self):
        result = reward_stability("a", self.points((20, 60, 30)))
        self.assertEqual(result.full_budget.largest_increase, F(2, 5))
        self.assertEqual(result.full_budget.largest_decrease, F(-3, 10))

    def test_mean_absolute_change(self):
        result = reward_stability("a", self.points((20, 60, 30)))
        self.assertEqual(result.full_budget.mean_absolute_change, F(7, 20))

    def test_varying_budgets(self):
        result = reward_stability(
            "a", self.points((20, 40, 60), (100, 200, 300), (100, 200, 300))
        )
        self.assertEqual(result.full_budget.variance, 0)

    def test_retained_denominators_distinct(self):
        result = reward_stability("a", (StabilityPoint(2, 10, 100, 20),))
        self.assertEqual(result.full_budget.mean, F(1, 10))
        self.assertEqual(result.distributed_budget.mean, F(1, 2))

    def test_single_round_no_changes(self):
        result = reward_stability("a", (StabilityPoint(2, 10, 100, 100),))
        self.assertEqual(result.full_budget.changes, ())
        self.assertIsNone(result.full_budget.mean_absolute_change)

    def test_missing_middle_not_consecutive(self):
        result = reward_stability(
            "a", (StabilityPoint(2, 10, 100, 100), StabilityPoint(4, 20, 100, 100))
        )
        self.assertEqual(result.missing_round_ids, (3,))
        self.assertEqual(result.full_budget.changes, ())

    def test_round1_excluded_from_primary(self):
        result = reward_stability(
            "a", (StabilityPoint(1, 50, 100, 100), StabilityPoint(2, 20, 100, 100))
        )
        self.assertEqual(tuple(p.round_id for p in result.points), (2,))

    def test_round1_in_secondary(self):
        result = reward_stability(
            "a",
            (StabilityPoint(1, 50, 100, 100), StabilityPoint(2, 20, 100, 100)),
            adaptive_only=False,
        )
        self.assertEqual(result.full_budget.changes, ((1, 2, F(-3, 10)),))

    def test_zero_reward_defined(self):
        self.assertEqual(
            reward_stability("a", (StabilityPoint(2, 0, 10, 10),)).full_budget.mean, 0
        )

    def test_zero_denominator_unavailable(self):
        result = reward_stability("a", (StabilityPoint(2, 0, 0, 0),))
        self.assertIsNone(result.full_budget.mean)
        self.assertIsNone(result.distributed_budget.standard_deviation)

    def test_explicit_sample_counts_and_undefined_reasons(self):
        result = reward_stability(
            "a", (StabilityPoint(2, 0, 0, 0), StabilityPoint(3, 2, 10, 10))
        )
        self.assertEqual(result.finalized_round_count, 2)
        self.assertEqual(result.full_budget.defined_sample_count, 1)
        self.assertEqual(result.full_budget.undefined_round_ids, (2,))
        self.assertEqual(
            result.full_budget.availability, "available_with_undefined_rounds"
        )
        self.assertEqual(
            result.full_budget.change_availability, "no_consecutive_defined_pairs"
        )
        self.assertEqual(reward_gini(pairs((0, 1))).participant_count, 2)
        self.assertEqual(alignment((1, 2), (2, 3)).participant_count, 2)

    def test_no_rounds_unavailable(self):
        self.assertIsNone(reward_stability("a", ()).full_budget.mean)

    def test_standard_deviation_documented_precision(self):
        result = reward_stability("a", self.points((0, 100), (100, 100), (100, 100)))
        self.assertEqual(Decimal(result.full_budget.standard_deviation), Decimal("0.5"))

    def test_decimal_reporting_independent_of_callers_context(self):
        before = reward_stability("a", self.points()).full_budget.standard_deviation
        rank_before = alignment((1, 2, 3), (1, 3, 2)).spearman
        with localcontext() as context:
            context.prec = 3
            context.rounding = ROUND_UP
            context.traps[Inexact] = True
            after = reward_stability("a", self.points()).full_budget.standard_deviation
            rank_after = alignment((1, 2, 3), (1, 3, 2)).spearman
        self.assertEqual(before, after)
        self.assertEqual(rank_before, rank_after)

    def test_duplicate_round_rejected(self):
        p = StabilityPoint(2, 1, 10, 10)
        with self.assertRaises(RewardValidationError):
            reward_stability("a", (p, p))

    def test_invalid_budget_denominator_rejected(self):
        with self.assertRaises(RewardValidationError):
            StabilityPoint(2, 20, 10, 10)

    def test_input_order_canonical(self):
        self.assertEqual(
            reward_stability("a", self.points()),
            reward_stability("a", self.points()[::-1]),
        )

    def test_metrics_immutable(self):
        with self.assertRaises(FrozenInstanceError):
            reward_gini(pairs((1, 2))).standard = F(1)


if __name__ == "__main__":
    unittest.main()
