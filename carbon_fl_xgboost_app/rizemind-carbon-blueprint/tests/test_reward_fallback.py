import unittest
from dataclasses import replace
from fractions import Fraction

from src.rewards.allocation import allocate_adaptive, shapley_result_sha256
from tests.test_reward_adaptive import allocate, attribution_for
from tests.test_reward_framework import observations, registry_for
from tests.test_reward_shapley import corrupt


class RewardFallbackTests(unittest.TestCase):
    def test_all_zero(self):
        result = allocate(attribution_for((0, 0, 0)))
        self.assertEqual(result.method, "no_positive_fallback")
        self.assertEqual(
            (result.basic_pool_units, result.bonus_pool_units, result.retained_units),
            (2000, 0, 8000),
        )
        self.assertEqual([p.total_units for p in result.payments], [667, 667, 666])
        self.assertIsNone(result.gini.standard)
        self.assertIsNone(result.gini.normalized)

    def test_all_negative_and_mixed_zero_negative(self):
        for weights in (
            (Fraction(-2, 100), Fraction(-1, 100), Fraction(-1, 100)),
            (Fraction(-2, 100), Fraction(-1, 100), 0),
        ):
            result = allocate(attribution_for(weights))
            self.assertEqual(result.retained_units, 8000)
            self.assertEqual([p.total_units for p in result.payments], [667, 667, 666])
            self.assertTrue(all(p.bonus_units == 0 for p in result.payments))

    def test_positive_signed_only_bonus_denied(self):
        registry = registry_for(3)
        decisions = tuple(
            replace(p, bonus_allowed=False) for p in observations(registry, 2)
        )
        result = allocate(
            attribution_for(
                (Fraction(8, 100), Fraction(1, 100), Fraction(1, 100)),
                registry,
                decisions,
            )
        )
        self.assertEqual(result.method, "no_positive_fallback")
        self.assertEqual(result.reason, "no_positive_payable_contributions")
        self.assertTrue(
            all(p.signed_value > 0 and p.bonus_units == 0 for p in result.payments)
        )
        self.assertEqual(result.retained_units, 8000)

    def test_no_basic_eligible_retains_full_budget(self):
        registry = registry_for(3)
        decisions = tuple(
            replace(p, basic_eligible=False) for p in observations(registry, 2)
        )
        result = allocate(
            attribution_for(
                (Fraction(8, 100), Fraction(1, 100), Fraction(1, 100)),
                registry,
                decisions,
            )
        )
        self.assertEqual(result.method, "no_eligible")
        self.assertEqual(result.retained_units, 10000)
        self.assertEqual(result.gini.population, ())
        self.assertIsNone(result.gini.normalized)
        self.assertTrue(all(p.total_units == 0 for p in result.payments))

    def test_one_eligible_positive_single_population_convention(self):
        registry = registry_for(3)
        decisions = tuple(
            replace(p, basic_eligible=i == 0)
            for i, p in enumerate(observations(registry, 2))
        )
        result = allocate(attribution_for((Fraction(1, 100),) * 3, registry, decisions))
        self.assertEqual(result.gini.normalized, 0)
        self.assertIn("convention", result.gini.reason)
        self.assertEqual([p.total_units for p in result.payments], [10000, 0, 0])

    def test_one_participant_zero_fallback(self):
        result = allocate(attribution_for((0,)))
        self.assertIsNone(result.gini.normalized)
        self.assertEqual(result.payments[0].total_units, 2000)
        self.assertEqual(result.retained_units, 8000)

    def test_zero_budget_does_not_bypass_validation(self):
        source = attribution_for((0, 0))
        result = allocate(source, 0)
        self.assertEqual(result.status, "finalized_unpaid")
        self.assertEqual(result.retained_units, 0)
        held = allocate(source, 0, expected_attribution_sha256="0" * 64)
        self.assertEqual(held.status, "held")
        self.assertEqual(held.payments, ())

    def test_small_fallback_budgets_reconcile(self):
        source = attribution_for((0, 0, 0))
        for budget in range(21):
            result = allocate(source, budget)
            self.assertEqual(
                sum(p.total_units for p in result.payments) + result.retained_units,
                budget,
            )
            self.assertLessEqual(
                abs(Fraction(result.basic_pool_units) - Fraction(budget, 5)), 1
            )

    def test_missing_or_held_attribution_never_falls_back(self):
        source = attribution_for((0, 0, 0))
        result = allocate_adaptive(
            None,
            expected_request=source.request,
            expected_attribution_sha256=shapley_result_sha256(source),
            budget_units=10000,
        )
        self.assertEqual(result.status, "held")
        self.assertIsNone(result.basic_pool_units)
        altered = corrupt(source, contributions=source.contributions[:-1])
        result = allocate_adaptive(
            altered,
            expected_request=source.request,
            expected_attribution_sha256=shapley_result_sha256(source),
            budget_units=10000,
        )
        self.assertEqual(result.status, "held")

    def test_unresolved_basic_or_bonus_permission_holds(self):
        source = attribution_for((0, 0))
        for field in ("basic_eligible", "bonus_allowed", "bonus_eligible"):
            altered = corrupt(
                source,
                contributions=(corrupt(source.contributions[0], **{field: None}),)
                + source.contributions[1:],
            )
            result = allocate_adaptive(
                altered,
                expected_request=source.request,
                expected_attribution_sha256=shapley_result_sha256(source),
                budget_units=10000,
            )
            self.assertEqual(result.status, "held")
            self.assertIsNone(result.retained_units)

    def test_round1_not_applicable(self):
        source = attribution_for((0, 0))
        result = allocate(source, expected_request=replace(source.request, round_id=1))
        self.assertEqual(result.status, "held")
        self.assertIn("Round 1", result.reason)

    def test_negative_full_game_can_still_have_bonus(self):
        result = allocate(attribution_for((Fraction(1, 100), Fraction(-8, 100))))
        self.assertEqual(result.method, "adaptive")
        self.assertLess(result.source_attribution.full_utility, 0)
        self.assertGreater(result.payments[0].bonus_units, 0)

    def test_no_eligible_but_missing_evidence_holds(self):
        registry = registry_for(2)
        decisions = tuple(
            replace(p, basic_eligible=False) for p in observations(registry, 2)
        )
        source = attribution_for((0, 0), registry, decisions)
        result = allocate(source, expected_attribution_sha256="0" * 64)
        self.assertEqual(result.status, "held")
        self.assertIsNone(result.retained_units)
