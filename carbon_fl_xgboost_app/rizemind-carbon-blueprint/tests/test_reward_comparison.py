"""Pure counterfactual projections from real synthetic calculator outputs."""

import unittest
from dataclasses import FrozenInstanceError, replace
from decimal import Decimal
from fractions import Fraction as F
from unittest.mock import patch

from src.rewards.comparison_policies import POLICY_IDS, project_policy, units_sum
from src.rewards.schema import CalculationScope, RewardValidationError
from src.rewards.shapley import calculate_shapley, utility_set_sha256
from src.rewards.storage import MAX_UNITS, _facts, canonical_record
from tests.test_reward_accumulation import adaptive, initial
from tests.test_reward_adaptive import allocate, attribution_for
from tests.test_reward_framework import observations, registry_for
from tests.test_reward_shapley import corrupt


def projections(weights=(F(8, 100), F(1, 100), F(1, 100)), budget=10000, source=None):
    source = source or allocate(attribution_for(weights), budget)
    return {p: project_policy(source, p) for p in POLICY_IDS}


def totals(record):
    return tuple(p.total_units for p in record.lines)


class ComparisonArithmeticTests(unittest.TestCase):
    def setUp(self):
        self.source = allocate(attribution_for((F(8, 100), F(1, 100), F(1, 100))))

    def test_equal_reference(self):
        self.assertEqual(
            totals(project_policy(self.source, "equal")), (3334, 3333, 3333)
        )

    def test_contribution_reference(self):
        self.assertEqual(
            totals(project_policy(self.source, "contribution_only")), (8000, 1000, 1000)
        )

    def test_fixed_reference(self):
        self.assertEqual(
            totals(project_policy(self.source, "fixed_20_80")), (7067, 1467, 1466)
        )

    def test_adaptive_reference(self):
        self.assertEqual(
            totals(project_policy(self.source, "adaptive")), (6414, 1793, 1793)
        )

    def test_all_references_retained_zero(self):
        self.assertTrue(
            all(r.retained_units == 0 for r in projections(source=self.source).values())
        )

    def test_equal_positive_scores(self):
        results = projections((F(1, 100),) * 3)
        self.assertEqual({totals(r) for r in results.values()}, {(3334, 3333, 3333)})
        self.assertNotEqual(
            results["equal"].basic_pool_units,
            results["contribution_only"].basic_pool_units,
        )

    def test_one_positive_contributor(self):
        results = projections((F(1, 100), F(), F()))
        self.assertEqual(totals(results["contribution_only"]), (10000, 0, 0))
        self.assertEqual(len({totals(r) for r in results.values()}), 4)

    def test_negative_contributor(self):
        results = projections((F(8, 100), F(1, 100), F(-2, 100)))
        self.assertEqual(results["contribution_only"].lines[-1].total_units, 0)
        for pid in ("equal", "fixed_20_80", "adaptive"):
            self.assertGreater(results[pid].lines[-1].basic_units, 0)
            self.assertEqual(results[pid].lines[-1].signed_value, F(-2, 100))
            self.assertEqual(results[pid].lines[-1].bonus_units, 0)

    def test_zero_scores_fallbacks(self):
        results = projections((F(),) * 3)
        self.assertEqual(
            [(r.allocated_units, r.retained_units) for r in results.values()],
            [(10000, 0), (0, 10000), (2000, 8000), (2000, 8000)],
        )

    def test_negative_scores_fallbacks(self):
        results = projections((F(-1, 100), F(-2, 100), F(-3, 100)))
        self.assertEqual(
            [r.retained_units for r in results.values()], [0, 10000, 8000, 8000]
        )
        self.assertTrue(
            all(p.total_units >= 0 for r in results.values() for p in r.lines)
        )

    def test_mixed_zero_negative_no_positive(self):
        self.assertEqual(
            projections((F(), F(-1, 100), F()))["contribution_only"].fallback_reason,
            "no_positive_payable_scores_retain_all",
        )

    def test_no_eligible_retain_everything(self):
        registry = registry_for(3)
        decisions = tuple(
            replace(p, basic_eligible=False) for p in observations(registry, 2)
        )
        results = projections(source=adaptive(registry, decisions=decisions))
        self.assertTrue(
            all(
                r.retained_units == 10000 and r.allocated_units == 0
                for r in results.values()
            )
        )

    def test_bonus_denied_positive_scores_no_fabricated_bonus(self):
        registry = registry_for(3)
        decisions = tuple(
            replace(p, bonus_allowed=False) for p in observations(registry, 2)
        )
        results = projections(source=adaptive(registry, decisions=decisions))
        self.assertEqual(
            [r.retained_units for r in results.values()], [0, 10000, 8000, 8000]
        )
        self.assertTrue(
            all(p.signed_value > 0 for r in results.values() for p in r.lines)
        )

    def test_one_bonus_denied(self):
        registry = registry_for(3)
        decisions = list(observations(registry, 2))
        decisions[0] = replace(decisions[0], bonus_allowed=False)
        results = projections(source=adaptive(registry, decisions=tuple(decisions)))
        self.assertTrue(all(r.lines[0].bonus_units == 0 for r in results.values()))

    def test_zero_budget(self):
        results = projections(budget=0)
        self.assertTrue(
            all(
                r.allocated_units == r.retained_units == 0
                and r.payout_rate is None
                and r.payout_availability == "zero_budget"
                for r in results.values()
            )
        )

    def test_one_positive_participant(self):
        results = projections((F(1, 100),))
        self.assertTrue(all(totals(r) == (10000,) for r in results.values()))

    def test_one_nonpositive_participant(self):
        self.assertEqual(
            [r.allocated_units for r in projections((F(-1, 100),)).values()],
            [10000, 0, 2000, 2000],
        )

    def test_tiny_ratio_scaling(self):
        large, tiny = (
            projections(),
            projections((F(8, 100000), F(1, 100000), F(1, 100000))),
        )
        self.assertEqual(
            [totals(r) for r in large.values()], [totals(r) for r in tiny.values()]
        )

    def test_same_signed_scores(self):
        self.assertEqual(
            len(
                {
                    tuple(p.signed_value for p in r.lines)
                    for r in projections(source=self.source).values()
                }
            ),
            1,
        )

    def test_same_eligibility(self):
        self.assertEqual(
            len(
                {
                    tuple(
                        (p.basic_eligible, p.bonus_eligible, p.bonus_score)
                        for p in r.lines
                    )
                    for r in projections(source=self.source).values()
                }
            ),
            1,
        )

    def test_same_participants_and_budget(self):
        results = projections(source=self.source)
        self.assertEqual({r.request for r in results.values()}, {self.source.request})
        self.assertTrue(all(r.budget_units == 10000 for r in results.values()))

    def test_source_references_identical(self):
        results = projections(source=self.source)
        self.assertEqual(len({r.source_allocation_sha256 for r in results.values()}), 1)
        self.assertEqual(
            {r.source_attribution_sha256 for r in results.values()},
            {self.source.attribution_sha256},
        )

    def test_source_scope_preserved_output_comparison_only(self):
        r = project_policy(self.source, "equal")
        self.assertEqual(r.request.identity.scope, CalculationScope.SIMULATION)
        self.assertEqual(r.scope, CalculationScope.COMPARISON)
        self.assertTrue(r.nonpayable)

    def test_adaptive_exact_component_parity(self):
        r = project_policy(self.source, "adaptive")
        self.assertEqual(
            tuple((p.basic_units, p.bonus_units) for p in r.lines),
            tuple((p.basic_units, p.bonus_units) for p in self.source.payments),
        )
        self.assertEqual(
            (r.exact_basic_units, r.exact_bonus_units, r.retained_units),
            (
                self.source.exact_basic_units,
                self.source.exact_bonus_units,
                self.source.retained_units,
            ),
        )

    def test_exact_fixed_fraction_and_adjustments(self):
        r = project_policy(self.source, "fixed_20_80")
        self.assertEqual((r.exact_basic_units, r.exact_bonus_units), (F(2000), F(8000)))
        self.assertEqual(r.theoretical_payments[0].basic_units, F(2000, 3))
        self.assertEqual(r.theoretical_payments[0].basic_rounding_adjustment, F(1, 3))

    def test_small_budget_pool_rounding(self):
        for budget in range(10):
            with self.subTest(budget=budget):
                for r in projections(budget=budget).values():
                    self.assertEqual(sum(totals(r)) + r.retained_units, budget)

    def test_component_tie_rotation_matches_saved_convention(self):
        r = project_policy(self.source, "fixed_20_80")
        offset = r.basic_pool_units % r.eligible_count
        self.assertEqual(r.bonus_order, r.basic_order[offset:] + r.basic_order[:offset])

    def test_changed_reference_order_applies_to_all(self):
        source = allocate(
            self.source.source_attribution,
            reference_tie_order=self.source.tie_order[::-1],
        )
        results = projections(source=source)
        self.assertTrue(all(r.tie_order == source.tie_order for r in results.values()))
        self.assertEqual(totals(results["equal"]), (3333, 3333, 3334))

    def test_alternate_precision(self):
        game = self.source.source_attribution.source_utilities
        request = replace(
            game.evidence.request,
            policy=replace(game.evidence.request.policy, precision=Decimal("0.001")),
        )
        game = replace(game, evidence=replace(game.evidence, request=request))
        source = allocate(
            calculate_shapley(
                game,
                expected_request=request,
                expected_utility_sha256=utility_set_sha256(game),
            )
        )
        self.assertTrue(
            all(
                r.request.policy.precision == Decimal("0.001")
                for r in projections(source=source).values()
            )
        )

    def test_large_budget_no_float(self):
        r = projections(budget=MAX_UNITS)["contribution_only"]
        self.assertEqual(sum(totals(r)), MAX_UNITS)
        self.assertIsInstance(r.exact_bonus_units, F)

    def test_sum_overflow_rejected(self):
        with self.assertRaises(RewardValidationError):
            units_sum((MAX_UNITS, 1))

    def test_negative_budget_rejected(self):
        with self.assertRaises(RewardValidationError):
            project_policy(corrupt(self.source, budget_units=-1), "equal")

    def test_tampered_adaptive_amount_rejected(self):
        with self.assertRaises(RewardValidationError):
            project_policy(corrupt(self.source, basic_pool_units=3401), "adaptive")

    def test_missing_attribution_rejected(self):
        with self.assertRaises(RewardValidationError):
            project_policy(corrupt(self.source, source_attribution=None), "equal")

    def test_pending_eligibility_is_not_denial(self):
        contribution = self.source.source_attribution.contributions[0]
        attribution = corrupt(
            self.source.source_attribution,
            contributions=(corrupt(contribution, bonus_allowed=None),)
            + self.source.source_attribution.contributions[1:],
        )
        with self.assertRaises(RewardValidationError):
            project_policy(
                corrupt(self.source, source_attribution=attribution), "fixed_20_80"
            )

    def test_unknown_policy_rejected(self):
        with self.assertRaises(RewardValidationError):
            project_policy(self.source, "invented")

    def test_wrong_request_rejected(self):
        with self.assertRaises(RewardValidationError):
            project_policy(
                self.source, "equal", request=replace(self.source.request, round_id=3)
            )

    def test_round1_common_copy_all_policies(self):
        source = initial(registry_for(5))
        results = projections(source=source)
        self.assertEqual(len({r.lines for r in results.values()}), 1)
        self.assertTrue(
            all(
                r.method == "common_round1_equal"
                and r.source_attribution_sha256 is None
                for r in results.values()
            )
        )

    def test_round1_zero_bonus_and_no_scores(self):
        results = projections(source=initial(registry_for(3)))
        self.assertTrue(
            all(
                p.signed_value is None and p.bonus_score is None and p.bonus_units == 0
                for r in results.values()
                for p in r.lines
            )
        )

    def test_round1_no_eligible_retention(self):
        registry = registry_for(3)
        source = initial(
            registry, exclusions=tuple((p, "declared exclusion") for p in registry.ids)
        )
        self.assertTrue(
            all(r.retained_units == 10000 for r in projections(source=source).values())
        )

    def test_dynamic_participant_counts(self):
        for n in (1, 2, 3, 4, 5, 10):
            with self.subTest(n=n):
                results = projections((F(1, 100),) * n)
                self.assertTrue(
                    all(
                        r.participant_count == n and sum(totals(r)) == 10000
                        for r in results.values()
                    )
                )

    def test_arbitrary_string_ids_and_string_clients(self):
        registry = registry_for(5)
        registry = replace(
            registry,
            participants=tuple(
                replace(p, participant_id=f"organization/{i}:stable")
                for i, p in enumerate(registry.participants)
            ),
        )
        r = project_policy(adaptive(registry), "fixed_20_80")
        self.assertEqual(tuple(p.participant_id for p in r.lines), registry.ids)
        self.assertTrue(
            all(isinstance(p.client_id, str) for p in r.request.registry.participants)
        )

    def test_input_unchanged(self):
        before = canonical_record(self.source)
        projections(source=self.source)
        self.assertEqual(before, canonical_record(self.source))

    def test_submission_arrival_order_does_not_change_amounts(self):
        registry = registry_for(3)
        weights = (F(8, 100), F(1, 100), F(1, 100))
        forward = allocate(
            attribution_for(weights, registry, observations(registry, 2))
        )
        reverse = allocate(
            attribution_for(weights, registry, observations(registry, 2)[::-1])
        )
        self.assertEqual(
            [totals(project_policy(forward, p)) for p in POLICY_IDS],
            [totals(project_policy(reverse, p)) for p in POLICY_IDS],
        )

    def test_repeated_hashes(self):
        self.assertEqual(
            project_policy(self.source, "fixed_20_80").content_sha256,
            project_policy(self.source, "fixed_20_80").content_sha256,
        )

    def test_exact_json_serialization(self):
        r = project_policy(self.source, "equal")
        self.assertEqual(
            r.to_dict()["theoretical_payments"][0]["basic_units"],
            {"numerator": 10000, "denominator": 3},
        )
        self.assertEqual(r.to_dict()["payout_rate"], {"numerator": 1, "denominator": 1})

    def test_no_source_verification_claim_from_pure_projection(self):
        self.assertIn(
            "structural_only", project_policy(self.source, "equal").source_verification
        )

    def test_immutable_record(self):
        with self.assertRaises(FrozenInstanceError):
            project_policy(self.source, "equal").budget_units = 0

    def test_no_extra_payable_record_type(self):
        r = project_policy(self.source, "equal")
        with self.assertRaises(RewardValidationError):
            _facts(r)

    def test_cannot_enable_entitlement_scope(self):
        with self.assertRaises(RewardValidationError):
            replace(
                project_policy(self.source, "equal"),
                scope=CalculationScope.AUTHORIZED_ENTITLEMENT,
            )

    def test_no_shapley_recalculation(self):
        with patch(
            "src.rewards.shapley.calculate_shapley",
            side_effect=AssertionError("forbidden"),
        ) as mocked:
            projections(source=self.source)
            mocked.assert_not_called()


if __name__ == "__main__":
    unittest.main()
