"""Exact economic experiments; no actual FL training or production identities."""

import unittest
from dataclasses import FrozenInstanceError, replace
from fractions import Fraction as F

from src.rewards.comparison_policies import POLICY_IDS, project_policy
from src.rewards.framework import ExactLimits
from src.rewards.manipulation import (
    ManipulationReport,
    calculate_game,
    compare_attack,
    initial_game_allocation,
    rounding_sensitivity,
    sybil_experiment,
    validation_overfitting,
    wallet_boundary,
)
from src.rewards.manipulation_scenarios import (
    SCENARIO_CATALOG,
    additive_game,
    split_identity,
    synthetic_utilities,
)
from src.rewards.schema import CalculationScope, RewardValidationError
from src.rewards.shapley import calculate_shapley, utility_set_sha256


def fixture(weights=(F(8, 100), F(1, 100), F(1, 100)), **kwargs):
    return additive_game(
        tuple((f"org/{i}", v) for i, v in enumerate(weights)), **kwargs
    )


def effects(report):
    return {p.policy_id: p for p in report.effects}


class EconomicManipulationTests(unittest.TestCase):
    def test_two_alias_sybil(self):
        game = fixture()
        split = split_identity(game, "org/0", ("split/a", "split/b"))
        result = compare_attack(
            "sybil", game, split, ("org/0",), ("split/a", "split/b")
        )
        equal = effects(result)["equal"]
        self.assertEqual(
            (
                equal.attacker_before_units,
                equal.attacker_after_units,
                equal.absolute_gain_units,
            ),
            (3334, 5000, 1666),
        )
        self.assertEqual(equal.relative_gain, F(1666, 3334))
        self.assertEqual(equal.honest_change_units, -1666)
        self.assertEqual(equal.outcome, "economically_profitable")
        self.assertEqual(tuple(p.policy_id for p in result.effects), POLICY_IDS)

    def test_three_alias_sybil(self):
        game = fixture()
        aliases = ("split/a", "split/b", "split/c")
        result = compare_attack(
            "sybil3", game, split_identity(game, "org/0", aliases), ("org/0",), aliases
        )
        self.assertEqual(effects(result)["equal"].attacker_after_units, 6000)

    def test_split_full_utility_conserved(self):
        game = fixture(interactions=((("org/0", "org/1"), F(1, 50)),))
        split = split_identity(game, "org/0", ("alias/a", "alias/b"))
        self.assertEqual(game.utilities[-1][1], split.utilities[-1][1])
        self.assertEqual(dict(split.utilities)[("alias/a",)], F(4, 100))

    def test_expanded_shapley_recomputed(self):
        game = fixture()
        expanded = split_identity(game, "org/0", ("alias/a", "alias/b"))
        record = calculate_game(expanded).source_attribution
        self.assertTrue(record.efficiency_verified)
        self.assertEqual(record.sum_signed, expanded.utilities[-1][1])
        self.assertEqual(
            dict((p.participant_id, p.signed_value) for p in record.contributions)[
                "alias/a"
            ],
            F(4, 100),
        )
        self.assertEqual(len(record.source_utilities.scores), 16)

    def test_sybil_no_positive_fallback(self):
        game = fixture((F(),) * 3)
        aliases = ("alias/a", "alias/b")
        result = effects(
            compare_attack(
                "zero_split",
                game,
                split_identity(game, "org/0", aliases),
                ("org/0",),
                aliases,
            )
        )
        self.assertEqual(result["adaptive"].attacker_before_units, 667)
        self.assertEqual(result["adaptive"].attacker_after_units, 1000)
        self.assertEqual(result["adaptive"].retained_change_units, 0)
        self.assertEqual(result["contribution_only"].absolute_gain_units, 0)
        self.assertIsNone(result["contribution_only"].relative_gain)

    def test_split_varied_original_counts(self):
        for count in (1, 2, 4, 5):
            with self.subTest(count=count):
                game = fixture((F(1, 1000),) * count)
                expanded = split_identity(game, "org/0", ("alias/a", "alias/b"))
                result = compare_attack(
                    "varied_sybil", game, expanded, ("org/0",), ("alias/a", "alias/b")
                )
                self.assertEqual(len(result.effects), 4)
                self.assertEqual(
                    result.effects[-1].modified.request.registry.count, count + 1
                )
                self.assertEqual(result.effects[-1].modified.budget_units, 10000)

    def test_local_seed_does_not_change_global_random_state(self):
        import random

        before = random.getstate()
        validation_overfitting(seed=42)
        self.assertEqual(random.getstate(), before)

    def test_round1_sybil(self):
        game = fixture()
        split = split_identity(game, "org/0", ("alias/a", "alias/b"))
        self.assertEqual(dict(initial_game_allocation(game).payments)["org/0"], 3334)
        self.assertEqual(
            sum(
                v
                for p, v in initial_game_allocation(split).payments
                if p.startswith("alias/")
            ),
            5000,
        )

    def test_round1_excluded_alias(self):
        game = split_identity(fixture(), "org/0", ("alias/a", "alias/b"))
        record = initial_game_allocation(game, basic_excluded=("alias/b",))
        self.assertEqual(dict(record.payments)["alias/b"], 0)
        self.assertEqual(sum(dict(record.payments).values()), 10000)

    def test_identity_uncertainty_explicit(self):
        game = split_identity(fixture(), "org/0", ("alias/a", "alias/b"))
        self.assertIn("NOT verified", game.assumptions[-1])

    def test_dummy_zero_marginal(self):
        game = fixture((F(1, 10), F(1, 10), F()))
        values = dict(game.utilities)
        for members in values:
            if "org/2" not in members:
                self.assertEqual(
                    values[members], values[tuple(sorted(members + ("org/2",)))]
                )
        record = calculate_game(game)
        self.assertEqual(record.source_attribution.contributions[-1].signed_value, 0)
        for policy in POLICY_IDS:
            line = project_policy(record, policy).lines[-1]
            self.assertEqual(line.bonus_units, 0)
            self.assertEqual(line.basic_units > 0, policy != "contribution_only")

    def test_negative_kept_basic_paid(self):
        record = calculate_game(fixture((F(8, 100), F(1, 100), F(-2, 100))))
        for policy in POLICY_IDS:
            line = project_policy(record, policy).lines[-1]
            self.assertEqual(line.signed_value, F(-2, 100))
            self.assertEqual(line.bonus_units, 0)
            self.assertEqual(line.total_units > 0, policy != "contribution_only")

    def test_bonus_denied(self):
        record = calculate_game(fixture(), bonus_denied=("org/0",))
        line = project_policy(record, "adaptive").lines[0]
        self.assertEqual(line.signed_value, F(8, 100))
        self.assertEqual(line.bonus_score, 0)
        self.assertGreater(line.basic_units, 0)

    def test_payment_ineligible(self):
        record = calculate_game(fixture(), basic_excluded=("org/0",))
        for policy in POLICY_IDS:
            self.assertEqual(project_policy(record, policy).lines[0].total_units, 0)

    def test_fallback_policy_distributions(self):
        record = calculate_game(fixture((F(),) * 3))
        self.assertEqual(
            [
                (
                    project_policy(record, p).allocated_units,
                    project_policy(record, p).retained_units,
                )
                for p in POLICY_IDS
            ],
            [(10000, 0), (0, 10000), (2000, 8000), (2000, 8000)],
        )

    def test_tiny_scale_identical(self):
        a = calculate_game(fixture())
        b = calculate_game(fixture((F(8, 100000), F(1, 100000), F(1, 100000))))
        for policy in POLICY_IDS:
            x, y = project_policy(a, policy), project_policy(b, policy)
            self.assertEqual(
                tuple(p.total_units for p in x.lines),
                tuple(p.total_units for p in y.lines),
            )

    def test_zero_tiny_discontinuity(self):
        a, b = fixture((F(),) * 3), fixture((F(1, 10**30), F(), F()))
        e = effects(compare_attack("tiny", a, b, ("org/0",), ("org/0",)))["adaptive"]
        self.assertEqual(
            (e.baseline.allocated_units, e.modified.allocated_units), (2000, 10000)
        )
        self.assertEqual(e.retained_change_units, -8000)
        self.assertGreater(e.absolute_gain_units, 0)

    def test_all_negative_fallback(self):
        result = calculate_game(fixture((F(-1, 100),) * 3))
        self.assertEqual(result.retained_units, 8000)
        self.assertIsNone(result.gini.normalized)

    def test_synergy(self):
        game = fixture((F(1, 100),) * 3)
        changed = fixture(
            (F(1, 100),) * 3, interactions=((("org/0", "org/1"), F(1, 10)),)
        )
        result = compare_attack(
            "coordination", game, changed, ("org/0", "org/1"), ("org/0", "org/1")
        )
        self.assertGreater(effects(result)["contribution_only"].absolute_gain_units, 0)
        self.assertIn("not observed model", result.limitation)

    def test_negative_interaction_can_lose(self):
        game = fixture((F(1, 10),) * 3)
        changed = fixture(
            (F(1, 10),) * 3, interactions=((("org/0", "org/1"), F(-1, 10)),)
        )
        e = effects(
            compare_attack(
                "harmful_coordination",
                game,
                changed,
                ("org/0", "org/1"),
                ("org/0", "org/1"),
            )
        )["contribution_only"]
        self.assertLess(e.absolute_gain_units, 0)

    def test_rounding_rank_artifact(self):
        result = rounding_sensitivity(
            project_policy(calculate_game(fixture()), "equal")
        )
        self.assertIsNone(result.theoretical_alignment.spearman)
        self.assertEqual(result.realized_alignment.spearman, "1")
        self.assertEqual(len(result.rounding_distinctions), 2)
        self.assertEqual(result.order_reversals, ())
        self.assertTrue(all(v == F(10000, 3) for _, v in result.theoretical))

    def test_divisible_budget_no_rank_artifact(self):
        result = rounding_sensitivity(
            project_policy(calculate_game(fixture(), budget_units=9999), "equal")
        )
        self.assertEqual(result.rounding_distinctions, ())
        self.assertIsNone(result.realized_alignment.spearman)

    def test_overfitting_seeded_illustration(self):
        a = validation_overfitting(seed=42)
        self.assertEqual(a, validation_overfitting(seed=42))
        self.assertEqual(a.validation_f1, 1)
        self.assertLess(a.independent_f1, 1)
        self.assertIn("not a trained", a.limitation)

    def test_different_seed(self):
        self.assertNotEqual(
            validation_overfitting(seed=42), validation_overfitting(seed=43)
        )

    def test_report_reproducible(self):
        game = fixture()
        a = compare_attack("same", game, game, ("org/0",), ("org/0",))
        b = compare_attack("same", game, game, ("org/0",), ("org/0",))
        self.assertEqual(a, b)
        report = ManipulationReport(game.content_sha256, (a,), (wallet_boundary(),))
        self.assertEqual(report.content_sha256, replace(report).content_sha256)
        self.assertTrue(report.nonpayable)
        self.assertIs(report.scope, CalculationScope.COMPARISON)
        with self.assertRaises(FrozenInstanceError):
            report.nonpayable = False

    def test_fourteen_threats_declared(self):
        self.assertEqual(len(SCENARIO_CATALOG), 14)
        self.assertEqual(len(set(row[0] for row in SCENARIO_CATALOG)), 14)

    def test_resource_before_expansion(self):
        game = fixture(limits=ExactLimits(max_participants=3, max_coalitions=8))
        with self.assertRaisesRegex(RewardValidationError, "resource"):
            split_identity(game, "org/0", ("alias/a", "alias/b"))

    def test_resource_refusal_reported_unmeasured(self):
        game = fixture(limits=ExactLimits(max_participants=3, max_coalitions=8))
        result = sybil_experiment(game, "org/0", ("alias/a", "alias/b"))
        self.assertEqual(result.outcome, "inconclusive")
        self.assertIn("Not evaluated", result.observations[1])

    def test_report_preserves_seeded_validation_evidence(self):
        stress = validation_overfitting(seed=42)
        report = ManipulationReport("synthetic", validation_stress=(stress,))
        self.assertEqual(report.validation_stress[0].seed, 42)
        self.assertEqual(report.content_sha256, replace(report).content_sha256)

    def test_no_approximation(self):
        with self.assertRaises(RewardValidationError):
            ExactLimits(approximation_enabled=True)

    def test_float_weights_rejected(self):
        with self.assertRaises(RewardValidationError):
            fixture((0.1, 0.2))

    def test_incomplete_game_rejected(self):
        game = fixture()
        with self.assertRaises(RewardValidationError):
            replace(game, utilities=game.utilities[:-1])

    def test_zero_participant_rejected(self):
        with self.assertRaises(RewardValidationError):
            fixture(())

    def test_duplicate_ids_rejected(self):
        with self.assertRaises(RewardValidationError):
            additive_game((("same", F()), ("same", F())))

    def test_unknown_attacker_rejected(self):
        game = fixture()
        with self.assertRaises(RewardValidationError):
            compare_attack("wrong", game, game, ("unknown",), ("org/0",))

    def test_game_inputs_not_mutated(self):
        game = fixture()
        original = game.content_sha256
        calculate_game(game)
        split_identity(game, "org/0", ("alias/a", "alias/b"))
        self.assertEqual(game.content_sha256, original)

    def test_exact_utility_game_efficiency(self):
        game = fixture((F(1, 10**30), F(-1, 10**31), F()))
        utilities = synthetic_utilities(game)
        result = calculate_shapley(
            utilities,
            expected_request=utilities.evidence.request,
            expected_utility_sha256=utility_set_sha256(utilities),
        )
        self.assertEqual(result.sum_signed, game.utilities[-1][1])
        self.assertEqual(result.contributions[1].signed_value, F(-1, 10**31))


def participant_count_test(n):
    def test(self):
        game = fixture((F(1, 1000),) * n)
        allocation = calculate_game(game)
        self.assertEqual(len(allocation.payments), n)
        self.assertEqual(
            len(allocation.source_attribution.source_utilities.scores), 2**n
        )
        self.assertEqual(
            sum(p.total_units for p in allocation.payments) + allocation.retained_units,
            10000,
        )
        self.assertEqual(allocation.source_attribution.sum_signed, F(n, 1000))
        self.assertTrue(
            all(
                type(p.client_id) is str
                for p in allocation.request.registry.participants
            )
        )

    return test


for count in (1, 2, 3, 4, 5, 10):
    setattr(
        EconomicManipulationTests,
        f"test_generalized_{count}_participants",
        participant_count_test(count),
    )
