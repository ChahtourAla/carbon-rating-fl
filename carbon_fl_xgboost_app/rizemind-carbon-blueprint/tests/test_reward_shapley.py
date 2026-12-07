import json
import os
import subprocess
import sys
import tempfile
import unittest
from contextlib import ExitStack
from dataclasses import FrozenInstanceError, fields, replace
from decimal import Decimal
from fractions import Fraction
from math import lcm
from pathlib import Path
from unittest.mock import patch

from src.rewards.framework import (
    ExactLimits,
    FrameworkPolicy,
    RoundRequest,
    UtilityScore,
    UtilitySet,
    VerifiedRound,
    enumerate_coalitions,
)
from src.rewards.metrics import EvaluationSpec
from src.rewards.schema import (
    ArtifactReference,
    CalculationScope,
    RewardValidationError,
)
from src.rewards.shapley import AttributionStatus, calculate_shapley, utility_set_sha256
from tests.test_reward_framework import observations, registry_for


def game(
    n,
    utility=None,
    weights=None,
    registry=None,
    decisions=None,
    labels=(3, 7),
    limits=ExactLimits(),
):
    registry = registry or registry_for(n)
    ref = ArtifactReference("synthetic_verified_round.json", "1" * 64)
    request = RoundRequest(
        registry.identity,
        2,
        registry,
        FrameworkPolicy(),
        "exact_game_fixture",
        ref,
        ref,
    )
    evidence = VerifiedRound(
        request, ref, ref, observations(registry, 2) if decisions is None else decisions
    )
    groups = enumerate_coalitions(registry.ids, limits)
    weights = (
        weights
        if weights is not None
        else tuple(Fraction(i + 1, 1000) for i in range(n))
    )
    values = [
        utility(group)
        if utility
        else sum((weights[registry.ids.index(p)] for p in group), Fraction())
        for group in groups
    ]
    metrics = [Fraction(1, 2) + value for value in values]
    assert all(Fraction() <= value <= 1 for value in metrics)
    # Symmetric K-class confusion counts give exactly a/D Macro-F1.
    # Common D keeps the same validation sample count for every coalition.
    denominator = lcm(*(value.denominator for value in metrics))
    scores = []
    for group, value, metric in zip(groups, values, metrics):
        correct = int(metric * denominator)
        counts = []
        for i in range(len(labels)):
            row = [0] * len(labels)
            row[i] = correct
            row[(i + 1) % len(labels)] = denominator - correct
            counts.append(tuple(row))
        scores.append(UtilityScore(group, ref, metric, value, tuple(counts)))
    return UtilitySet(
        evidence,
        EvaluationSpec("macro_f1", labels),
        ref,
        ref,
        "2" * 64,
        tuple(scores),
        limits,
    )


def corrupt(record, **changes):
    """Simulate incorrectly deserialized data without mutating the original."""
    result = object.__new__(type(record))
    for field in fields(record):
        object.__setattr__(
            result, field.name, changes.get(field.name, getattr(record, field.name))
        )
    return result


class ExactShapleyTests(unittest.TestCase):
    def calculate(self, source, **changes):
        kwargs = dict(
            expected_request=source.evidence.request,
            expected_utility_sha256=utility_set_sha256(source),
        )
        kwargs.update(changes)
        return calculate_shapley(source, **kwargs)

    def values(self, source):
        result = self.calculate(source)
        self.assertIs(result.status, AttributionStatus.COMPLETE, result.hold_reason)
        self.assertTrue(result.efficiency_verified)
        return tuple(c.signed_value for c in result.contributions)

    def assert_held(self, source, altered, **changes):
        kwargs = dict(
            expected_request=source.evidence.request,
            expected_utility_sha256=utility_set_sha256(source),
        )
        kwargs.update(changes)
        result = calculate_shapley(altered, **kwargs)
        self.assertIs(result.status, AttributionStatus.HELD)
        self.assertEqual(result.contributions, ())
        self.assertIsNone(result.sum_signed)
        self.assertFalse(result.efficiency_verified)
        self.assertTrue(result.hold_reason)
        return result

    def test_one_participant(self):
        self.assertEqual(
            self.values(game(1, weights=(Fraction(-1, 9),))), (Fraction(-1, 9),)
        )

    def test_two_participant_coalition_differences(self):
        source = game(
            2,
            utility=lambda group: Fraction(1, 5)
            if len(group) == 2
            else Fraction(1, 10)
            if group == ("participant-00",)
            else Fraction(),
        )
        self.assertEqual(self.values(source), (Fraction(3, 20), Fraction(1, 20)))

    def test_three_participant_signed_reference(self):
        self.assertEqual(
            self.values(
                game(3, weights=(Fraction(8, 100), Fraction(1, 100), Fraction(-2, 100)))
            ),
            (Fraction(8, 100), Fraction(1, 100), Fraction(-2, 100)),
        )

    def test_four_participant_additive(self):
        self.assertEqual(
            self.values(game(4)), tuple(Fraction(i + 1, 1000) for i in range(4))
        )

    def test_five_participant_additive(self):
        self.assertEqual(
            self.values(game(5)), tuple(Fraction(i + 1, 1000) for i in range(5))
        )

    def test_ten_participant_additive(self):
        source = game(10)
        self.assertEqual(len(source.scores), 1024)
        self.assertEqual(
            self.values(source), tuple(Fraction(i + 1, 1000) for i in range(10))
        )

    def test_exact_efficiency(self):
        source = game(5, utility=lambda group: Fraction(len(group) ** 2, 100))
        result = self.calculate(source)
        self.assertEqual(result.sum_signed, source.scores[-1].utility)
        self.assertEqual(result.sum_signed, Fraction(1, 4))

    def test_symmetric_unanimity_game(self):
        self.assertEqual(
            self.values(
                game(
                    3,
                    utility=lambda group: Fraction(3, 10)
                    if len(group) == 3
                    else Fraction(),
                )
            ),
            (Fraction(1, 10),) * 3,
        )

    def test_dummy_participant(self):
        self.assertEqual(
            self.values(game(2, weights=(Fraction(1, 10), Fraction()))),
            (Fraction(1, 10), Fraction()),
        )

    def test_additivity_across_games(self):
        def f(group):
            return Fraction(len(group), 100)

        def g(group):
            return Fraction(1, 10) if len(group) == 3 else Fraction()

        a, b, c = (
            self.values(game(3, utility=f)),
            self.values(game(3, utility=g)),
            self.values(game(3, utility=lambda group: f(group) + g(group))),
        )
        self.assertEqual(c, tuple(x + y for x, y in zip(a, b)))

    def test_pair_synergy(self):
        source = game(
            2,
            utility=lambda group: sum(
                (
                    Fraction(2, 100) if p == "participant-00" else Fraction(-1, 100)
                    for p in group
                ),
                Fraction(),
            )
            + (Fraction(6, 100) if len(group) == 2 else Fraction()),
        )
        self.assertEqual(self.values(source), (Fraction(5, 100), Fraction(2, 100)))

    def test_all_zero_contributions(self):
        result = self.calculate(game(4, weights=(Fraction(),) * 4))
        self.assertTrue(
            all(c.signed_value == c.bonus_score == 0 for c in result.contributions)
        )
        self.assertEqual(result.sum_signed, 0)

    def test_tiny_signed_fractions_preserved(self):
        tiny = Fraction(1, 10**40)
        self.assertEqual(self.values(game(2, weights=(tiny, -tiny))), (tiny, -tiny))

    def test_negative_full_utility_with_positive_individual(self):
        result = self.calculate(game(2, weights=(Fraction(1, 100), Fraction(-8, 100))))
        self.assertIs(result.status, AttributionStatus.COMPLETE)
        self.assertEqual(result.full_utility, Fraction(-7, 100))
        self.assertGreater(result.contributions[0].bonus_score, 0)

    def test_positive_total_differs_from_signed_total(self):
        result = self.calculate(
            game(3, weights=(Fraction(8, 100), Fraction(1, 100), Fraction(-2, 100)))
        )
        self.assertEqual(
            sum(c.bonus_score for c in result.contributions), Fraction(9, 100)
        )
        self.assertEqual(result.sum_signed, Fraction(7, 100))

    def test_zero_participants_is_explicitly_held(self):
        source = game(0)
        result = self.assert_held(source, source)
        self.assertIn("zero participants", result.hold_reason)

    def test_arbitrary_string_ids_and_non_numeric_clients(self):
        registry = registry_for(3)
        registry = replace(
            registry,
            participants=tuple(
                replace(p, participant_id=name, client_id=None)
                for p, name in zip(
                    registry.participants, ("Lab Z", "university/a", "org+b")
                )
            ),
        )
        self.assertEqual(
            self.values(game(3, registry=registry)),
            (Fraction(1, 1000), Fraction(2, 1000), Fraction(3, 1000)),
        )

    def test_registry_and_observation_order_independent(self):
        source = game(4)
        registry = replace(
            source.evidence.request.registry,
            participants=tuple(reversed(source.evidence.request.registry.participants)),
        )
        other = game(
            4, registry=registry, decisions=tuple(reversed(observations(registry, 2)))
        )
        self.assertEqual(self.values(source), self.values(other))

    def test_no_dependence_on_class_count(self):
        weights = (Fraction(1, 20), Fraction(-1, 100))
        self.assertEqual(
            self.values(game(2, weights=weights, labels=(0, 1))),
            self.values(game(2, weights=weights, labels=(10, 20, 30, 40, 50))),
        )

    def test_resource_limits_enforced_before_attribution(self):
        source = game(3)
        self.assert_held(
            source, source, limits=ExactLimits(max_participants=2, max_coalitions=4)
        )

    def test_approved_limits_cannot_expand(self):
        source = game(2, limits=ExactLimits(max_participants=2, max_coalitions=4))
        self.assert_held(source, source, limits=ExactLimits())

    def test_no_automatic_approximation(self):
        with self.assertRaises(RewardValidationError):
            ExactLimits(method="approximate")
        self.assertEqual(self.calculate(game(2)).method, "exact")

    def test_positive_zero_negative_bonus_rules(self):
        result = self.calculate(
            game(3, weights=(Fraction(1, 10), Fraction(), Fraction(-1, 20)))
        )
        self.assertEqual(
            [c.bonus_eligible for c in result.contributions], [True, False, False]
        )
        self.assertEqual(
            [c.bonus_reason for c in result.contributions],
            ["positive_eligible", "zero_contribution", "negative_contribution"],
        )
        self.assertTrue(all(c.basic_eligible for c in result.contributions))

    def test_payment_ineligible_participant_stays_in_game(self):
        registry = registry_for(2)
        decisions = observations(registry, 2)
        decisions = (replace(decisions[0], basic_eligible=False), decisions[1])
        result = self.calculate(
            game(
                2,
                registry=registry,
                decisions=decisions,
                weights=(Fraction(1, 10), Fraction(1, 20)),
            )
        )
        first = result.contributions[0]
        self.assertEqual(first.signed_value, Fraction(1, 10))
        self.assertEqual(first.positive_score, Fraction(1, 10))
        self.assertEqual(first.bonus_score, 0)
        self.assertEqual(len(result.contributions), 2)

    def test_explicit_bonus_permission_is_separate_from_pending_flag(self):
        registry = registry_for(2)
        decisions = observations(registry, 2)
        decisions = (replace(decisions[0], bonus_allowed=False), decisions[1])
        result = self.calculate(game(2, registry=registry, decisions=decisions))
        self.assertTrue(result.contributions[0].basic_eligible)
        self.assertFalse(result.contributions[0].bonus_eligible)
        self.assertEqual(result.contributions[0].bonus_reason, "bonus_not_allowed")
        self.assertGreater(result.contributions[1].bonus_score, 0)

    def test_rejected_or_missing_update_cannot_complete_game(self):
        source = game(2)
        decisions = source.evidence.participation
        for change in (
            {"accepted": False},
            {"update_reference": None},
            {"identity_reference": None},
        ):
            evidence = corrupt(
                source.evidence,
                participation=(corrupt(decisions[0], **change), decisions[1]),
            )
            self.assert_held(source, corrupt(source, evidence=evidence))

    def test_missing_coalition_holds(self):
        source = game(3)
        self.assert_held(source, corrupt(source, scores=source.scores[:-1]))

    def test_duplicate_coalition_holds(self):
        source = game(3)
        self.assert_held(
            source, corrupt(source, scores=source.scores[:-1] + source.scores[:1])
        )

    def test_unknown_and_duplicate_members_hold(self):
        source = game(2)
        for members in (("unknown",), ("participant-00", "participant-00")):
            self.assert_held(
                source,
                corrupt(
                    source,
                    scores=(
                        source.scores[0],
                        replace(source.scores[1], members=members),
                    )
                    + source.scores[2:],
                ),
            )

    def test_wrong_run_round_and_scope_rejected(self):
        source = game(2)
        for identity in (
            replace(source.evidence.request.identity, run_id="other"),
            replace(
                source.evidence.request.identity, scope=CalculationScope.COMPARISON
            ),
        ):
            registry = replace(source.evidence.request.registry, identity=identity)
            altered = game(2, registry=registry)
            self.assert_held(source, altered)
        self.assert_held(
            source,
            corrupt(
                source,
                evidence=corrupt(
                    source.evidence,
                    request=corrupt(source.evidence.request, round_id=3),
                ),
            ),
        )

    def test_wrong_policy_and_evidence_hashes_hold(self):
        source = game(2)
        for field in ("policy_reference", "completion_reference"):
            self.assert_held(
                source,
                replace(
                    source,
                    evidence=replace(
                        source.evidence,
                        **{field: ArtifactReference("other.json", "3" * 64)},
                    ),
                ),
            )
        self.assert_held(source, source, expected_utility_sha256="0" * 64)

    def test_wrong_validation_and_specification_hold(self):
        source = game(2)
        self.assert_held(
            source,
            replace(
                source, validation_reference=ArtifactReference("other.csv", "4" * 64)
            ),
        )
        self.assert_held(
            source,
            replace(
                source, preprocessing_reference=ArtifactReference("other.bin", "4" * 64)
            ),
        )
        self.assert_held(
            source, replace(source, spec=EvaluationSpec("macro_f1", (0, 1)))
        )

    def test_float_decimal_integer_utilities_rejected(self):
        source = game(2)
        for value in (0.0, Decimal("0"), 0):
            altered = replace(source.scores[0], utility=value)
            self.assert_held(
                source, corrupt(source, scores=(altered,) + source.scores[1:])
            )

    def test_nonzero_empty_utility_rejected(self):
        source = game(2)
        altered = replace(source.scores[0], utility=Fraction(1, 100))
        self.assert_held(source, corrupt(source, scores=(altered,) + source.scores[1:]))

    def test_missing_input_is_held(self):
        source = game(2)
        self.assert_held(source, None)

    def test_round1_is_not_applicable(self):
        source = game(2)
        request = replace(source.evidence.request, round_id=1)
        self.assert_held(source, source, expected_request=request)

    def test_repeated_results_immutable_inputs_unchanged(self):
        source = game(4)
        before = utility_set_sha256(source)
        a, b = self.calculate(source), self.calculate(source)
        self.assertEqual(a, b)
        self.assertEqual(utility_set_sha256(source), before)
        with self.assertRaises(FrozenInstanceError):
            a.sum_signed = Fraction()

    def test_lossless_json_fraction_output(self):
        result = self.calculate(
            game(3, weights=(Fraction(8, 100), Fraction(1, 100), Fraction(-2, 100)))
        )
        output = json.loads(json.dumps(result.to_dict()))
        self.assertEqual(
            Fraction(**output["contributions"][2]["signed_value"]), Fraction(-2, 100)
        )
        self.assertEqual(Fraction(**output["sum_signed"]), Fraction(7, 100))

    def test_forged_efficiency_result_rejected(self):
        result = self.calculate(game(2))
        with self.assertRaises(RewardValidationError):
            replace(result, sum_signed=Fraction())

    def test_failed_efficiency_check_holds_all_contributions(self):
        source = game(3)
        with patch("src.rewards.shapley.comb", return_value=1):
            result = self.assert_held(source, source)
        self.assertIn("efficiency", result.hold_reason)

    def test_malformed_source_limits_hold(self):
        source = game(2)
        self.assert_held(source, corrupt(source, limits=None))

    def test_pure_import_and_calculation_no_files_or_training(self):
        code = "import sys; import src.rewards.shapley; assert not {'xgboost','flwr','web3','rizemind','src.client','src.v7_runtime'}.intersection(sys.modules)"
        completed = subprocess.run(
            [sys.executable, "-c", code], capture_output=True, text=True, check=False
        )
        self.assertEqual(completed.returncode, 0, completed.stderr)
        source = game(3)
        pin = utility_set_sha256(source)
        with (
            patch("builtins.open", side_effect=AssertionError("file read forbidden")),
            patch(
                "socket.socket.connect", side_effect=AssertionError("network forbidden")
            ),
        ):
            result = calculate_shapley(
                source,
                expected_request=source.evidence.request,
                expected_utility_sha256=pin,
            )
        self.assertIs(result.status, AttributionStatus.COMPLETE, result.hold_reason)


class V7ShapleyIntegrationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from src.rewards.runner import run_offline
        from tests.test_reward_runner import make_bundle, synthetic_context

        cls.temporary = tempfile.TemporaryDirectory()
        base = Path(cls.temporary.name)
        cls.bundle = base / "inputs"
        cls.pin = make_bundle(cls.bundle, rounds=3)
        cls.identity, cls.registry = synthetic_context()
        cls.output = base / "run"
        with patch.dict(os.environ, {"V7_PHASE_GATEWAY": ""}):
            cls.training_result = run_offline(
                bundle_root=cls.bundle,
                expected_manifest_sha256=cls.pin,
                identity=cls.identity,
                registry=cls.registry,
                output=cls.output,
            )

    @classmethod
    def tearDownClass(cls):
        cls.temporary.cleanup()

    def utilities(self, round_id=2):
        from src.rewards.adapters.v7 import V7Adapter, participant_registry
        from src.rewards.framework import evaluate_round

        adapter = V7Adapter(self.output, self.bundle, self.registry)
        request = RoundRequest(
            self.identity,
            round_id,
            participant_registry(self.identity, self.registry),
            FrameworkPolicy(),
            adapter.adapter_id,
            self.training_result.run_manifest,
            self.training_result.round_manifests[round_id - 1],
        )
        return evaluate_round(adapter, request, EvaluationSpec("macro_f1", (0, 1, 2)))

    def test_genuine_step6_round2_and_round3_efficiency(self):
        for round_id in (2, 3):
            source = self.utilities(round_id)
            result = calculate_shapley(
                source,
                expected_request=source.evidence.request,
                expected_utility_sha256=utility_set_sha256(source),
            )
            self.assertIs(result.status, AttributionStatus.COMPLETE, result.hold_reason)
            self.assertEqual(len(result.contributions), 3)
            self.assertEqual(result.sum_signed, source.scores[-1].utility)
            self.assertTrue(
                all(type(c.signed_value) is Fraction for c in result.contributions)
            )
            # Independent small-N permutation oracle, used only in this test.
            from itertools import permutations

            ids = result.participant_ids
            values = {frozenset(s.members): s.utility for s in source.scores}
            oracle = dict.fromkeys(ids, Fraction())
            orders = tuple(permutations(ids))
            for order in orders:
                current = frozenset()
                for participant in order:
                    added = current | {participant}
                    oracle[participant] += (values[added] - values[current]) / len(
                        orders
                    )
                    current = added
            self.assertEqual(
                {c.participant_id: c.signed_value for c in result.contributions}, oracle
            )

    def test_no_v7_training_blockchain_or_evidence_mutation(self):
        source = self.utilities()
        before = {p: p.read_bytes() for p in self.output.rglob("*") if p.is_file()}
        targets = (
            "xgboost.train",
            "src.client.FlowerClient.fit",
            "src.task.evaluate_booster",
            "src.v7_runtime.server_components",
            "src.v7_runtime.V7Shapley.close_round",
            "src.server._safe_swarm_distribute",
            "src.server._submit_contract_transaction",
            "web3.eth.Eth.send_transaction",
            "web3.eth.Eth.send_raw_transaction",
            "eth_account.Account.sign_transaction",
            "socket.socket.connect",
            "socket.socket.connect_ex",
        )
        with ExitStack() as stack:
            guards = [
                stack.enter_context(patch(t, side_effect=AssertionError("forbidden")))
                for t in targets
            ]
            result = calculate_shapley(
                source,
                expected_request=source.evidence.request,
                expected_utility_sha256=utility_set_sha256(source),
            )
            self.assertIs(result.status, AttributionStatus.COMPLETE)
            for guard in guards:
                guard.assert_not_called()
        self.assertEqual(
            before, {p: p.read_bytes() for p in self.output.rglob("*") if p.is_file()}
        )
