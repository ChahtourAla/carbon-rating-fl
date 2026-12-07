import json
import os
import subprocess
import sys
import tempfile
import unittest
from contextlib import ExitStack
from dataclasses import FrozenInstanceError, replace
from fractions import Fraction
from pathlib import Path
from unittest.mock import patch

from src.rewards.allocation import allocate_adaptive, shapley_result_sha256
from src.rewards.framework import FrameworkPolicy, RoundRequest, evaluate_round
from src.rewards.metrics import EvaluationSpec
from src.rewards.schema import RewardValidationError
from src.rewards.shapley import calculate_shapley, utility_set_sha256
from tests.test_reward_framework import observations, registry_for
from tests.test_reward_shapley import corrupt, game


def attribution_for(weights, registry=None, decisions=None, labels=(3, 7)):
    source = game(
        len(weights),
        weights=tuple(Fraction(w) for w in weights),
        registry=registry,
        decisions=decisions,
        labels=labels,
    )
    return calculate_shapley(
        source,
        expected_request=source.evidence.request,
        expected_utility_sha256=utility_set_sha256(source),
    )


def allocate(source, budget=10000, **changes):
    arguments = dict(
        expected_request=source.request,
        expected_attribution_sha256=shapley_result_sha256(source),
        budget_units=budget,
        reference_tie_order=source.participant_ids,
    )
    arguments.update(changes)
    return allocate_adaptive(source, **arguments)


class AdaptiveAllocationTests(unittest.TestCase):
    def reference(self):
        return attribution_for((Fraction(8, 100), Fraction(1, 100), Fraction(1, 100)))

    def test_reference_a_8_1_1(self):
        source = self.reference()
        result = allocate(source)
        self.assertEqual(result.status, "finalized_unpaid", result.reason)
        self.assertEqual(result.gini.standard, Fraction(7, 15))
        self.assertEqual(result.gini.normalized, Fraction(7, 10))
        self.assertEqual(result.basic_fraction, Fraction(34, 100))
        self.assertEqual(
            (result.basic_pool_units, result.bonus_pool_units), (3400, 6600)
        )
        self.assertEqual([p.total_units for p in result.payments], [6414, 1793, 1793])
        self.assertEqual(
            [p.bonus_share for p in result.payments],
            [Fraction(4, 5), Fraction(1, 10), Fraction(1, 10)],
        )
        self.assertEqual(result.retained_units, 0)

    def test_equal_positive_final_rewards_differ_by_at_most_one(self):
        source = attribution_for((Fraction(1, 100),) * 3)
        result = allocate(source)
        self.assertEqual(result.basic_fraction, Fraction(1, 5))
        self.assertEqual([p.total_units for p in result.payments], [3334, 3333, 3333])
        self.assertNotEqual(result.basic_order, result.bonus_order)

    def test_one_positive_contributor(self):
        result = allocate(attribution_for((Fraction(1, 100), 0, 0)))
        self.assertEqual(result.gini.normalized, Fraction(1))
        self.assertEqual(result.basic_fraction, Fraction(2, 5))
        self.assertEqual([p.bonus_units for p in result.payments], [6000, 0, 0])

    def test_negative_contributor_keeps_basic(self):
        source = attribution_for(
            (Fraction(8, 100), Fraction(1, 100), Fraction(-2, 100))
        )
        result = allocate(source)
        negative = result.payments[2]
        self.assertGreater(negative.basic_units, 0)
        self.assertEqual(negative.bonus_units, 0)
        self.assertEqual(negative.signed_value, Fraction(-2, 100))
        self.assertEqual(source.contributions[2].signed_value, Fraction(-2, 100))

    def test_tiny_positive_scores_same_split(self):
        large = allocate(
            attribution_for((Fraction(8, 100), Fraction(1, 100), Fraction(1, 100)))
        )
        tiny = allocate(
            attribution_for(
                (Fraction(8, 100000), Fraction(1, 100000), Fraction(1, 100000))
            )
        )
        self.assertEqual(
            [p.total_units for p in large.payments],
            [p.total_units for p in tiny.payments],
        )
        self.assertEqual(large.basic_fraction, tiny.basic_fraction)

    def test_general_counts_and_labels(self):
        for n in (1, 2, 3, 4, 5, 10):
            source = attribution_for(
                tuple(Fraction(i + 1, 1000) for i in range(n)),
                labels=(10, 20, 30, 40, 50),
            )
            result = allocate(source)
            with self.subTest(n=n):
                self.assertEqual(result.status, "finalized_unpaid", result.reason)
                self.assertEqual(len(result.payments), n)
                self.assertEqual(sum(p.total_units for p in result.payments), 10000)
                self.assertTrue(
                    Fraction(1, 5) <= result.basic_fraction <= Fraction(2, 5)
                )

    def test_five_equal_positive_example(self):
        result = allocate(attribution_for((Fraction(1, 100),) * 5))
        self.assertEqual([p.total_units for p in result.payments], [2000] * 5)

    def test_small_budget_pool_apportionment(self):
        result = allocate(self.reference(), budget=2)
        self.assertEqual(result.exact_basic_units, Fraction(68, 100))
        self.assertEqual((result.basic_pool_units, result.bonus_pool_units), (1, 1))
        self.assertEqual(sum(p.total_units for p in result.payments), 2)

    def test_exact_half_pool_tie_basic_first(self):
        # q=[2,1] gives normalized Gini=1/3 and alpha=4/15: no half;
        # q=[3,1] gives normalized Gini=1/2 and alpha=3/10.
        result = allocate(
            attribution_for((Fraction(3, 100), Fraction(1, 100))), budget=5
        )
        self.assertEqual(result.exact_basic_units, Fraction(3, 2))
        self.assertEqual((result.basic_pool_units, result.bonus_pool_units), (2, 3))
        self.assertEqual(result.pool_order, ("basic", "bonus"))

    def test_multiple_budgets_reconcile_exactly(self):
        source = self.reference()
        for budget in (0, 1, 2, 3, 7, 101, 10**50):
            result = allocate(source, budget)
            self.assertTrue(result.reconciled)
            self.assertEqual(
                sum(p.total_units for p in result.payments) + result.retained_units,
                budget,
            )
            self.assertEqual(result.basic_pool_units + result.bonus_pool_units, budget)
            self.assertTrue(all(p.total_units >= 0 for p in result.payments))

    def test_basic_ineligible_accepted_participant_remains_in_source(self):
        registry = registry_for(3)
        decisions = observations(registry, 2)
        decisions = (replace(decisions[0], basic_eligible=False),) + decisions[1:]
        source = attribution_for(
            (Fraction(8, 100), Fraction(1, 100), Fraction(1, 100)), registry, decisions
        )
        result = allocate(source)
        self.assertEqual(result.payments[0].total_units, 0)
        self.assertEqual(result.payments[0].signed_value, Fraction(8, 100))
        self.assertEqual(len(result.gini.population), 2)
        self.assertEqual(len(result.source_attribution.contributions), 3)

    def test_bonus_denied_included_as_zero_in_gini(self):
        registry = registry_for(3)
        decisions = observations(registry, 2)
        decisions = (replace(decisions[0], bonus_allowed=False),) + decisions[1:]
        result = allocate(
            attribution_for(
                (Fraction(8, 100), Fraction(1, 100), Fraction(1, 100)),
                registry,
                decisions,
            )
        )
        self.assertGreater(result.payments[0].basic_units, 0)
        self.assertEqual(result.payments[0].bonus_units, 0)
        self.assertEqual(dict(result.gini.scores)[registry.ids[0]], 0)

    def test_pending_bonus_eligibility_holds(self):
        source = self.reference()
        altered = corrupt(
            source,
            contributions=(corrupt(source.contributions[0], bonus_eligible=None),)
            + source.contributions[1:],
        )
        result = allocate_adaptive(
            altered,
            expected_request=source.request,
            expected_attribution_sha256=shapley_result_sha256(source),
            budget_units=10000,
        )
        self.assertEqual(result.status, "held")
        self.assertEqual(result.payments, ())

    def test_repeatable_and_no_input_mutation(self):
        source = self.reference()
        before = shapley_result_sha256(source)
        self.assertEqual(allocate(source), allocate(source))
        self.assertEqual(shapley_result_sha256(source), before)
        with self.assertRaises(FrozenInstanceError):
            allocate(source).budget_units = 1

    def test_arbitrary_ids_and_display_order(self):
        registry = registry_for(3)
        registry = replace(
            registry,
            participants=tuple(
                replace(p, participant_id=name, client_id=None)
                for p, name in zip(
                    registry.participants, ("lab/a", "org+b", "institute z")
                )
            ),
        )
        weights = (Fraction(8, 100), Fraction(1, 100), Fraction(1, 100))
        a = allocate(attribution_for(weights, registry=registry))
        other = replace(
            registry,
            participants=tuple(
                replace(p, display_name="Changed")
                for p in reversed(registry.participants)
            ),
        )
        b = allocate(
            attribution_for(
                weights,
                registry=other,
                decisions=tuple(reversed(observations(other, 2))),
            )
        )
        self.assertEqual(
            [p.total_units for p in a.payments], [p.total_units for p in b.payments]
        )

    def test_negative_budget_and_float_budget_rejected(self):
        for value in (-1, 1.0, True):
            with self.assertRaises(RewardValidationError):
                allocate(self.reference(), value)

    def test_wrong_hash_context_and_precision_hold(self):
        from decimal import Decimal

        source = self.reference()
        for changes in (
            {"expected_attribution_sha256": "0" * 64},
            {
                "expected_request": replace(
                    source.request,
                    evidence_reference=replace(
                        source.request.evidence_reference, sha256="3" * 64
                    ),
                )
            },
            {
                "expected_request": replace(
                    source.request,
                    policy=replace(source.request.policy, precision=Decimal("0.001")),
                )
            },
        ):
            result = allocate(source, **changes)
            self.assertEqual(result.status, "held")
            self.assertIsNone(result.retained_units)
        from src.rewards.framework import ExactLimits

        expanded = replace(
            source, limits=ExactLimits(max_participants=13, max_coalitions=8192)
        )
        self.assertEqual(allocate(expanded).status, "held")

    def test_exact_json_output_and_payment_record_validation(self):
        result = allocate(self.reference())
        report = json.loads(json.dumps(result.to_dict()))
        self.assertEqual(Fraction(**report["gini"]["normalized"]), Fraction(7, 10))
        with self.assertRaises(RewardValidationError):
            replace(result, basic_pool_units=0)
        for changes in (
            {"basic_pool_units": float(result.basic_pool_units)},
            {"exact_basic_units": int(result.exact_basic_units)},
            {"retained_units": False},
        ):
            with (
                self.subTest(changes=changes),
                self.assertRaises(RewardValidationError),
            ):
                replace(result, **changes)

    def test_import_and_calculate_without_models_or_files(self):
        completed = subprocess.run(
            [
                sys.executable,
                "-c",
                "import sys; import src.rewards.allocation; assert not {'xgboost','flwr','web3','rizemind','src.v7_runtime'}.intersection(sys.modules)",
            ],
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(completed.returncode, 0, completed.stderr)
        source = self.reference()
        with (
            patch("builtins.open", side_effect=AssertionError("file read")),
            patch("socket.socket.connect", side_effect=AssertionError("network")),
        ):
            result = allocate(source)
        self.assertEqual(result.status, "finalized_unpaid")


class V7AdaptiveIntegrationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from src.rewards.runner import run_offline
        from tests.test_reward_runner import make_bundle, synthetic_context

        cls.temp = tempfile.TemporaryDirectory()
        root = Path(cls.temp.name)
        cls.bundle = root / "inputs"
        cls.pin = make_bundle(cls.bundle, rounds=3)
        cls.identity, cls.registry = synthetic_context()
        cls.output = root / "run"
        with patch.dict(os.environ, {"V7_PHASE_GATEWAY": ""}):
            cls.training = run_offline(
                bundle_root=cls.bundle,
                expected_manifest_sha256=cls.pin,
                identity=cls.identity,
                registry=cls.registry,
                output=cls.output,
            )

    @classmethod
    def tearDownClass(cls):
        cls.temp.cleanup()

    def test_complete_round2_round3_path_without_reward_time_training(self):
        from src.rewards.adapters.v7 import V7Adapter, participant_registry
        from src.rewards.evidence import digest
        from src.rewards.shapley import utility_set_sha256

        before = {
            p: digest(p.read_bytes()) for p in self.output.rglob("*") if p.is_file()
        }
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
            mocks = [
                stack.enter_context(patch(t, side_effect=AssertionError("forbidden")))
                for t in targets
            ]
            for round_id in (2, 3):
                adapter = V7Adapter(self.output, self.bundle, self.registry)
                request = RoundRequest(
                    self.identity,
                    round_id,
                    participant_registry(self.identity, self.registry),
                    FrameworkPolicy(),
                    adapter.adapter_id,
                    self.training.run_manifest,
                    self.training.round_manifests[round_id - 1],
                )
                utilities = evaluate_round(
                    adapter, request, EvaluationSpec("macro_f1", (0, 1, 2))
                )
                source = calculate_shapley(
                    utilities,
                    expected_request=request,
                    expected_utility_sha256=utility_set_sha256(utilities),
                )
                result = allocate(source)
                self.assertEqual(result.status, "finalized_unpaid", result.reason)
                self.assertEqual(
                    sum(p.total_units for p in result.payments) + result.retained_units,
                    10000,
                )
            for mocked in mocks:
                mocked.assert_not_called()
        self.assertEqual(
            before,
            {p: digest(p.read_bytes()) for p in self.output.rglob("*") if p.is_file()},
        )
