"""Genuine synthetic V7 adapter evidence and isolated adversarial safety tests."""

import os
import subprocess
import sys
import unittest
from contextlib import ExitStack
from dataclasses import replace
from fractions import Fraction as F
from pathlib import Path
from unittest.mock import patch

from src.rewards.approval import ReviewStore, inspect_review
from src.rewards.comparison import compare_policies
from src.rewards.evidence import digest
from src.rewards.framework import ExactLimits
from src.rewards.manipulation import (
    ManipulationReport,
    calculate_game,
    probe_adapter_evaluation,
    probe_settlement,
    wallet_boundary,
)
from src.rewards.manipulation_scenarios import additive_game, synthetic_utilities
from src.rewards.metrics import EvaluationSpec
from src.rewards.schema import ArtifactReference, RewardValidationError
from src.rewards.shapley import AttributionStatus, calculate_shapley, utility_set_sha256
from src.rewards.storage import RewardLedger, _facts
from tests import test_reward_completion as completion_fixtures
from tests.test_reward_approval import action_for, policy, submit
from tests.test_reward_settlement import make_case, prepare
from tests.test_reward_shapley import corrupt


class ManipulationSafetyTests(unittest.TestCase):
    def test_no_model_or_payment_dependency(self):
        script = "import sys; import src.rewards.manipulation; assert not any(n in sys.modules for n in ('xgboost','web3','src.rewards.adapters.v7','src.v7_runtime'))"
        result = subprocess.run(
            [sys.executable, "-c", script],
            capture_output=True,
            text=True,
            env=os.environ.copy(),
        )
        self.assertEqual(result.returncode, 0, result.stderr)

    def test_report_not_accepted_allocation(self):
        with self.assertRaises(RewardValidationError):
            _facts(ManipulationReport("synthetic", workflow=(wallet_boundary(),)))

    def test_missing_coalition_cannot_be_zero(self):
        game = additive_game((("a", F(1, 100)), ("b", F())))
        utilities = synthetic_utilities(game)
        modified = corrupt(utilities, scores=utilities.scores[:-1])
        result = calculate_shapley(
            modified,
            expected_request=utilities.evidence.request,
            expected_utility_sha256=utility_set_sha256(utilities),
        )
        self.assertIs(result.status, AttributionStatus.HELD)
        self.assertEqual(result.contributions, ())

    def test_unresolved_eligibility_not_silently_zero(self):
        game = additive_game((("a", F(1, 100)),))
        utilities = synthetic_utilities(game)
        decision = corrupt(utilities.evidence.participation[0], bonus_allowed=None)
        altered = corrupt(
            utilities, evidence=corrupt(utilities.evidence, participation=(decision,))
        )
        result = calculate_shapley(
            altered,
            expected_request=utilities.evidence.request,
            expected_utility_sha256=utility_set_sha256(utilities),
        )
        self.assertIs(result.status, AttributionStatus.HELD)
        self.assertFalse(result.contributions)

    def test_small_budget_reconciles(self):
        game = additive_game(tuple((f"id-{i}", F(1, 1000)) for i in range(10)))
        allocation = calculate_game(game, budget_units=1)
        self.assertEqual(sum(p.total_units for p in allocation.payments), 1)

    def test_report_cannot_enable_payment(self):
        with self.assertRaises(RewardValidationError):
            ManipulationReport("test", nonpayable=False)

    def test_exact_no_float_output(self):
        game = additive_game((("id", F(1, 10**30)),))
        record = calculate_game(game)
        self.assertEqual(
            record.source_attribution.contributions[0].signed_value, F(1, 10**30)
        )

    def test_unknown_interaction(self):
        with self.assertRaises(RewardValidationError):
            additive_game((("a", F()),), interactions=((("ghost",), F(1, 10)),))

    def test_resource_limit_before_game_evaluation(self):
        with self.assertRaisesRegex(RewardValidationError, "resource"):
            additive_game(
                tuple((f"id-{i}", F()) for i in range(13)), limits=ExactLimits()
            )

    def test_modified_draft_identity_rejected(self):
        helper, _ = make_case(self, maximum=2)
        candidate = prepare(helper).draft.to_dict()
        candidate["identity"]["run_id"] = "another_attempt"
        result = probe_settlement(
            helper.ledger,
            helper.identity,
            helper.adapter,
            terminal_reference=helper.pin,
            candidate=candidate,
        )
        self.assertEqual(result.outcome, "blocked_by_completion_gate")

    def test_preserve_existing_review_and_ledger(self):
        helper, _ = make_case(self, maximum=2)
        draft = prepare(helper).draft
        with ReviewStore(helper.root / "reviews.sqlite3") as reviews:
            approved = submit(reviews, helper, draft)
            self.assertTrue(approved.accepted_for_offline_research)
            ledger_before = tuple(helper.ledger._connection.iterdump())
            review_before = tuple(reviews._connection.iterdump())
            observed = probe_settlement(
                helper.ledger,
                helper.identity,
                helper.adapter,
                terminal_reference=helper.pin,
                candidate=draft,
            )
            report = ManipulationReport(
                draft.content_sha256, workflow=(observed, wallet_boundary())
            )
            self.assertEqual(report.content_sha256, replace(report).content_sha256)
            self.assertEqual(tuple(helper.ledger._connection.iterdump()), ledger_before)
            self.assertEqual(tuple(reviews._connection.iterdump()), review_before)
            self.assertEqual(prepare(helper).draft, draft)


class V7AdversarialIntegrationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        completion_fixtures.V7CompletionTests.setUpClass()
        cls.addClassCleanup(completion_fixtures.V7CompletionTests.doClassCleanups)

    def fixture(self, name="normal", omit=()):
        helper = completion_fixtures.V7CompletionTests()
        helper.setUp()
        self.addCleanup(helper.doCleanups)
        helper.load_case(name, omit)
        return helper

    def request(self, helper):
        return helper.ledger.list_allocations(helper.identity)[1].request

    def test_full_pipeline_to_adversarial_report(self):
        helper = self.fixture()
        draft = prepare(helper).draft
        self.assertIsNotNone(draft)
        with ReviewStore(helper.root / "reviews.sqlite3") as reviews:
            approved = submit(reviews, helper, draft, action_for(draft), policy())
            self.assertTrue(approved.accepted_for_offline_research)
            comparison = compare_policies(
                helper.ledger,
                helper.identity,
                helper.adapter,
                terminal_reference=helper.pin,
            )
            self.assertIsNotNone(comparison.report, comparison.reasons)
            actual = probe_settlement(
                helper.ledger,
                helper.identity,
                helper.adapter,
                terminal_reference=helper.pin,
            )
            observed = replace(actual, experiment_type="C_adapter")
            report = ManipulationReport(
                draft.content_sha256, workflow=(observed, wallet_boundary())
            )
            self.assertEqual(report.workflow[0].outcome, "not_observed")
            self.assertEqual(report.workflow[0].experiment_type, "C_adapter")
            self.assertTrue(report.nonpayable)
            self.assertEqual(comparison.report.primary.included_round_ids, (2, 3))

    def assert_evaluation_rejected(self, helper):
        result = probe_adapter_evaluation(
            helper.adapter,
            self.request(helper),
            EvaluationSpec("macro_f1", (0, 1, 2)),
            ExactLimits(),
        )
        self.assertEqual(result.outcome, "blocked_by_validation")
        self.assertEqual(result.experiment_type, "C_adapter")

    def test_zero_prediction_change_updates_are_not_empty_slices(self):
        helper = self.fixture("early")
        result = helper.adapter.evaluate_round(
            self.request(helper), EvaluationSpec("macro_f1", (0, 1, 2)), ExactLimits()
        )
        self.assertTrue(all(score.utility == 0 for score in result.scores))
        # eta=0 updates still have real multiclass trees; not an empty no-op payload.
        self.assertEqual(len(result.scores), 8)
        self.assertTrue(helper.adapter.verify_round(self.request(helper)).participation)

    def test_empty_tree_update_is_not_supported(self):
        import json

        from src.rewards.evidence import model_metadata

        helper = self.fixture()
        path = helper.output / "rounds/round_000002/updates/0_calyx.json"
        model = json.loads(path.read_bytes())
        trees = model["learner"]["gradient_booster"]["model"]
        trees["trees"], trees["tree_info"] = [], []
        trees["iteration_indptr"] = [0]
        trees["gbtree_model_param"]["num_trees"] = "0"
        with self.assertRaises(RewardValidationError):
            model_metadata(json.dumps(model).encode())

    def test_missing_v7_update_still_requires_three(self):
        helper = self.fixture()
        (helper.output / "rounds/round_000002/updates/0_calyx.json").unlink()
        self.assert_evaluation_rejected(helper)

    def test_wrong_v7_run_reference(self):
        helper = self.fixture()
        request = self.request(helper)
        changed = replace(
            request,
            run_reference=ArtifactReference(request.run_reference.path, "f" * 64),
        )
        result = probe_adapter_evaluation(
            helper.adapter,
            changed,
            EvaluationSpec("macro_f1", (0, 1, 2)),
            ExactLimits(),
        )
        self.assertEqual(result.outcome, "blocked_by_validation")

    def test_modified_validation_labels(self):
        helper = self.fixture()
        path = helper.bundle / "shared_human_validation.csv"
        text = path.read_text(encoding="utf-8")
        # Change an actual label while retaining a parseable CSV.
        import pandas as pd

        frame = pd.read_csv(path)
        label = "y_encoded"
        frame.loc[0, label] = (int(frame.loc[0, label]) + 1) % 3
        frame.to_csv(path, index=False)
        self.assertNotEqual(path.read_text(encoding="utf-8"), text)
        self.assert_evaluation_rejected(helper)

    def test_modified_validation_features(self):
        helper = self.fixture()
        path = helper.bundle / "shared_human_validation.csv"
        import pandas as pd

        frame = pd.read_csv(path)
        frame.loc[0, "f0"] += 1
        frame.to_csv(path, index=False)
        self.assert_evaluation_rejected(helper)

    def test_modified_feature_schema(self):
        helper = self.fixture()
        (helper.bundle / "feature_schema.json").write_text("{}", encoding="utf-8")
        self.assert_evaluation_rejected(helper)

    def test_modified_preprocessor(self):
        helper = self.fixture()
        (helper.bundle / "preprocessor.joblib").write_bytes(
            b"synthetic altered reference"
        )
        self.assert_evaluation_rejected(helper)

    def test_missing_validation(self):
        helper = self.fixture()
        (helper.bundle / "shared_human_validation.csv").unlink()
        self.assert_evaluation_rejected(helper)

    def test_modified_model_rejected_and_review_stale(self):
        helper = self.fixture()
        draft = prepare(helper).draft
        with ReviewStore(helper.root / "reviews.sqlite3") as reviews:
            before = submit(reviews, helper, draft)
            self.assertTrue(before.accepted_for_offline_research)
            model = helper.output / "rounds/round_000002/aggregated_model.json"
            model.write_bytes(b"changed synthetic model")
            result = inspect_review(
                reviews,
                "review-001",
                helper.ledger,
                helper.identity,
                helper.adapter,
                terminal_reference=helper.pin,
            )
            self.assertFalse(result.accepted_for_offline_research)
            self.assertEqual(reviews.get("review-001"), before.record)
            self.assertIsNone(prepare(helper).draft)

    def test_early_selected_model_does_not_drop_rounds(self):
        helper = self.fixture("early")
        draft = prepare(helper).draft
        self.assertIsNotNone(draft)
        self.assertEqual(draft.executed_round_ids, (1, 2))
        self.assertEqual(
            draft.total_allocated_units + draft.total_retained_units, 20000
        )

    def test_missing_v7_reward(self):
        helper = self.fixture(omit=(2,))
        self.assertIsNone(prepare(helper).draft)

    def test_stale_terminal(self):
        helper = self.fixture()
        (helper.output / "terminal.json").write_bytes(b"{}")
        self.assertIsNone(prepare(helper).draft)

    def test_read_only_no_training_network_chain_or_private_data(self):
        helper = self.fixture("early")
        ledger_before = tuple(helper.ledger._connection.iterdump())
        files = {p: p.read_bytes() for p in helper.output.rglob("*") if p.is_file()}
        original_open = Path.open

        def guarded_open(path, *args, **kwargs):
            name = str(path).lower().replace("\\", "/")
            if "final_test" in name or "final-test" in name or "/clients/" in name:
                raise AssertionError("forbidden private/test data access")
            return original_open(path, *args, **kwargs)

        targets = (
            "xgboost.train",
            "src.client.FlowerClient.fit",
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
                stack.enter_context(patch(p, side_effect=AssertionError("forbidden")))
                for p in targets
            ]
            stack.enter_context(patch.object(Path, "open", guarded_open))
            result = probe_settlement(
                helper.ledger,
                helper.identity,
                helper.adapter,
                terminal_reference=helper.pin,
            )
            self.assertEqual(result.outcome, "not_observed")
            self.assertIsNotNone(
                compare_policies(
                    helper.ledger,
                    helper.identity,
                    helper.adapter,
                    terminal_reference=helper.pin,
                ).report
            )
            for mocked in mocks:
                mocked.assert_not_called()
        self.assertEqual(tuple(helper.ledger._connection.iterdump()), ledger_before)
        self.assertEqual(
            {p: p.read_bytes() for p in helper.output.rglob("*") if p.is_file()}, files
        )

    def test_failed_genuine_v7_keeps_rewards_but_no_draft(self):
        from src.rewards.adapters.v7 import V7Adapter
        from tests.test_reward_runner import synthetic_context

        helper = completion_fixtures.V7CompletionTests()
        helper.setUp()
        self.addCleanup(helper.doCleanups)
        failed = helper.failure_case(RuntimeError)
        _, registry = synthetic_context()
        output, bundle = helper.root / "failure_run", helper.root / "failure_inputs"
        pin = ArtifactReference(
            "terminal.json", digest((output / "terminal.json").read_bytes())
        )
        with RewardLedger(helper.root / "failure.sqlite3") as ledger:
            before = tuple(ledger.list_allocations(failed.identity))
            result = probe_settlement(
                ledger,
                failed.identity,
                V7Adapter(output, bundle, registry),
                terminal_reference=pin,
            )
            self.assertEqual(result.outcome, "blocked_by_completion_gate")
            self.assertEqual(tuple(ledger.list_allocations(failed.identity)), before)
            self.assertTrue(before)
