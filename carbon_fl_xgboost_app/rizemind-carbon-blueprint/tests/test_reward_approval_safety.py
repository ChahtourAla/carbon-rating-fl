"""Source freshness, explicit action and nonpayable review trust boundaries."""

import json
import subprocess
import sys
import unittest
from contextlib import ExitStack
from dataclasses import replace
from pathlib import Path
from unittest.mock import patch

from src.rewards.approval import (
    ReviewPolicy,
    ReviewStore,
    inspect_review,
    submit_review,
)
from src.rewards.review_storage import ReviewStoreError
from src.rewards.schema import (
    ArtifactReference,
    CalculationScope,
    RewardValidationError,
)
from src.rewards.storage import RewardLedger
from tests import test_reward_completion as completion_fixtures
from tests.test_reward_accumulation import adaptive
from tests.test_reward_approval import action_for, policy, submit
from tests.test_reward_settlement import make_case, prepare
from tests.test_reward_shapley import corrupt


class ApprovalSafetyTests(unittest.TestCase):
    def setUp(self):
        self.helper, _ = make_case(self, maximum=2)
        self.draft = prepare(self.helper).draft
        self.store = ReviewStore(self.helper.root / "review.sqlite3")
        self.addCleanup(self.store.close)

    def inspect(self):
        h = self.helper
        return inspect_review(
            self.store,
            "review-001",
            h.ledger,
            h.identity,
            h.adapter,
            terminal_reference=h.pin,
        )

    def assert_not_recorded(self, outcome):
        self.assertFalse(outcome.accepted_for_offline_research)
        self.assertEqual(
            self.store._connection.execute("SELECT count(*) FROM decisions").fetchone()[
                0
            ],
            0,
        )

    def test_unknown_reviewer_blocked(self):
        self.assert_not_recorded(
            submit(
                self.store,
                self.helper,
                self.draft,
                action_for(self.draft, reviewer="unknown"),
            )
        )

    def test_acceptance_requires_accept_role(self):
        self.assert_not_recorded(
            submit(
                self.store,
                self.helper,
                self.draft,
                action_for(self.draft, reviewer="reject-only"),
            )
        )

    def test_rejection_can_use_reject_only_role(self):
        result = submit(
            self.store,
            self.helper,
            self.draft,
            action_for(
                self.draft, decision="rejected_nonpayable", reviewer="reject-only"
            ),
        )
        self.assertEqual(result.verification_status, "verified_current")
        self.assertFalse(result.accepted_for_offline_research)

    def test_empty_allowlist_never_accepts(self):
        self.assert_not_recorded(
            submit(
                self.store,
                self.helper,
                self.draft,
                review_policy=ReviewPolicy("empty-policy", ()),
            )
        )

    def test_no_action_does_not_accept(self):
        result = submit_review(
            self.store,
            self.helper.ledger,
            self.helper.adapter,
            action=None,
            policy=policy(),
            candidate=self.draft,
            terminal_reference=self.helper.pin,
        )
        self.assert_not_recorded(result)

    def test_missing_policy_does_not_accept(self):
        result = submit_review(
            self.store,
            self.helper.ledger,
            self.helper.adapter,
            action=action_for(self.draft),
            policy=None,
            candidate=self.draft,
            terminal_reference=self.helper.pin,
        )
        self.assert_not_recorded(result)

    def test_full_hash_cannot_be_replaced_with_prefix(self):
        with self.assertRaises(RewardValidationError):
            replace(
                action_for(self.draft),
                confirmed_draft_sha256=self.draft.content_sha256[:8],
            )

    def test_wrong_intent_for_decision_rejected(self):
        with self.assertRaises(RewardValidationError):
            replace(action_for(self.draft), intent="reject_exact_nonpayable_draft")

    def test_boolean_total_rejected(self):
        with self.assertRaises(RewardValidationError):
            replace(action_for(self.draft), confirmed_total_units=True)

    def test_float_total_rejected(self):
        with self.assertRaises(RewardValidationError):
            replace(action_for(self.draft), confirmed_total_units=20000.0)

    def test_negative_total_rejected(self):
        with self.assertRaises(RewardValidationError):
            replace(action_for(self.draft), confirmed_total_units=-1)

    def test_empty_reason_rejected(self):
        with self.assertRaises(RewardValidationError):
            replace(action_for(self.draft), note="")

    def test_altered_confirmed_hash_blocked(self):
        action = replace(action_for(self.draft), confirmed_draft_sha256="0" * 64)
        self.assert_not_recorded(submit(self.store, self.helper, self.draft, action))

    def forged(self, change):
        from src.rewards.settlement import _digest

        data = self.draft.to_dict()
        change(data)
        action = replace(action_for(self.draft), confirmed_draft_sha256=_digest(data))
        result = submit_review(
            self.store,
            self.helper.ledger,
            self.helper.adapter,
            action=action,
            policy=policy(),
            candidate=data,
            terminal_reference=self.helper.pin,
        )
        self.assert_not_recorded(result)

    def test_modified_participant_amount_and_attacker_rehash(self):
        def change(data):
            for key in ("total_units", "basic_units"):
                data["lines"][0][key] += 1
                data["lines"][1][key] -= 1

        self.forged(change)

    def test_modified_participant_identity_and_attacker_rehash(self):
        self.forged(
            lambda d: d["lines"][0].update(participant_id="unknown-participant")
        )

    def test_wrong_registry_reference(self):
        self.forged(lambda d: d.update(registry_sha256="0" * 64))

    def test_wrong_policy_reference(self):
        self.forged(lambda d: d.update(policy_sha256="0" * 64))

    def test_wrong_source_allocation(self):
        self.forged(lambda d: d["source_allocations"][0].__setitem__(1, "0" * 64))

    def test_stale_after_additional_ledger_round(self):
        self.helper.ledger.save_allocation(adaptive(self.helper.registry, 3))
        self.assert_not_recorded(submit(self.store, self.helper, self.draft))

    def test_changed_terminal_evidence_blocks_acceptance(self):
        (self.helper.root / "terminal.json").write_bytes(b"{}")
        self.assert_not_recorded(submit(self.store, self.helper, self.draft))

    def test_missing_terminal_reference_blocks_acceptance(self):
        h = self.helper
        outcome = submit_review(
            self.store,
            h.ledger,
            h.adapter,
            action=action_for(self.draft),
            policy=policy(),
            candidate=self.draft,
            terminal_reference=None,
        )
        self.assert_not_recorded(outcome)

    def test_changed_model_evidence_blocks_acceptance(self):
        (self.helper.root / "model_2.json").write_bytes(b"{}")
        self.assert_not_recorded(submit(self.store, self.helper, self.draft))

    def test_failed_training_cannot_accept_old_draft(self):
        self.helper.edit(reason="failed")
        self.assert_not_recorded(submit(self.store, self.helper, self.draft))

    def test_interrupted_training_cannot_accept_old_draft(self):
        self.helper.edit(reason="interrupted")
        self.assert_not_recorded(submit(self.store, self.helper, self.draft))

    def test_unknown_training_cannot_accept_old_draft(self):
        self.helper.edit(reason="unknown")
        self.assert_not_recorded(submit(self.store, self.helper, self.draft))

    def test_missing_finalized_allocation_blocks_acceptance(self):
        h, _ = make_case(self, maximum=2, omit=(2,))
        # Same identity/amount claim cannot bypass the other ledger's gap.
        result = submit_review(
            self.store,
            h.ledger,
            h.adapter,
            action=action_for(self.draft),
            policy=policy(),
            candidate=self.draft,
            terminal_reference=h.pin,
        )
        self.assert_not_recorded(result)

    def test_unknown_adapter_blocks_acceptance(self):
        self.helper.adapter.adapter_id = "unsupported"
        self.assert_not_recorded(submit(self.store, self.helper, self.draft))

    def test_historical_acceptance_preserved_but_not_current_after_change(self):
        first = submit(self.store, self.helper, self.draft)
        self.helper.ledger.save_allocation(adaptive(self.helper.registry, 3))
        later = self.inspect()
        self.assertEqual(later.record, first.record)
        self.assertEqual(later.verification_status, "historical_not_current")
        self.assertFalse(later.accepted_for_offline_research)
        self.assertEqual(self.store.get("review-001"), first.record)

    def test_stale_identical_retry_returns_history_without_new_acceptance(self):
        first = submit(self.store, self.helper, self.draft)
        self.helper.ledger.save_allocation(adaptive(self.helper.registry, 3))
        later = submit(self.store, self.helper, self.draft)
        self.assertEqual(later.record, first.record)
        self.assertFalse(later.accepted_for_offline_research)
        self.assertEqual(len(self.store.audit_events()), 1)

    def test_missing_evidence_makes_historical_acceptance_not_current(self):
        first = submit(self.store, self.helper, self.draft)
        (self.helper.root / "terminal.json").unlink()
        later = self.inspect()
        self.assertEqual(later.record, first.record)
        self.assertEqual(later.source_freshness, "not_current")

    def test_post_commit_source_change_detected_without_rewriting_event(self):
        original = self.store._insert_audit

        def change(record):
            original(record)
            with RewardLedger(self.helper.ledger.path) as writer:
                writer.save_allocation(adaptive(self.helper.registry, 3))

        with patch.object(self.store, "_insert_audit", side_effect=change):
            result = submit(self.store, self.helper, self.draft)
        self.assertIsNotNone(result.record)
        self.assertEqual(result.record.action.decision, "accepted_nonpayable")
        self.assertFalse(result.accepted_for_offline_research)
        self.assertEqual(result.source_freshness, "not_current")
        self.assertEqual(self.store.get("review-001"), result.record)

    def test_rejected_review_stays_rejected_when_sources_change(self):
        result = submit(
            self.store,
            self.helper,
            self.draft,
            action_for(self.draft, decision="rejected_nonpayable"),
        )
        self.helper.ledger.save_allocation(adaptive(self.helper.registry, 3))
        later = self.inspect()
        self.assertEqual(later.record.action.decision, "rejected_nonpayable")
        self.assertEqual(later.record, result.record)

    def test_inspection_wrong_run_does_not_reuse_review(self):
        submit(self.store, self.helper, self.draft)
        h = self.helper
        result = inspect_review(
            self.store,
            "review-001",
            h.ledger,
            replace(h.identity, run_id="other"),
            h.adapter,
            terminal_reference=h.pin,
        )
        self.assertIsNone(result.record)

    def test_changed_action_policy_identity_rejected(self):
        action = replace(
            action_for(self.draft),
            identity=replace(self.draft.identity, policy_version="other-policy"),
        )
        self.assert_not_recorded(submit(self.store, self.helper, self.draft, action))

    def test_comparison_scope_never_accepted(self):
        with self.assertRaises(RewardValidationError):
            replace(
                action_for(self.draft),
                identity=replace(
                    self.draft.identity, scope=CalculationScope.COMPARISON
                ),
            )

    def test_entitlement_scope_cannot_be_enabled(self):
        forged_identity = corrupt(
            self.draft.identity, scope=CalculationScope.AUTHORIZED_ENTITLEMENT
        )
        action = corrupt(action_for(self.draft), identity=forged_identity)
        self.assert_not_recorded(submit(self.store, self.helper, self.draft, action))

    def test_run_attempts_isolated_in_one_review_database(self):
        first = submit(self.store, self.helper, self.draft)
        h, _ = make_case(
            self,
            maximum=1,
            identity=replace(self.helper.identity, run_id="attempt-two"),
        )
        second = submit(
            self.store,
            h,
            prepare(h).draft,
            action_for(prepare(h).draft, request_id="other-request"),
        )
        self.assertTrue(second.accepted_for_offline_research)
        self.assertNotEqual(first.record.record_id, second.record.record_id)
        self.assertEqual(len(self.store.list_reviews(h.identity)), 1)

    def test_different_experiments_isolated(self):
        submit(self.store, self.helper, self.draft)
        h, _ = make_case(
            self,
            maximum=1,
            identity=replace(self.helper.identity, experiment_id="another-experiment"),
        )
        draft = prepare(h).draft
        result = submit(
            self.store, h, draft, action_for(draft, request_id="experiment-review")
        )
        self.assertTrue(result.accepted_for_offline_research)

    def test_claimed_reviewer_is_not_authenticated(self):
        result = submit(self.store, self.helper, self.draft)
        self.assertFalse(result.record.reviewer_authenticated)
        self.assertIn("not cryptographically authenticated", result.identity_limitation)

    def test_no_entitlement_or_payment_authority(self):
        result = submit(self.store, self.helper, self.draft)
        self.assertTrue(result.nonpayable)
        self.assertFalse(result.payment_authorized)
        self.assertFalse(result.record.payment_authorized)
        self.assertFalse(result.record.draft.entitlement_created)

    def test_no_wallet_keys_or_transaction_fields(self):
        result = submit(self.store, self.helper, self.draft)
        forbidden = {
            "wallet",
            "wallet_address",
            "private_key",
            "transaction",
            "recipient",
            "tokens_paid",
        }
        self.assertFalse(forbidden.intersection(result.record.to_dict()))
        self.assertFalse(forbidden.intersection(result.record.draft.to_dict()))

    def test_generic_import_without_training_or_blockchain(self):
        code = "import sys; import src.rewards.approval; assert not {'xgboost','flwr','web3','rizemind','src.client','src.v7_runtime','src.rewards.adapters.v7'}.intersection(sys.modules)"
        result = subprocess.run(
            [sys.executable, "-c", code], capture_output=True, text=True, check=False
        )
        self.assertEqual(result.returncode, 0, result.stderr)

    def test_network_calls_not_used(self):
        with patch("socket.socket.connect", side_effect=AssertionError("network")):
            self.assertTrue(
                submit(
                    self.store, self.helper, self.draft
                ).accepted_for_offline_research
            )

    def test_reward_ledger_unchanged_after_acceptance_rejection_and_inspection(self):
        before = tuple(self.helper.ledger._connection.iterdump())
        submit(self.store, self.helper, self.draft)
        submit(
            self.store,
            self.helper,
            self.draft,
            action_for(self.draft, decision="rejected_nonpayable"),
        )
        self.inspect()
        self.assertEqual(before, tuple(self.helper.ledger._connection.iterdump()))

    def test_review_database_cannot_open_reward_database(self):
        before = tuple(self.helper.ledger._connection.iterdump())
        with self.assertRaises(ReviewStoreError):
            ReviewStore(self.helper.ledger.path)
        self.assertEqual(before, tuple(self.helper.ledger._connection.iterdump()))

    def test_source_evidence_files_unchanged(self):
        before = {p: p.read_bytes() for p in self.helper.root.glob("*.json")}
        submit(self.store, self.helper, self.draft)
        self.inspect()
        self.assertEqual(
            before, {p: p.read_bytes() for p in self.helper.root.glob("*.json")}
        )

    def test_duplicate_json_keys_never_accepted(self):
        text = '{"status":"draft_nonpayable",' + self.draft.to_json()[1:]
        result = submit_review(
            self.store,
            self.helper.ledger,
            self.helper.adapter,
            action=action_for(self.draft),
            policy=policy(),
            candidate=text,
            terminal_reference=self.helper.pin,
        )
        self.assert_not_recorded(result)

    def test_float_serialized_values_never_accepted(self):
        data = self.draft.to_dict()
        data["total_allocated_units"] = float(data["total_allocated_units"])
        result = submit_review(
            self.store,
            self.helper.ledger,
            self.helper.adapter,
            action=action_for(self.draft),
            policy=policy(),
            candidate=json.dumps(data),
            terminal_reference=self.helper.pin,
        )
        self.assert_not_recorded(result)

    def test_request_identifier_sql_injection_has_no_effect(self):
        action = action_for(self.draft, request_id="review'); DROP TABLE decisions; --")
        result = submit(self.store, self.helper, self.draft, action)
        self.assertTrue(result.accepted_for_offline_research)
        self.assertEqual(self.store.get(action.request_id), result.record)


class V7ApprovalIntegrationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        completion_fixtures.V7CompletionTests.setUpClass()
        cls.addClassCleanup(completion_fixtures.V7CompletionTests.doClassCleanups)

    def fixture(self, name="normal"):
        helper = completion_fixtures.V7CompletionTests()
        helper.setUp()
        self.addCleanup(helper.doCleanups)
        helper.load_case(name)
        draft = prepare(helper).draft
        store = ReviewStore(helper.root / "review.sqlite3")
        self.addCleanup(store.close)
        return helper, draft, store

    def test_full_v7_pipeline_explicit_durable_review(self):
        helper, draft, store = self.fixture()
        self.assertEqual(draft.executed_round_ids, (1, 2, 3))
        result = submit(store, helper, draft)
        self.assertTrue(result.accepted_for_offline_research, result.messages)
        self.assertEqual(result.record.draft.total_budget_units, 30000)
        with ReviewStore(store.path) as reopened:
            self.assertEqual(reopened.get("review-001"), result.record)

    def test_v7_valid_early_stop_with_earlier_checkpoint(self):
        helper, draft, store = self.fixture("early")
        result = submit(store, helper, draft)
        self.assertTrue(result.accepted_for_offline_research, result.messages)
        self.assertEqual(result.record.draft.executed_round_ids, (1, 2))
        self.assertEqual(result.record.draft.selected_round, 1)
        self.assertEqual(result.record.draft.total_budget_units, 20000)

    def test_v7_review_no_training_blockchain_network_or_locked_test(self):
        helper, draft, store = self.fixture("early")
        evidence = {p: p.read_bytes() for p in helper.output.rglob("*") if p.is_file()}
        ledger_before = tuple(helper.ledger._connection.iterdump())
        original_open = Path.open

        def safe_open(path, *args, **kwargs):
            name = str(path).lower().replace("\\", "/")
            if "final_test" in name or "final-test" in name or "/clients/" in name:
                raise AssertionError("forbidden dataset")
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
                stack.enter_context(
                    patch(name, side_effect=AssertionError("forbidden operation"))
                )
                for name in targets
            ]
            stack.enter_context(patch.object(Path, "open", safe_open))
            result = submit(store, helper, draft)
            for mocked in mocks:
                mocked.assert_not_called()
        self.assertTrue(result.accepted_for_offline_research, result.messages)
        self.assertEqual(ledger_before, tuple(helper.ledger._connection.iterdump()))
        self.assertEqual(
            evidence,
            {p: p.read_bytes() for p in helper.output.rglob("*") if p.is_file()},
        )

    def test_actual_v7_failed_run_cannot_accept_and_retains_accrued_records(self):
        from src.rewards.adapters.v7 import V7Adapter
        from src.rewards.evidence import digest
        from tests.test_reward_runner import synthetic_context

        _, prior_draft, store = self.fixture()
        failed_helper = completion_fixtures.V7CompletionTests()
        failed_helper.setUp()
        self.addCleanup(failed_helper.doCleanups)
        failed = failed_helper.failure_case(RuntimeError)
        _, registry = synthetic_context()
        output, bundle = (
            failed_helper.root / "failure_run",
            failed_helper.root / "failure_inputs",
        )
        terminal = ArtifactReference(
            "terminal.json", digest((output / "terminal.json").read_bytes())
        )
        with RewardLedger(failed_helper.root / "failure.sqlite3") as ledger:
            before = tuple(ledger._connection.iterdump())
            result = submit_review(
                store,
                ledger,
                V7Adapter(output, bundle, registry),
                action=action_for(prior_draft),
                policy=policy(),
                candidate=prior_draft,
                terminal_reference=terminal,
            )
            self.assertFalse(result.accepted_for_offline_research)
            self.assertIsNone(store.get("review-001"))
            self.assertEqual(before, tuple(ledger._connection.iterdump()))
            self.assertEqual(failed.accumulation.total_budget_units, 10000)
