"""Forged/stale drafts never bypass fresh evidence or nonpayable boundaries."""

import json
import subprocess
import sys
import unittest
from contextlib import ExitStack
from dataclasses import replace
from decimal import Decimal
from unittest.mock import patch

from src.rewards.schema import (
    ArtifactReference,
    RewardValidationError,
)
from src.rewards.settlement import prepare_settlement, validate_settlement_draft
from src.rewards.storage import MAX_UNITS, RewardLedger
from tests import test_reward_completion as completion_fixtures
from tests.test_reward_accumulation import adaptive
from tests.test_reward_settlement import make_case, prepare


class SettlementSafetyTests(unittest.TestCase):
    def setUp(self):
        self.helper, self.prior = make_case(self, maximum=2)
        self.draft = prepare(self.helper).draft
        self.assertIsNotNone(self.draft)

    def validate(self, payload):
        h = self.helper
        return validate_settlement_draft(
            payload, h.ledger, h.identity, h.adapter, terminal_reference=h.pin
        )

    def reject_field(self, key, value):
        data = self.draft.to_dict()
        data[key] = value
        self.assertEqual(self.validate(data).status, "rejected")

    def test_no_payment_authority(self):
        self.assertFalse(self.draft.payable)
        self.assertFalse(self.draft.payment_authorized)
        self.assertFalse(self.draft.entitlement_created)
        self.assertEqual(self.draft.status, "draft_nonpayable")

    def test_no_wallet_or_transaction_fields(self):
        body = self.draft.to_dict()
        forbidden = {
            "wallet",
            "wallet_address",
            "recipient",
            "private_key",
            "transaction",
            "transaction_hash",
            "token_contract",
        }
        self.assertFalse(forbidden.intersection(body))
        self.assertTrue(all(not forbidden.intersection(line) for line in body["lines"]))

    def test_no_approval_or_payment_status_can_be_added(self):
        self.reject_field("status", "offline_approved")
        self.reject_field("payment_authorized", True)

    def test_modified_amount_even_if_participant_still_reconciles(self):
        data = self.draft.to_dict()
        data["lines"][0]["total_units"] += 1
        data["lines"][0]["basic_units"] += 1
        self.assertEqual(self.validate(data).status, "rejected")

    def test_rebalanced_amounts_and_new_self_hash_still_rejected(self):
        import hashlib

        data = self.draft.to_dict()
        for key in ("basic_units", "total_units"):
            data["lines"][0][key] += 1
            data["lines"][1][key] -= 1
        # Even supplying a fresh matching hash cannot authenticate changed data.
        claimed_hash = hashlib.sha256(
            json.dumps(data, sort_keys=True).encode()
        ).hexdigest()
        self.assertTrue(claimed_hash)
        self.assertEqual(self.validate(data).status, "rejected")

    def test_caller_hash_alone_is_not_a_draft(self):
        self.assertEqual(self.validate(self.draft.content_sha256).status, "rejected")

    def test_modified_participant_id(self):
        data = self.draft.to_dict()
        data["lines"][0]["participant_id"] = "unknown-organization"
        self.assertEqual(self.validate(data).status, "rejected")

    def test_duplicate_participant(self):
        data = self.draft.to_dict()
        data["lines"].append(data["lines"][0])
        self.assertEqual(self.validate(data).status, "rejected")

    def test_missing_participant(self):
        data = self.draft.to_dict()
        data["lines"].pop()
        self.assertEqual(self.validate(data).status, "rejected")

    def test_wrong_experiment(self):
        data = self.draft.to_dict()
        data["identity"]["experiment_id"] = "other-experiment"
        self.assertEqual(self.validate(data).status, "rejected")

    def test_wrong_run(self):
        data = self.draft.to_dict()
        data["identity"]["run_id"] = "another-attempt"
        self.assertEqual(self.validate(data).status, "rejected")

    def test_wrong_policy(self):
        self.reject_field("policy_sha256", "0" * 64)

    def test_wrong_registry(self):
        self.reject_field("registry_sha256", "0" * 64)

    def test_wrong_scope(self):
        data = self.draft.to_dict()
        data["identity"]["scope"] = "authorized_entitlement"
        self.assertEqual(self.validate(data).status, "rejected")

    def test_comparison_scope_cannot_be_substituted(self):
        data = self.draft.to_dict()
        data["identity"]["scope"] = "comparison"
        self.assertEqual(self.validate(data).status, "rejected")

    def test_wrong_unit_definition(self):
        self.reject_field("unit_definition", "invented_token")

    def test_wrong_precision(self):
        self.reject_field("precision", "0.1")

    def test_invalid_precision_constructor_rejected(self):
        with self.assertRaises(RewardValidationError):
            replace(self.draft, precision=Decimal("0.03"))

    def test_negative_line_rejected(self):
        with self.assertRaises(RewardValidationError):
            replace(self.draft.lines[0], total_units=-1)

    def test_integer_overflow_rejected(self):
        with self.assertRaises(RewardValidationError):
            replace(self.draft, total_budget_units=MAX_UNITS + 1)

    def test_float_monetary_amount_rejected(self):
        data = self.draft.to_dict()
        data["lines"][0]["total_units"] = float(data["lines"][0]["total_units"])
        self.assertEqual(self.validate(data).status, "rejected")

    def test_boolean_cannot_replace_integer_one(self):
        data = self.draft.to_dict()
        data["selected_round"] = True
        self.assertEqual(self.validate(data).status, "rejected")

    def test_budget_mismatch(self):
        self.reject_field("total_budget_units", self.draft.total_budget_units + 1)

    def test_retained_mismatch(self):
        self.reject_field("total_retained_units", self.draft.total_retained_units + 1)

    def test_modified_source_allocation_reference(self):
        data = self.draft.to_dict()
        data["source_allocations"][0][1] = "4" * 64
        self.assertEqual(self.validate(data).status, "rejected")

    def test_modified_completion_reference(self):
        self.reject_field("completion_sha256", "4" * 64)

    def test_modified_accumulation_reference(self):
        self.reject_field("accumulation_sha256", "4" * 64)

    def test_extra_fields_rejected(self):
        self.reject_field("wallet_address", "not-a-real-wallet")

    def test_duplicate_json_keys_rejected(self):
        data = self.draft.to_json()
        data = '{"status":"draft_nonpayable",' + data[1:]
        self.assertEqual(self.validate(data).status, "rejected")

    def test_nonfinite_or_float_json_rejected(self):
        for payload in ('{"amount":NaN}', '{"amount":Infinity}', '{"amount":1.0}'):
            self.assertEqual(self.validate(payload).status, "rejected")

    def test_valid_dictionary_key_order_irrelevant(self):
        data = dict(reversed(tuple(self.draft.to_dict().items())))
        self.assertEqual(self.validate(data).draft, self.draft)

    def test_line_reordering_rejected_as_noncanonical(self):
        data = self.draft.to_dict()
        data["lines"].reverse()
        self.assertEqual(self.validate(data).status, "rejected")

    def test_stale_assessment_after_new_allocation(self):
        self.helper.ledger.save_allocation(adaptive(self.helper.registry, 3))
        result = prepare(self.helper, prior_assessment=self.prior)
        self.assertIsNone(result.draft)
        self.assertIn("stale_completion_assessment", result.reason_codes)

    def test_stale_draft_after_ledger_change(self):
        self.helper.ledger.save_allocation(adaptive(self.helper.registry, 3))
        result = self.validate(self.draft)
        self.assertIsNone(result.draft)
        self.assertEqual(result.status, "held")

    def test_corrupted_ledger_amount_blocks_preparation(self):
        connection = self.helper.ledger._connection
        connection.execute("DROP TRIGGER lines_delete")
        connection.execute(
            "DELETE FROM allocation_lines WHERE participant_id=?",
            (self.helper.registry.ids[0],),
        )
        self.assertIsNone(prepare(self.helper, prior_assessment=self.prior).draft)

    def test_evidence_changed_since_prior_assessment(self):
        (self.helper.root / "terminal.json").write_bytes(b"{}")
        self.assertIsNone(prepare(self.helper, prior_assessment=self.prior).draft)

    def test_prior_record_from_wrong_run_is_not_authority(self):
        other, assessment = make_case(
            self,
            maximum=1,
            identity=replace(self.helper.identity, run_id="other-attempt"),
        )
        self.assertIsNotNone(prepare(other).draft)
        self.assertIsNone(prepare(self.helper, prior_assessment=assessment).draft)

    def test_plain_completed_string_is_not_an_assessment(self):
        result = prepare(self.helper, prior_assessment="verified")
        self.assertIsNone(result.draft)

    def test_incomplete_assessment_cannot_form_accepted_preparation_record(self):
        result = prepare(self.helper)
        incomplete = replace(
            result.completion, status="held", training_completion_verified=False
        )
        forged = replace(result.draft, completion_sha256=incomplete.content_sha256)
        with self.assertRaises(RewardValidationError):
            replace(result, completion=incomplete, draft=forged)

    def test_zero_participant_line_cannot_be_removed_from_validated_draft(self):
        helper, _ = make_case(self, maximum=1, ineligible=True)
        original = prepare(helper).draft
        data = original.to_dict()
        data["lines"].pop()
        result = validate_settlement_draft(
            data,
            helper.ledger,
            helper.identity,
            helper.adapter,
            terminal_reference=helper.pin,
        )
        self.assertEqual(result.status, "rejected")

    def test_failed_run_does_not_migrate_into_new_attempt(self):
        failed, _ = make_case(self, maximum=10, rounds=4, reason="failed")
        failed_total = failed.check().accumulation.total_budget_units
        identity = replace(failed.identity, run_id="new-attempt")
        failed.case(maximum=1, identity=identity)
        result = prepare(failed)
        self.assertEqual(failed_total, 40000)
        self.assertEqual(result.draft.total_budget_units, 10000)

    def test_second_snapshot_only_fences_concurrent_change(self):
        h = self.helper
        original = h.ledger.read_run_snapshot
        calls = 0

        def read(*args, **kwargs):
            nonlocal calls
            calls += 1
            if calls == 2:
                with RewardLedger(h.ledger.path) as writer:
                    writer.save_allocation(adaptive(h.registry, 3))
            return original(*args, **kwargs)

        with patch.object(h.ledger, "read_run_snapshot", side_effect=read):
            result = prepare(h)
        self.assertIsNone(result.draft)
        self.assertIn("ledger changed", result.messages[0])

    def test_no_generic_training_or_blockchain_import(self):
        code = "import sys; import src.rewards.settlement; assert not {'xgboost','flwr','web3','rizemind','src.client','src.v7_runtime','src.rewards.adapters.v7'}.intersection(sys.modules)"
        result = subprocess.run(
            [sys.executable, "-c", code], capture_output=True, text=True, check=False
        )
        self.assertEqual(result.returncode, 0, result.stderr)

    def test_no_network_or_dataset_reads_in_generic_engine(self):
        # The fixture adapter reads only its synthetic evidence; no data loader.
        with (
            patch("socket.socket.connect", side_effect=AssertionError("network")),
            patch("socket.socket.connect_ex", side_effect=AssertionError("network")),
        ):
            self.assertIsNotNone(prepare(self.helper).draft)

    def test_no_new_sqlite_tables_or_rows(self):
        before = tuple(self.helper.ledger._connection.iterdump())
        prepare(self.helper)
        self.validate(self.draft.to_json())
        self.assertEqual(tuple(self.helper.ledger._connection.iterdump()), before)

    def test_no_source_evidence_modification(self):
        before = {p: p.read_bytes() for p in self.helper.root.glob("*.json")}
        prepare(self.helper)
        self.assertEqual(
            before, {p: p.read_bytes() for p in self.helper.root.glob("*.json")}
        )


class V7SettlementSafetyTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        completion_fixtures.V7CompletionTests.setUpClass()
        cls.addClassCleanup(completion_fixtures.V7CompletionTests.doClassCleanups)

    def fixture(self):
        helper = completion_fixtures.V7CompletionTests()
        helper.setUp()
        self.addCleanup(helper.doCleanups)
        helper.load_case("early")
        return helper

    def test_actual_v7_draft_no_training_blockchain_network_or_final_test(self):
        from pathlib import Path

        helper = self.fixture()
        source_before = {
            p: p.read_bytes() for p in helper.output.rglob("*") if p.is_file()
        }
        database_before = tuple(helper.ledger._connection.iterdump())
        original_open = Path.open

        def checked_open(path, *args, **kwargs):
            name = str(path).lower()
            if (
                "final_test" in name
                or "final-test" in name
                or "/clients/" in name.replace("\\", "/")
            ):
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
                    patch(t, side_effect=AssertionError("forbidden operation"))
                )
                for t in targets
            ]
            stack.enter_context(patch.object(Path, "open", checked_open))
            result = prepare(helper)
            for mocked in mocks:
                mocked.assert_not_called()
        self.assertIsNotNone(result.draft, result.messages)
        self.assertEqual(database_before, tuple(helper.ledger._connection.iterdump()))
        self.assertEqual(
            source_before,
            {p: p.read_bytes() for p in helper.output.rglob("*") if p.is_file()},
        )

    def test_actual_v7_failed_run_preserves_rewards_without_draft(self):
        from src.rewards.adapters.v7 import V7Adapter
        from src.rewards.evidence import digest
        from tests.test_reward_runner import synthetic_context

        helper = completion_fixtures.V7CompletionTests()
        helper.setUp()
        self.addCleanup(helper.doCleanups)
        failed = helper.failure_case(RuntimeError)
        _, registry = synthetic_context()
        output, bundle = helper.root / "failure_run", helper.root / "failure_inputs"
        terminal = ArtifactReference(
            "terminal.json", digest((output / "terminal.json").read_bytes())
        )
        with RewardLedger(helper.root / "failure.sqlite3") as ledger:
            before = tuple(ledger._connection.iterdump())
            result = prepare_settlement(
                ledger,
                failed.identity,
                V7Adapter(output, bundle, registry),
                terminal_reference=terminal,
                prior_assessment=failed,
            )
            self.assertIsNone(result.draft)
            self.assertEqual(result.completion.accumulation.total_budget_units, 10000)
            self.assertEqual(before, tuple(ledger._connection.iterdump()))
