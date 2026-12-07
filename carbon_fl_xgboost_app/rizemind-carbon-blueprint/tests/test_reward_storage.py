import json
import os
import sqlite3
import subprocess
import sys
import tempfile
import unittest
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from decimal import Decimal
from fractions import Fraction
from pathlib import Path
from threading import Barrier
from unittest.mock import patch

from src.rewards.allocation import allocate_round1
from src.rewards.framework import FrameworkPolicy, RoundRequest, allocate_initial_round
from src.rewards.schema import CalculationScope, RewardValidationError
from src.rewards.storage import (
    MAX_UNITS,
    LedgerConflict,
    LedgerError,
    LedgerIntegrityError,
    RewardLedger,
    canonical_record,
    decode_record,
)
from tests import test_reward_framework as framework_fixtures
from tests.test_reward_adaptive import allocate, attribution_for
from tests.test_reward_framework import observations, registry_for
from tests.test_reward_shapley import corrupt


class RewardStorageTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.base = Path(self.temp.name)
        self.path = self.base / "rewards.sqlite3"
        self.ledger = RewardLedger(self.path)
        self.addCleanup(self.ledger.close)
        self.source = attribution_for(
            (Fraction(8, 100), Fraction(1, 100), Fraction(1, 100))
        )
        self.record = allocate(self.source)

    def count(self, table):
        # Table names are test constants, never participant input.
        return self.ledger._connection.execute(
            f"SELECT count(*) FROM {table}"
        ).fetchone()[0]

    def equal(self, n=5, registry=None):
        helper = framework_fixtures.GenericFrameworkTests()
        helper.root = self.base
        adapter, request = helper.fixture(n=n, registry=registry)
        return allocate_initial_round(adapter, request, 10000)

    def test_new_database(self):
        self.assertEqual(
            self.ledger._connection.execute("PRAGMA user_version").fetchone()[0], 1
        )
        self.assertEqual(self.count("allocations"), 0)

    def test_zero_budget_roundtrips(self):
        record = allocate(self.source, 0)
        self.assertEqual(self.ledger.save_allocation(record).allocation, record)
        self.assertTrue(all(p.total_units == 0 for p in record.payments))

    def test_no_eligible_participants_retains_full_budget(self):
        registry = registry_for(3)
        decisions = tuple(
            replace(p, basic_eligible=False) for p in observations(registry, 2)
        )
        record = allocate(attribution_for((Fraction(1, 100),) * 3, registry, decisions))
        self.assertEqual(self.ledger.save_allocation(record).allocation, record)
        self.assertEqual(record.retained_units, 10000)
        self.assertIsNone(record.gini.normalized)

    def test_explicit_wrong_round_context_rejected(self):
        with self.assertRaises(LedgerError):
            self.ledger.save_allocation(
                self.record, request=replace(self.record.request, round_id=3)
            )
        self.assertEqual(self.count("allocations"), 0)

    def test_committed_incomplete_header_rejected_on_reopen(self):
        self.ledger.save_allocation(self.record)
        connection = self.ledger._connection
        trigger = connection.execute(
            "SELECT sql FROM sqlite_master WHERE name='allocation_immutable'"
        ).fetchone()[0]
        connection.execute("DROP TRIGGER allocation_immutable")
        connection.execute("UPDATE allocations SET state='writing'")
        connection.execute(trigger)
        with self.assertRaises(LedgerIntegrityError):
            RewardLedger(self.path)

    def test_tampered_evidence_reference_rejected_on_read(self):
        self.ledger.save_allocation(self.record)
        self.ledger._connection.execute("DROP TRIGGER round_evidence_update")
        self.ledger._connection.execute(
            "UPDATE round_evidence SET evidence_json=?", (canonical_record(None),)
        )
        with self.assertRaises(LedgerIntegrityError):
            self.ledger.get_allocation(self.record.request.identity, 2)

    def test_separate_process_reads_committed_record(self):
        saved = self.ledger.save_allocation(self.record)
        code = (
            "import sys; from pathlib import Path; "
            "from src.rewards.storage import RewardLedger,decode_record; "
            "ledger=RewardLedger(Path(sys.argv[1])); "
            "record=ledger.get_allocation(decode_record(sys.argv[2]),2); "
            "assert record.content_hash==sys.argv[3]; ledger.close()"
        )
        result = subprocess.run(
            [
                sys.executable,
                "-c",
                code,
                str(self.path),
                canonical_record(self.record.request.identity),
                saved.content_hash,
            ],
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(result.returncode, 0, result.stderr)

    def test_missing_inserted_line_cannot_finalize(self):
        insert = self.ledger._insert_line
        calls = 0

        def skip_last(*args):
            nonlocal calls
            calls += 1
            if calls != 3:
                insert(*args)

        with patch.object(self.ledger, "_insert_line", side_effect=skip_last):
            with self.assertRaises(LedgerError):
                self.ledger.save_allocation(self.record)
        self.assertEqual(self.count("allocations"), 0)
        self.assertEqual(self.count("allocation_lines"), 0)

    def test_interruption_rolls_back(self):
        with patch.object(self.ledger, "_insert_line", side_effect=KeyboardInterrupt):
            with self.assertRaises(KeyboardInterrupt):
                self.ledger.save_allocation(self.record)
        self.assertEqual(self.count("allocations"), 0)
        self.assertEqual(self.count("allocation_lines"), 0)

    def test_invalid_database_bytes_rejected(self):
        path = self.base / "invalid.sqlite3"
        path.write_bytes(b"not a sqlite database")
        with self.assertRaises(LedgerIntegrityError):
            RewardLedger(path)

    def test_round1_equal_saved_and_reloaded(self):
        record = self.equal()
        stored = self.ledger.save_allocation(record)
        self.assertEqual(stored.allocation, record)
        self.assertEqual(
            len(self.ledger.allocation_lines(record.request.identity, 1)), 5
        )
        self.assertTrue(
            all(
                line.signed_value is None
                for line in self.ledger.allocation_lines(record.request.identity, 1)
            )
        )

    def test_adaptive_exact_persistence(self):
        stored = self.ledger.save_allocation(self.record)
        self.assertEqual(
            self.ledger.get_allocation(self.record.request.identity, 2), stored
        )
        self.assertEqual(
            [
                line.total_units
                for line in self.ledger.allocation_lines(
                    self.record.request.identity, 2
                )
            ],
            [6414, 1793, 1793],
        )
        self.assertEqual(stored.allocation.gini.normalized, Fraction(7, 10))
        self.assertEqual(stored.allocation.basic_fraction, Fraction(17, 50))

    def test_fallback_unavailable_gini_and_retained(self):
        record = allocate(attribution_for((Fraction(-2, 100), Fraction(-1, 100), 0)))
        restored = self.ledger.save_allocation(record).allocation
        self.assertIsNone(restored.gini.normalized)
        self.assertEqual(restored.retained_units, 8000)
        self.assertEqual(restored.method, "no_positive_fallback")

    def test_negative_signed_and_rounding_preserved(self):
        record = allocate(
            attribution_for((Fraction(8, 100), Fraction(1, 100), Fraction(-2, 100)))
        )
        restored = self.ledger.save_allocation(record).allocation
        self.assertEqual(restored.payments[2].signed_value, Fraction(-2, 100))
        self.assertEqual(restored.tie_order, record.tie_order)
        self.assertEqual(restored.bonus_order, record.bonus_order)

    def test_reopen_and_duplicate_after_reopen(self):
        original = self.ledger.save_allocation(self.record)
        with RewardLedger(self.path) as other:
            self.assertEqual(other.save_allocation(self.record), original)
            self.assertEqual(
                other.get_allocation(self.record.request.identity, 2), original
            )
        self.assertEqual(self.count("allocations"), 1)
        self.assertEqual(self.count("allocation_lines"), 3)

    def test_identical_retry_is_idempotent(self):
        first = self.ledger.save_allocation(self.record)
        self.assertEqual(self.ledger.save_allocation(self.record), first)
        self.assertEqual(self.count("allocation_lines"), 3)
        self.assertIn(
            "identical_retry", [event[3] for event in self.ledger.audit_events()]
        )

    def test_conflicting_budget_rejected(self):
        first = self.ledger.save_allocation(self.record)
        with self.assertRaises(LedgerConflict):
            self.ledger.save_allocation(allocate(self.source, 9999))
        self.assertEqual(
            self.ledger.get_allocation(self.record.request.identity, 2), first
        )
        self.assertIn("conflict", [event[3] for event in self.ledger.audit_events()])

    def test_conflicting_evidence_rejected(self):
        self.ledger.save_allocation(self.record)
        wrong = replace(
            self.record.request,
            evidence_reference=replace(
                self.record.request.evidence_reference, sha256="4" * 64
            ),
        )
        with self.assertRaises(LedgerError):
            self.ledger.save_allocation(self.record, request=wrong)
        self.assertEqual(self.count("allocations"), 1)

    def test_run_policy_and_precision_frozen(self):
        self.ledger.register_run(self.record.request)
        for change in (
            {"policy": FrameworkPolicy(precision=Decimal("0.001"))},
            {
                "run_reference": replace(
                    self.record.request.run_reference, sha256="4" * 64
                )
            },
        ):
            with self.assertRaises(LedgerConflict):
                self.ledger.register_run(replace(self.record.request, **change))

    def test_new_policy_cannot_create_another_round(self):
        self.ledger.save_allocation(self.record)
        changed = corrupt(self.record.request.policy, policy_version="policy_v2")
        with self.assertRaises(LedgerError):
            self.ledger.save_allocation(
                corrupt(
                    self.record, request=corrupt(self.record.request, policy=changed)
                )
            )
        self.assertEqual(self.count("allocations"), 1)

    def test_registry_cannot_change_for_run(self):
        self.ledger.register_run(self.record.request)
        registry = replace(self.record.request.registry, registry_version="other")
        with self.assertRaises(LedgerConflict):
            self.ledger.register_run(replace(self.record.request, registry=registry))

    def test_attempts_remain_separate_same_seed(self):
        self.ledger.save_allocation(self.record)
        identity = replace(self.record.request.identity, run_id="attempt_2")
        record = allocate(
            attribution_for(
                (Fraction(8, 100), Fraction(1, 100), Fraction(1, 100)),
                registry=registry_for(3, identity),
            )
        )
        self.ledger.save_allocation(record)
        self.assertEqual(self.count("runs"), 2)
        self.assertEqual(len(self.ledger.list_allocations(identity)), 1)

    def test_dynamic_counts(self):
        for n in (1, 2, 3, 5, 10):
            identity = replace(self.record.request.identity, run_id=f"count-{n}")
            record = self.equal(n, registry_for(n, identity))
            self.assertEqual(self.ledger.save_allocation(record).allocation, record)
            self.assertEqual(len(self.ledger.allocation_lines(identity, 1)), n)

    def test_arbitrary_ids_non_numeric_clients_and_sql_parameters(self):
        registry = registry_for(2)
        participants = tuple(
            replace(p, participant_id=name, client_id=f"device/{i}")
            for i, (p, name) in enumerate(
                zip(
                    registry.participants,
                    ("org'; DROP TABLE runs;--", "lab/+ unicode é"),
                )
            )
        )
        record = self.equal(2, replace(registry, participants=participants))
        self.ledger.save_allocation(record)
        self.assertEqual(self.count("runs"), 1)
        self.assertEqual(
            {
                p.participant_id
                for p in self.ledger.allocation_lines(record.request.identity, 1)
            },
            set(record.request.registry.ids),
        )

    def test_comparison_scope_nonpayable_and_explicit_queries(self):
        self.ledger.save_allocation(self.record)
        identity = replace(
            self.record.request.identity, scope=CalculationScope.COMPARISON
        )
        record = allocate(
            attribution_for(
                (Fraction(8, 100), Fraction(1, 100), Fraction(1, 100)),
                registry=registry_for(3, identity),
            )
        )
        self.ledger.save_allocation(record)
        with self.assertRaises(RewardValidationError):
            self.ledger.list_allocations(identity)
        self.assertEqual(
            len(self.ledger.list_allocations(identity, include_comparison=True)), 1
        )
        self.assertEqual(
            len(self.ledger.list_allocations(self.record.request.identity)), 1
        )
        self.assertEqual(
            self.ledger._connection.execute(
                "SELECT sum(payable) FROM allocations"
            ).fetchone()[0],
            0,
        )

    def test_invalid_scope_cannot_bypass(self):
        identity = corrupt(self.record.request.identity, scope="authorized_entitlement")
        altered = corrupt(
            self.record, request=corrupt(self.record.request, identity=identity)
        )
        with self.assertRaises(LedgerError):
            self.ledger.save_allocation(altered)
        self.assertEqual(self.count("allocations"), 0)

    def test_failure_during_lines_rolls_back_all_rows(self):
        original = self.ledger._insert_line
        calls = 0

        def fail(*args):
            nonlocal calls
            calls += 1
            if calls == 2:
                raise RuntimeError("simulated write failure")
            original(*args)

        with (
            patch.object(self.ledger, "_insert_line", side_effect=fail),
            self.assertRaises(LedgerError),
        ):
            self.ledger.save_allocation(self.record)
        for table in (
            "allocations",
            "allocation_lines",
            "round_evidence",
            "runs",
            "participants",
            "policies",
        ):
            self.assertEqual(self.count(table), 0)
        self.assertIsNone(self.ledger.get_allocation(self.record.request.identity, 2))

    def test_failure_before_commit_rolls_back(self):
        with (
            patch.object(
                self.ledger,
                "_read",
                side_effect=RuntimeError("simulated readback failure"),
            ),
            self.assertRaises(LedgerError),
        ):
            self.ledger.save_allocation(self.record)
        self.assertEqual(self.count("allocations"), 0)
        self.assertEqual(self.count("allocation_lines"), 0)

    def concurrent(self, records):
        barrier = Barrier(2)

        def worker(record):
            with RewardLedger(self.path) as ledger:
                barrier.wait(timeout=10)
                try:
                    return ledger.save_allocation(record)
                except LedgerConflict:
                    return "conflict"

        with ThreadPoolExecutor(max_workers=2) as pool:
            return tuple(pool.map(worker, records))

    def test_concurrent_identical_writes(self):
        results = self.concurrent((self.record, self.record))
        self.assertEqual(results[0], results[1])
        self.assertEqual(self.count("allocations"), 1)
        self.assertEqual(self.count("allocation_lines"), 3)

    def test_concurrent_conflicts_one_winner(self):
        results = self.concurrent((self.record, allocate(self.source, 9999)))
        self.assertEqual(results.count("conflict"), 1)
        self.assertEqual(self.count("allocations"), 1)

    def test_foreign_keys_and_duplicate_lines_rejected(self):
        self.ledger.save_allocation(self.record)
        with self.assertRaises(sqlite3.IntegrityError):
            self.ledger._connection.execute(
                "INSERT INTO participants VALUES(?,?,?,?,?,?)",
                ("missing", "p", "P", None, None, None),
            )
        with self.assertRaises(sqlite3.IntegrityError):
            self.ledger._connection.execute(
                "INSERT INTO allocation_lines SELECT * FROM allocation_lines LIMIT 1"
            )

    def test_finalized_update_and_delete_rejected(self):
        self.ledger.save_allocation(self.record)
        for statement in (
            "UPDATE allocations SET budget_units=0",
            "DELETE FROM allocations",
            "DELETE FROM allocation_lines",
            "UPDATE runs SET adapter_id='bad'",
        ):
            with (
                self.subTest(statement=statement),
                self.assertRaises(sqlite3.IntegrityError),
            ):
                self.ledger._connection.execute(statement)

    def test_schema_version_and_modified_schema_rejected(self):
        self.ledger._connection.execute("PRAGMA user_version=99")
        with self.assertRaises(LedgerIntegrityError):
            RewardLedger(self.path)
        self.ledger._connection.execute("PRAGMA user_version=1")
        self.ledger._connection.execute("DROP TRIGGER policies_update")
        with self.assertRaises(LedgerIntegrityError):
            RewardLedger(self.path)

    def test_unknown_existing_database_not_reinterpreted(self):
        path = self.base / "other.sqlite3"
        with sqlite3.connect(path) as connection:
            connection.execute("CREATE TABLE existing (value TEXT)")
        connection.close()
        with self.assertRaises(LedgerIntegrityError):
            RewardLedger(path)

    def test_tampered_line_or_missing_line_is_not_returned(self):
        self.ledger.save_allocation(self.record)
        self.ledger._connection.execute("DROP TRIGGER lines_delete")
        self.ledger._connection.execute(
            "DELETE FROM allocation_lines WHERE participant_id=?",
            (self.record.request.registry.ids[0],),
        )
        with self.assertRaises(LedgerIntegrityError):
            self.ledger.get_allocation(self.record.request.identity, 2)

    def test_payload_tampering_detected(self):
        self.ledger.save_allocation(self.record)
        self.ledger._connection.execute("DROP TRIGGER allocation_immutable")
        self.ledger._connection.execute("UPDATE allocations SET payload='{}'")
        with self.assertRaises(LedgerIntegrityError):
            self.ledger.get_allocation(self.record.request.identity, 2)

    def test_trusted_content_hash_pin_checked(self):
        stored = self.ledger.save_allocation(self.record)
        self.assertEqual(
            self.ledger.get_allocation(
                self.record.request.identity,
                2,
                expected_content_hash=stored.content_hash,
            ),
            stored,
        )
        with self.assertRaises(LedgerIntegrityError):
            self.ledger.get_allocation(
                self.record.request.identity, 2, expected_content_hash="0" * 64
            )

    def test_negative_budget_and_payments_rejected(self):
        for record in (
            corrupt(self.record, budget_units=-1),
            corrupt(
                self.record,
                payments=(corrupt(self.record.payments[0], basic_units=-1),)
                + self.record.payments[1:],
            ),
        ):
            with self.assertRaises(LedgerError):
                self.ledger.save_allocation(record)
        self.assertEqual(self.count("allocations"), 0)

    def test_budget_mismatch_and_incorrect_total_rejected(self):
        with self.assertRaises(LedgerError):
            self.ledger.save_allocation(corrupt(self.record, retained_units=1))
        with self.assertRaises(LedgerError):
            self.ledger.save_allocation(
                corrupt(self.record, payments=self.record.payments[:-1])
            )

    def test_invalid_precision_and_identifiers_rejected(self):
        policy = corrupt(self.record.request.policy, precision=Decimal("0.03"))
        for request in (
            corrupt(self.record.request, policy=policy),
            corrupt(
                self.record.request,
                identity=corrupt(self.record.request.identity, run_id=""),
            ),
        ):
            with self.assertRaises(LedgerError):
                self.ledger.save_allocation(corrupt(self.record, request=request))

    def test_integer_overflow_rejected_without_truncation(self):
        record = allocate(self.source, MAX_UNITS + 1)
        with self.assertRaises(LedgerError):
            self.ledger.save_allocation(record)
        self.assertEqual(self.count("allocations"), 0)

    def test_signed_int64_maximum_roundtrips(self):
        record = allocate(self.source, MAX_UNITS)
        self.assertEqual(self.ledger.save_allocation(record).allocation, record)

    def test_strict_fraction_and_codec_serialization(self):
        self.assertEqual(
            decode_record(canonical_record(Fraction(-1, 3))), Fraction(-1, 3)
        )
        raw = json.loads(canonical_record(Fraction(1, 3)))
        for replacement in (["2", "6"], ["1", "0"], [1, 3], ["1", "-3"]):
            raw["value"]["fraction"] = replacement
            with self.assertRaises(LedgerIntegrityError):
                decode_record(json.dumps(raw, separators=(",", ":"), sort_keys=True))
        with self.assertRaises(LedgerIntegrityError):
            decode_record('{"codec_version":1,"value":0.1}')
        with self.assertRaises(LedgerIntegrityError):
            decode_record('{"codec_version":2,"value":0}')

    def test_duplicate_json_keys_rejected(self):
        with self.assertRaises(LedgerIntegrityError):
            decode_record('{"codec_version":1,"codec_version":1,"value":0}')

    def test_exact_roundtrip_does_not_mutate_input(self):
        before = canonical_record(self.record)
        stored = self.ledger.save_allocation(self.record)
        self.assertEqual(canonical_record(stored.allocation), before)
        self.assertEqual(canonical_record(self.record), before)

    def test_held_allocation_only_creates_audit_event(self):
        held = allocate(self.source, expected_attribution_sha256="0" * 64)
        self.assertIsNone(self.ledger.save_allocation(held))
        self.assertEqual(self.count("allocations"), 0)
        self.assertEqual(self.count("allocation_lines"), 0)
        self.assertEqual(self.ledger.audit_events(held.request.identity)[0][3], "held")

    def test_listing_is_per_round_not_mutable_balance(self):
        record = self.equal(3)
        # This fixture run reference differs from the adaptive fixture, so use
        # its own attempt rather than quietly merging two evidence runs.
        self.ledger.save_allocation(record)
        self.assertEqual(len(self.ledger.list_allocations(record.request.identity)), 1)
        self.assertIsNone(self.ledger.get_allocation(record.request.identity, 99))

    def test_no_training_or_blockchain_dependency(self):
        code = "import sys; import src.rewards.storage; assert not {'xgboost','flwr','web3','rizemind','src.v7_runtime','src.client'}.intersection(sys.modules)"
        result = subprocess.run(
            [sys.executable, "-c", code], capture_output=True, text=True, check=False
        )
        self.assertEqual(result.returncode, 0, result.stderr)
        from contextlib import ExitStack

        with ExitStack() as stack:
            mocks = [
                stack.enter_context(
                    patch(target, side_effect=AssertionError("forbidden"))
                )
                for target in (
                    "socket.socket.connect",
                    "socket.socket.connect_ex",
                    "urllib.request.urlopen",
                )
            ]
            self.ledger.save_allocation(self.record)
            for mocked in mocks:
                mocked.assert_not_called()


class LegacyRoundOneStorageTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from src.rewards.adapters.v7 import participant_registry
        from src.rewards.runner import run_offline
        from tests.test_reward_runner import make_bundle, synthetic_context

        cls.temporary = tempfile.TemporaryDirectory()
        base = Path(cls.temporary.name)
        cls.bundle = base / "inputs"
        cls.pin = make_bundle(cls.bundle, rounds=2)
        cls.identity, cls.registry = synthetic_context()
        cls.output = base / "run"
        with patch.dict(os.environ, {"V7_PHASE_GATEWAY": ""}):
            cls.training = run_offline(
                bundle_root=cls.bundle,
                expected_manifest_sha256=cls.pin,
                identity=cls.identity,
                registry=cls.registry,
                output=cls.output,
            )
        cls.allocation = allocate_round1(
            evidence_root=cls.output,
            identity=cls.identity,
            registry=cls.registry,
            budget_units=10000,
            expected_run_manifest_sha256=cls.training.run_manifest.sha256,
            expected_round_manifest_sha256=cls.training.round_manifests[0].sha256,
            reference_tie_order=("calyx", "bezero", "sylvera"),
        )
        cls.request = RoundRequest(
            cls.identity,
            1,
            participant_registry(cls.identity, cls.registry),
            FrameworkPolicy(),
            "v7_xgboost_v1",
            cls.training.run_manifest,
            cls.training.round_manifests[0],
        )

    @classmethod
    def tearDownClass(cls):
        cls.temporary.cleanup()

    def test_genuine_step4_result_stored_without_reinterpretation(self):
        with (
            tempfile.TemporaryDirectory() as directory,
            RewardLedger(Path(directory) / "ledger.sqlite3") as ledger,
        ):
            saved = ledger.save_allocation(self.allocation, request=self.request)
            self.assertEqual(saved.allocation, self.allocation)
            self.assertEqual(
                [
                    line.total_units
                    for line in ledger.allocation_lines(self.identity, 1)
                ],
                [3333, 3334, 3333],
            )
            self.assertTrue(
                all(
                    line.signed_value is None
                    for line in ledger.allocation_lines(self.identity, 1)
                )
            )

    def test_legacy_requires_explicit_context(self):
        with (
            tempfile.TemporaryDirectory() as directory,
            RewardLedger(Path(directory) / "ledger.sqlite3") as ledger,
        ):
            with self.assertRaises(LedgerError):
                ledger.save_allocation(self.allocation)

    def test_genuine_v7_adaptive_result_and_round1_share_frozen_run(self):
        from src.rewards.adapters.v7 import V7Adapter
        from src.rewards.framework import evaluate_round
        from src.rewards.metrics import EvaluationSpec
        from src.rewards.shapley import calculate_shapley, utility_set_sha256

        before = {p: p.read_bytes() for p in self.output.rglob("*") if p.is_file()}
        request = replace(
            self.request,
            round_id=2,
            evidence_reference=self.training.round_manifests[1],
        )
        with patch("xgboost.train", side_effect=AssertionError("no retraining")):
            utilities = evaluate_round(
                V7Adapter(self.output, self.bundle, self.registry),
                request,
                EvaluationSpec("macro_f1", (0, 1, 2)),
            )
            source = calculate_shapley(
                utilities,
                expected_request=request,
                expected_utility_sha256=utility_set_sha256(utilities),
            )
            adaptive = allocate(source)
            with tempfile.TemporaryDirectory() as directory:
                path = Path(directory) / "ledger.sqlite3"
                with RewardLedger(path) as ledger:
                    ledger.save_allocation(self.allocation, request=self.request)
                    saved = ledger.save_allocation(adaptive)
                    self.assertEqual(saved.allocation, adaptive)
                with RewardLedger(path) as ledger:
                    self.assertEqual(ledger.get_allocation(self.identity, 2), saved)
                    self.assertEqual(len(ledger.list_allocations(self.identity)), 2)
        self.assertEqual(
            before, {p: p.read_bytes() for p in self.output.rglob("*") if p.is_file()}
        )

    def test_legacy_wrong_evidence_rejected(self):
        with (
            tempfile.TemporaryDirectory() as directory,
            RewardLedger(Path(directory) / "ledger.sqlite3") as ledger,
        ):
            wrong = replace(
                self.request,
                evidence_reference=replace(
                    self.request.evidence_reference, sha256="0" * 64
                ),
            )
            with self.assertRaises(LedgerError):
                ledger.save_allocation(self.allocation, request=wrong)
