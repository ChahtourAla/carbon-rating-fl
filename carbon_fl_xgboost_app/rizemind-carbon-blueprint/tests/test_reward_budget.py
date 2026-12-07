"""Budget conflicts use temporary synthetic evidence, never the real approval."""

import json
import sqlite3
import tempfile
import unittest
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
from dataclasses import replace
from decimal import Decimal
from pathlib import Path
from unittest.mock import patch

from src.rewards.accumulation import accumulate_unpaid
from src.rewards.budget import canonical_hash, load_budget_binding
from src.rewards.evidence import digest, document, json_bytes
from src.rewards.framework import allocate_initial_round
from src.rewards.reporting import make_report
from src.rewards.schema import (
    ArtifactReference,
    CalculationScope,
    RewardValidationError,
)
from src.rewards.shapley import _document
from src.rewards.storage import RewardLedger, canonical_record, decode_record
from tests import test_reward_framework as fixtures


class BudgetBindingTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        helper = fixtures.GenericFrameworkTests()
        helper.root = self.root
        self.adapter, self.old = helper.fixture(n=5)
        registry = json_bytes(document(self.old.registry))
        (self.root / "registry.json").write_bytes(registry)
        header = json_bytes(
            {
                "identity": document(self.old.identity),
                "references": {
                    "registry.json": {
                        "path": "registry.json",
                        "sha256": digest(registry),
                    }
                },
            }
        )
        (self.root / "run_manifest.json").write_bytes(header)
        policy = Path("reward_configs/adaptive_v1.json")
        self.payload = {
            "schema_version": "research_budget_approval_v1",
            "source_identity": document(self.old.identity),
            "policy_version": "adaptive_v1",
            "calculation_scope": "simulation",
            "nonpayable": True,
            "precision": "0.01",
            "unit_definition": "virtual research units",
            "executed_round_ids": list(range(1, 20)),
            "budget_schedule": [
                {"round_id": r, "budget_units": 10000} for r in range(1, 20)
            ],
            "total_budget_units": 190000,
            "frozen_policy_reference": {
                "path": policy.as_posix(),
                "sha256": digest(policy.read_bytes()),
            },
            "source_run_manifest_reference": {
                "path": str((self.root / "run_manifest.json").resolve()),
                "sha256": digest(header),
            },
        }
        self.manifest = self.root / "budget.json"
        self.pin = canonical_hash(self.payload)
        self.write()
        self.binding = self.load()
        self.request = replace(
            self.old,
            run_reference=ArtifactReference("run_manifest.json", digest(header)),
            schema_version="framework_budget_v2",
            budget_binding=self.binding,
        )
        self.adapter.request = self.request
        self.record = allocate_initial_round(self.adapter, self.request, 10000)
        self.assertEqual(self.record.status, "finalized_unpaid")
        self.db = self.root / "ledger.sqlite3"

    def write(self):
        self.manifest.write_text(
            json.dumps(
                {
                    "payload": self.payload,
                    "canonical_sha256": canonical_hash(self.payload),
                }
            )
        )

    def load(self, pin=None):
        return load_budget_binding(
            self.manifest,
            expected_canonical_sha256=pin or self.pin,
            identity=self.old.identity,
            evidence_root=self.root,
        )

    def save(self):
        with RewardLedger(self.db) as ledger:
            return ledger.save_allocation(self.record)

    def test_schedule_19_rounds_and_total(self):
        self.assertEqual(self.binding.schedule, tuple((r, 10000) for r in range(1, 20)))
        self.assertEqual(self.binding.total_units, 190000)

    def test_canonical_hash_independent_of_json_spacing(self):
        self.manifest.write_text(
            json.dumps(
                {"canonical_sha256": self.pin, "payload": self.payload}, indent=4
            )
        )
        self.assertEqual(self.load(), self.binding)

    def test_typed_roundtrip(self):
        self.assertEqual(decode_record(canonical_record(self.record)), self.record)

    def test_historical_codec_does_not_add_field(self):
        encoded = canonical_record(self.old)
        self.assertNotIn('"budget_binding"', encoded)
        self.assertEqual(decode_record(encoded), self.old)

    def test_historical_math_hash_document_unchanged(self):
        self.assertNotIn("budget_binding", _document(self.old))
        self.assertIn("budget_binding", _document(self.request))

    def test_new_hash_contains_reference(self):
        self.assertIn(self.pin, canonical_record(self.record))

    def test_missing_binding_new_version(self):
        with self.assertRaises(RewardValidationError):
            replace(self.request, budget_binding=None)

    def test_historical_version_with_binding(self):
        with self.assertRaises(RewardValidationError):
            replace(self.request, schema_version="framework_v1")

    def test_required_run_cannot_downgrade_fresh_database(self):
        with patch("src.rewards.budget.required_pin", return_value=self.pin):
            with self.assertRaises(RewardValidationError):
                replace(self.old, schema_version="framework_v1")

    def test_wrong_trusted_pin(self):
        with self.assertRaises(RewardValidationError):
            self.load("0" * 64)

    def test_wrong_run(self):
        with self.assertRaises(RewardValidationError):
            replace(self.request, identity=replace(self.old.identity, run_id="other"))

    def test_wrong_experiment(self):
        with self.assertRaises(RewardValidationError):
            replace(
                self.binding, identity=replace(self.old.identity, experiment_id="other")
            )

    def test_wrong_registry(self):
        with self.assertRaises(RewardValidationError):
            replace(
                self.binding,
                registry_reference=ArtifactReference("registry.json", "1" * 64),
            )

    def test_wrong_policy_reference(self):
        with self.assertRaises(RewardValidationError):
            replace(
                self.binding,
                policy_reference=ArtifactReference(
                    "reward_configs/adaptive_v1.json", "1" * 64
                ),
            )

    def test_wrong_precision(self):
        with self.assertRaises(RewardValidationError):
            replace(self.binding, precision=Decimal("0.1"))

    def test_wrong_total(self):
        with self.assertRaises(RewardValidationError):
            replace(self.binding, total_units=190001)

    def test_wrong_scope(self):
        with self.assertRaises(RewardValidationError):
            replace(
                self.binding,
                identity=replace(self.old.identity, scope=CalculationScope.COMPARISON),
            )

    def test_payable_rejected(self):
        with self.assertRaises(RewardValidationError):
            replace(self.binding, nonpayable=False)

    def test_duplicate_round(self):
        with self.assertRaises(RewardValidationError):
            replace(self.binding, schedule=self.binding.schedule + ((19, 10000),))

    def test_out_of_schedule_round(self):
        with self.assertRaises(RewardValidationError):
            replace(self.request, round_id=20)

    def test_caller_amount_10001_rejected(self):
        with self.assertRaises(RewardValidationError):
            allocate_initial_round(self.adapter, self.request, 10001)

    def test_omitted_round_19(self):
        with self.assertRaises(RewardValidationError):
            replace(
                self.binding, schedule=self.binding.schedule[:-1], total_units=180000
            )

    def test_modified_manifest(self):
        self.payload["budget_schedule"][0]["budget_units"] = 10001
        self.write()
        with self.assertRaises(RewardValidationError):
            self.load()

    def test_manifest_unavailable(self):
        self.manifest.unlink()
        with self.assertRaises(OSError):
            self.load()

    def test_reopen_preserves_binding(self):
        saved = self.save()
        with RewardLedger(self.db, read_only=True) as ledger:
            snap = ledger.read_run_snapshot(self.old.identity)
            self.assertEqual(snap.budget_binding, self.binding)
            self.assertEqual(snap.allocations, (saved,))

    def test_identical_retry(self):
        with RewardLedger(self.db) as ledger:
            first = ledger.save_allocation(self.record)
            self.assertEqual(first, ledger.save_allocation(self.record))
            self.assertEqual(
                len(ledger.read_run_snapshot(self.old.identity).allocations), 1
            )

    def test_changed_manifest_invalidates_reopen(self):
        self.save()
        self.payload["unit_definition"] = "replaced"
        self.write()
        with self.assertRaises(RewardValidationError):
            RewardLedger(self.db, read_only=True)

    def test_accumulation_revalidates(self):
        with RewardLedger(self.db) as ledger:
            ledger.save_allocation(self.record)
            self.payload["unit_definition"] = "replaced"
            self.write()
            with self.assertRaises(RewardValidationError):
                accumulate_unpaid(ledger, self.old.identity)

    def test_report_rejects_stale_budget(self):
        with RewardLedger(self.db) as ledger:
            ledger.save_allocation(self.record)
            report = make_report(
                "test",
                (),
                identity=self.old.identity,
                snapshot=ledger.read_run_snapshot(self.old.identity),
            )
            self.assertIn("budget_provenance", report.to_dict())
            self.payload["unit_definition"] = "replaced"
            self.write()
            with self.assertRaises(RewardValidationError):
                report.to_dict()

    def test_transaction_failure_rolls_back_migration(self):
        with RewardLedger(self.db) as ledger:
            with patch.object(
                ledger, "_insert_line", side_effect=RuntimeError("injected")
            ):
                with self.assertRaises(RewardValidationError):
                    ledger.save_allocation(self.record)
            self.assertEqual(
                ledger._connection.execute("PRAGMA user_version").fetchone()[0], 1
            )
            self.assertEqual(
                ledger._connection.execute("SELECT count(*) FROM runs").fetchone()[0], 0
            )

    def test_concurrent_identical_registration(self):
        def save(_):
            with RewardLedger(self.db) as ledger:
                return ledger.save_allocation(self.record)

        with RewardLedger(self.db):
            pass
        with ThreadPoolExecutor(max_workers=2) as pool:
            a, b = list(pool.map(save, range(2)))
        self.assertEqual(a, b)

    def test_conflicting_concurrent_bindings(self):
        self.payload["unit_definition"] = "different virtual study"
        alternate = self.root / "alternate.json"
        alternate.write_text(
            json.dumps(
                {
                    "payload": self.payload,
                    "canonical_sha256": canonical_hash(self.payload),
                }
            )
        )
        binding = load_budget_binding(
            alternate,
            expected_canonical_sha256=canonical_hash(self.payload),
            identity=self.old.identity,
            evidence_root=self.root,
        )
        request = replace(self.request, budget_binding=binding)
        self.adapter.request = request
        other = allocate_initial_round(self.adapter, request, 10000)

        def save(record):
            try:
                with RewardLedger(self.db) as ledger:
                    ledger.save_allocation(record)
                return True
            except RewardValidationError:
                return False

        with RewardLedger(self.db):
            pass
        with ThreadPoolExecutor(max_workers=2) as pool:
            self.assertEqual(
                sorted(pool.map(save, (self.record, other))), [False, True]
            )

    def test_ledger_binding_tamper_detected(self):
        self.save()
        with closing(sqlite3.connect(self.db, isolation_level=None)) as connection:
            connection.execute(
                "UPDATE run_budget_bindings SET content_hash=?", ("0" * 64,)
            )
        with self.assertRaises(RewardValidationError):
            RewardLedger(self.db, read_only=True)

    def test_old_binding_cannot_be_replaced_on_registration(self):
        self.save()
        self.payload["unit_definition"] = "another study"
        self.write()
        with self.assertRaises(RewardValidationError):
            self.save()

    def test_v1_migration_keeps_historical_payload_and_hash(self):
        old_record = allocate_initial_round(self.adapter, self.old, 10000)
        # Fixture adapter expects its original context for this historical example.
        self.adapter.request = self.old
        old_record = allocate_initial_round(self.adapter, self.old, 10000)
        with RewardLedger(self.db) as ledger:
            saved = ledger.save_allocation(old_record)
            before = tuple(
                ledger._connection.execute(
                    "SELECT content_hash,payload FROM allocations"
                )
            )
        # Explicit schema migration is additive and does not rewrite payloads.
        from src.rewards.storage import _BUDGET_SCHEMA

        with closing(sqlite3.connect(self.db, isolation_level=None)) as connection:
            connection.execute(_BUDGET_SCHEMA)
            connection.execute("PRAGMA user_version=2")
        with RewardLedger(self.db, read_only=True) as ledger:
            self.assertEqual(
                tuple(
                    ledger._connection.execute(
                        "SELECT content_hash,payload FROM allocations"
                    )
                ),
                before,
            )
            self.assertEqual(
                ledger.read_run_snapshot(self.old.identity).allocations, (saved,)
            )


if __name__ == "__main__":
    unittest.main()
