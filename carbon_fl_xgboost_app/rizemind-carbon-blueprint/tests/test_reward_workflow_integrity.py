"""Tampering only in owned synthetic fixtures; never real manifests or ledgers."""

import json
import sqlite3
import tempfile
import unittest
from contextlib import closing
from pathlib import Path
from unittest.mock import patch

from scripts import aggregate_rewards_v1 as aggregate
from scripts import reward_analysis_v1 as analysis
from scripts import reward_workflow_v1 as wf
from src.rewards.adapters.v7 import V7Adapter
from src.rewards.storage import RewardLedger, decode_record
from tests.reward_workflow_fixtures import descriptor, fixture, permission, save


class WorkflowIntegrityTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.live_catalog_before = {
            file: file.read_bytes()
            for file in (
                wf.PERMISSIONS,
                wf.PROJECT / "reward_configs/guarded_capture_approvals_v4.json",
            )
        }
        cls.temp = tempfile.TemporaryDirectory()
        cls.addClassCleanup(cls.temp.cleanup)
        cls.root = Path(cls.temp.name)
        cls.case = fixture(cls.root / "case", 123, early=True, prospective=True)
        cls.ref = descriptor(cls.case)

    def setUp(self):
        self.originals = {
            p: p.read_bytes() for p in self.case["root"].rglob("*") if p.is_file()
        }

    def tearDown(self):
        for file, raw in self.originals.items():
            file.write_bytes(raw)

    def modify(self, relative, mutate):
        file = self.case["root"] / relative
        value = json.loads(file.read_text())
        mutate(value)
        save(file, value)

    def reject(self, *, refresh=False):
        ref = descriptor(self.case) if refresh else self.ref
        with self.assertRaises((ValueError, FileNotFoundError)):
            aggregate.verify_result(ref)

    def test_missing_round_model(self):
        (
            self.case["root"] / "capture/rounds/round_000002/aggregated_model.json"
        ).unlink()
        self.reject()

    def test_changed_round_model(self):
        (
            self.case["root"] / "capture/rounds/round_000002/aggregated_model.json"
        ).write_bytes(b"{}")
        self.reject()

    def test_prediction_mismatch(self):
        self.modify(
            "capture/rounds/round_000002/validation_predictions.json",
            lambda a: a[0].__setitem__(0, 0.9),
        )
        self.reject()

    def test_baseline_prediction_mismatch(self):
        self.modify(
            "baseline/capture_disabled/round_predictions.json",
            lambda a: a[0][0].__setitem__(0, 0.9),
        )
        self.reject()

    def test_missing_baseline_model(self):
        (
            self.case["root"]
            / "baseline/capture_disabled/baseline_models/round_000001.json"
        ).unlink()
        self.reject()

    def test_invalid_stopping_history(self):
        self.modify("capture/history.json", lambda a: a[0].update(val_f1_macro=0.99))
        self.reject()

    def test_changed_prospective_manifest(self):
        self.modify("budget.json", lambda a: a["payload"].update(rate_units=10001))
        self.reject()

    def test_inconsistent_resolved_schedule(self):
        self.modify(
            "results/resolved_budget_schedule_v1.json",
            lambda a: a["payload"].update(total_budget_units=1),
        )
        self.reject(refresh=True)

    def test_wrong_frozen_ledger_binding(self):
        with (
            closing(
                sqlite3.connect(self.case["root"] / "results/rewards.sqlite3")
            ) as db,
            db,
        ):
            db.execute("UPDATE run_budget_bindings SET content_hash=?", ("0" * 64,))
        self.reject(refresh=True)

    def test_incomplete_allocation_coverage(self):
        with (
            closing(
                sqlite3.connect(self.case["root"] / "results/rewards.sqlite3")
            ) as db,
            db,
        ):
            db.execute("DROP TRIGGER lines_delete")
            db.execute("DROP TRIGGER allocation_no_delete")
            db.execute(
                "DELETE FROM allocation_lines WHERE content_hash IN (SELECT content_hash FROM allocations WHERE round_id=2)"
            )
            db.execute("DELETE FROM allocations WHERE round_id=2")
        self.reject(refresh=True)

    def test_duplicate_allocation_idempotent(self):
        file = self.case["root"] / "results/rewards.sqlite3"
        with RewardLedger(file) as ledger:
            raw = ledger._connection.execute(
                "SELECT payload FROM allocations WHERE round_id=1"
            ).fetchone()[0]
            stored = decode_record(raw)
            allocation = stored["allocation"] if type(stored) is dict else stored
            # The established row is decoded through the public allocation read.
            current = ledger.get_allocation(self.case["identity"], 1)
            self.assertIsNotNone(allocation)
            first = ledger.save_allocation(current.allocation, request=current.request)
            self.assertEqual(
                first,
                ledger.save_allocation(current.allocation, request=current.request),
            )
            self.assertEqual(len(ledger.list_allocations(self.case["identity"])), 2)

    def test_invalid_draft_amount(self):
        self.modify(
            "results/settlement.json",
            lambda a: a["draft"]["lines"][0].update(total_units=999999),
        )
        self.reject(refresh=True)

    def test_payment_authorization_forbidden(self):
        self.modify(
            "results/settlement.json",
            lambda a: a["draft"].update(payment_authorized=True),
        )
        self.reject(refresh=True)

    def test_missing_completion_prerequisite(self):
        self.modify(
            "results/completion.json",
            lambda a: a.update(training_completion_verified=False),
        )
        self.reject(refresh=True)

    def test_missing_report(self):
        (self.case["root"] / "results/fairness.json").unlink()
        self.reject()

    def test_stale_fairness(self):
        self.modify(
            "results/fairness.json",
            lambda a: a["report"]["accumulation"].update(total_allocated_units=1),
        )
        self.reject(refresh=True)

    def test_incompatible_comparison_version(self):
        self.modify(
            "results/comparison.json",
            lambda a: a["report"].update(schema_version="other"),
        )
        self.reject(refresh=True)

    def test_counterfactual_adaptive_mismatch(self):
        self.modify(
            "results/comparison.json",
            lambda a: next(
                p
                for p in a["report"]["secondary"]["policies"]
                if p["policy_id"] == "adaptive"
            )["participants"][0].update(total_units=1),
        )
        self.reject(refresh=True)

    def test_missing_coalition_fails_before_ledger(self):
        config = dict(self.case["config"], output=str(self.root / "failed_coalition"))
        file = self.root / "failed_analysis.json"
        ref = save(file, config)
        with (
            permission(self.root, file, "reward_analysis"),
            patch.object(
                analysis, "required_prospective_pin", return_value=self.case["auth_pin"]
            ),
            patch.object(V7Adapter, "reconstruct_round", return_value=()),
        ):
            with self.assertRaises(ValueError):
                analysis.execute(file, ref["sha256"], approved=True)
        self.assertFalse((self.root / "failed_coalition/rewards.sqlite3").exists())
        self.assertTrue((self.root / "failed_coalition/failure.json").exists())

    def test_locked_final_test_flag_rejected_without_access(self):
        self.modify(
            "inputs/manifest.json",
            lambda a: a.update(final_test_features_included=True),
        )
        self.reject()

    def test_incompatible_policy_versions(self):
        row = dict(
            seed=42,
            identity=dict(experiment_id="x", policy_version="a"),
            policy_sha256="a",
            comparison_method="v1",
            evidence_kind="synthetic_fixture",
        )
        other = dict(row, seed=123, policy_sha256="b")
        with (
            patch.object(aggregate, "verify_result", side_effect=[row, other]),
            self.assertRaises(ValueError),
        ):
            aggregate.aggregate([{}, {}])

    def test_no_live_permission_activated(self):
        for file, original in self.live_catalog_before.items():
            self.assertEqual(file.read_bytes(), original)

    def test_sidecar_change_during_read_is_rejected(self):
        original = self.case["root"] / "results/rewards.sqlite3"
        sidecar = Path(str(original) + "-wal")
        self.assertFalse(sidecar.exists())
        try:
            with self.assertRaises(ValueError):
                with wf.readonly_ledger(original):
                    sidecar.write_bytes(b"synthetic unexpected sidecar")
        finally:
            sidecar.unlink(missing_ok=True)
