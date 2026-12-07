"""Small synthetic orchestration tests, never real-data training."""

import json
import tempfile
import unittest
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from scripts import analyze_seed123_rewards as analysis
from src.rewards.budget import canonical_hash
from src.rewards.evidence import digest
from src.rewards.schema import RewardValidationError
from tests import test_reward_prospective_budget as fixtures


class Seed123AnalysisTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)

    def binding(self, **changes):
        values = dict(
            schedule=tuple((r, 10000) for r in range(1, 61)),
            total_units=600000,
            prospective_sha256=analysis.PROSPECTIVE_PIN,
            precision="0.01",
            schema_version="prospective_budget_binding_v1",
        )
        return SimpleNamespace(**(values | changes))

    def test_exact_sixty_round_schedule(self):
        analysis.verify_schedule(self.binding())

    def test_wrong_rate_rejected(self):
        with self.assertRaises(RewardValidationError):
            analysis.verify_schedule(
                self.binding(schedule=tuple((r, 10001) for r in range(1, 61)))
            )

    def test_missing_round_rejected(self):
        with self.assertRaises(RewardValidationError):
            analysis.verify_schedule(
                self.binding(schedule=self.binding().schedule[:-1])
            )

    def test_wrong_total_rejected(self):
        with self.assertRaises(RewardValidationError):
            analysis.verify_schedule(self.binding(total_units=590000))

    def test_wrong_prospective_pin_rejected(self):
        with self.assertRaises(RewardValidationError):
            analysis.verify_schedule(self.binding(prospective_sha256="0" * 64))

    def test_historical_downgrade_rejected(self):
        with self.assertRaises(RewardValidationError):
            analysis.verify_schedule(self.binding(schema_version="budget_binding_v1"))

    def test_wrong_precision_rejected(self):
        with self.assertRaises(RewardValidationError):
            analysis.verify_schedule(self.binding(precision="0.001"))

    def test_seed_isolated_output(self):
        with self.assertRaises(RewardValidationError):
            analysis.safe_output(self.root)

    def test_preexisting_results_rejected(self):
        output = self.root / "reward_validation/step18_seed123_reward_analysis_01"
        (output / "results_v1").mkdir(parents=True)
        with patch.object(analysis, "PROJECT", self.root):
            with self.assertRaises(RewardValidationError):
                analysis.safe_output(output)

    def test_fresh_isolated_output(self):
        output = self.root / "reward_validation/step18_seed123_reward_analysis_01"
        output.mkdir(parents=True)
        with patch.object(analysis, "PROJECT", self.root):
            self.assertEqual(analysis.safe_output(output), output.resolve())

    def test_explicit_acknowledgement_required(self):
        with patch.object(
            analysis, "preflight", side_effect=AssertionError("must not run")
        ):
            with self.assertRaises(RewardValidationError):
                analysis.analyze(self.root)

    def test_capture_inventory_is_read_only_and_pinned(self):
        capture, audit = self.root / "capture", self.root / "audit"
        capture.mkdir()
        audit.mkdir()
        evidence = capture / "evidence.json"
        evidence.write_bytes(b"synthetic evidence")
        inventory = {"files": {"evidence.json": digest(evidence.read_bytes())}}
        raw = json.dumps(inventory).encode()
        (audit / "capture_inventory.json").write_bytes(raw)
        payload = {"files": {"capture_inventory.json": digest(raw)}}
        pin = canonical_hash(payload)
        (audit / "output_manifest.json").write_text(
            json.dumps(dict(payload=payload, canonical_sha256=pin))
        )
        with (
            patch.object(analysis, "CAPTURE", capture),
            patch.object(analysis, "AUDIT", audit),
            patch.object(analysis, "AUDIT_PIN", pin),
        ):
            self.assertEqual(analysis.verify_capture_inventory(), inventory["files"])
            self.assertEqual(evidence.read_bytes(), b"synthetic evidence")
            evidence.write_bytes(b"modified synthetic evidence")
            with self.assertRaises(RewardValidationError):
                analysis.verify_capture_inventory()

    def test_synthetic_prospective_pipeline_no_training_or_approval(self):
        fixture_class = fixtures.ProspectiveBudgetTests
        fixture_class.setUpClass()
        fixture = fixture_class(methodName="test_positive_rate")
        self.addCleanup(fixture_class.doClassCleanups)
        self.addCleanup(fixture.doCleanups)
        fixture.setUp()
        binding = fixture.resolve()
        requests = tuple(
            replace(
                r, schema_version="framework_prospective_v3", budget_binding=binding
            )
            for r in fixture.requests
        )
        root = self.root / "synthetic_analysis"
        root.mkdir()
        baseline_bytes = {
            p: p.read_bytes() for p in fixture.source.rglob("*") if p.is_file()
        }
        plan = (root, fixture.adapter, requests, fixture.training.terminal_evidence, {})
        with (
            patch.object(analysis, "preflight", return_value=plan),
            patch.object(analysis, "capture_inventory", return_value={}),
            patch(
                "src.rewards.runner.run_offline",
                side_effect=AssertionError("training forbidden"),
            ),
            patch(
                "src.rewards.approval.accept_settlement",
                create=True,
                side_effect=AssertionError("approval forbidden"),
            ),
        ):
            output = analysis.analyze(root, approved=True)
        self.assertEqual(output, root / "results_v1")
        status = json.loads((output / "analysis_status.json").read_text())
        self.assertEqual(status["budget_units"], len(requests) * 10000)
        self.assertEqual(status["review"], "not_invoked_unapproved")
        self.assertTrue((output / "settlement_validation.json").is_file())
        self.assertFalse((output / "round_0001_shapley.json").exists())
        self.assertEqual(
            len(list(output.glob("round_*_allocation.json"))), len(requests)
        )
        for path, raw in baseline_bytes.items():
            self.assertEqual(path.read_bytes(), raw)
