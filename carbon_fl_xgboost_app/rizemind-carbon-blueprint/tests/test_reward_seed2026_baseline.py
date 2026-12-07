"""Small synthetic baseline-observer tests; no real research data or capture."""

import json
import shutil
import tempfile
import unittest
from dataclasses import replace
from pathlib import Path
from unittest.mock import patch

from scripts import seed2026_baseline as driver
from src.rewards.evidence import digest, document, json_bytes, runtime_provenance
from src.rewards.schema import RewardValidationError
from tests import test_reward_guarded_capture_v3 as fixtures


class BaselineObserverTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        fixtures.GuardedCaptureV3Tests.setUpClass()
        cls.addClassCleanup(fixtures.GuardedCaptureV3Tests.doClassCleanups)

    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.bundle = self.root / "inputs"
        shutil.copytree(
            Path(fixtures.GuardedCaptureV3Tests.shared.name) / "inputs", self.bundle
        )
        self.attempt = self.root / "attempt"
        self.registry = self.root / "registry.json"
        self.registry.write_bytes(
            json_bytes(document(fixtures.GuardedCaptureV3Tests.registry))
        )
        provenance = runtime_provenance()
        self.config = dict(
            schema_version="seed2026_capture_disabled_baseline_v1",
            identity=document(
                replace(fixtures.GuardedCaptureV3Tests.identity, run_id=driver.RUN_ID)
            ),
            bundle_root=str(self.bundle),
            manifest_sha256=digest((self.bundle / "manifest.json").read_bytes()),
            registry_reference=dict(
                path=str(self.registry), sha256=digest(self.registry.read_bytes())
            ),
            attempt_directory=str(self.attempt),
            minimum_free_bytes=1,
            source_sha256=provenance["source_sha256"],
            wrapper_sha256=digest(Path(driver.__file__).read_bytes()),
            environment={k: provenance[k] for k in ("python", "platform", "versions")},
            nonpayable=True,
            capture_evidence=False,
            maximum_rounds=4,
            approval_basis="Explicit synthetic fixture, no real-data execution",
        )
        self.path = self.root / "config.json"
        self.save()

    def save(self):
        self.path.write_bytes(json_bytes(self.config))

    def reject(self, key, value):
        self.config[key] = value
        self.save()
        with self.assertRaises(RewardValidationError):
            driver.preflight(self.path)
        self.assertFalse(self.attempt.exists())

    def test_preflight_without_training(self):
        driver.preflight(self.path)
        self.assertFalse(self.attempt.exists())

    def test_explicit_execution_required(self):
        with self.assertRaises(RewardValidationError):
            driver.execute(self.path)

    def test_capture_enabled_rejected(self):
        self.reject("capture_evidence", True)

    def test_wrong_seed_rejected(self):
        self.reject("identity", dict(self.config["identity"], seed=123))

    def test_wrong_run_rejected(self):
        self.reject("identity", dict(self.config["identity"], run_id="other"))

    def test_source_changed_rejected(self):
        self.reject("source_sha256", {})

    def test_wrong_input_rejected(self):
        self.reject("manifest_sha256", "0" * 64)

    def test_environment_changed_rejected(self):
        self.reject("environment", {})

    def test_preexisting_output_rejected(self):
        self.attempt.mkdir()
        with self.assertRaises(RewardValidationError):
            driver.preflight(self.path)

    def test_observer_exact_parity_and_independent_reopen(self):
        with patch("socket.socket", side_effect=AssertionError("network forbidden")):
            assessment = driver.execute(self.path, approved=True)
        root = self.attempt / "capture_disabled"
        result = json.loads((root / "run_result.json").read_text())
        control = fixtures.GuardedCaptureV3Tests.training
        self.assertEqual(result["round_model_sha256"], list(control.round_model_sha256))
        self.assertEqual(
            (root / "selected_model.json").read_bytes(), control.best_model
        )
        self.assertEqual(
            json.loads((root / "round_predictions.json").read_text()),
            list(control.round_predictions),
        )
        self.assertFalse(result["capture_evidence"])
        self.assertEqual(assessment["classification"], "verified_exact_comparable")
        self.assertFalse(list(root.rglob("*.sqlite*")))
        with self.assertRaises(RewardValidationError):
            driver.execute(self.path, approved=True)
        inventory = self.attempt / "baseline_inventory_v1.json"
        reference = dict(path=str(inventory), sha256=digest(inventory.read_bytes()))
        self.assertEqual(driver.verify(root, reference, self.config), assessment)
        model = root / "baseline_models/round_000002.json"
        model.write_bytes(model.read_bytes() + b" ")
        with self.assertRaises(RewardValidationError):
            driver.verify(root, reference, self.config)

    def test_observation_write_failure_preserves_attempt_no_retry(self):
        original = driver._write_new

        def fail(root, name, raw):
            if name == "baseline_observations/round_000002.json":
                raise PermissionError("synthetic denial")
            return original(root, name, raw)

        with patch.object(driver, "_write_new", fail):
            with self.assertRaises(PermissionError):
                driver.execute(self.path, approved=True)
        self.assertTrue((self.attempt / "baseline_failure.json").exists())
        self.assertTrue(
            (
                self.attempt / "capture_disabled/baseline_models/round_000001.json"
            ).exists()
        )
        self.assertFalse((self.attempt / "baseline_verification.json").exists())
        with self.assertRaises(RewardValidationError):
            driver.execute(self.path, approved=True)

    def test_wrapper_changed_rejected(self):
        self.reject("wrapper_sha256", "0" * 64)
