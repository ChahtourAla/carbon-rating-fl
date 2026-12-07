import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from src.rewards.evidence import digest, json_bytes, read_json
from src.rewards.registry import create_registry
from src.rewards.replay import preflight, replay_seed42
from src.rewards.runner import run_offline
from src.rewards.schema import CalculationScope, RewardValidationError, RunIdentity
from tests.test_reward_runner import make_bundle


class ReplaySafetyTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name)
        self.bundle = self.root / "bundle"
        self.pin = make_bundle(self.bundle)

    def test_phase_gate_before_training(self):
        with patch("src.rewards.replay.run_offline") as train:
            with self.assertRaises(RewardValidationError):
                replay_seed42(
                    bundle_root=self.bundle,
                    expected_manifest_sha256=self.pin,
                    output=self.root / "out",
                    budget_units=10000,
                )
            train.assert_not_called()

    def test_other_seeds_not_executable(self):
        with self.assertRaises(RewardValidationError):
            preflight(self.bundle, self.pin, self.root / "out", seed=123)

    def test_wrong_hash(self):
        with self.assertRaises(RewardValidationError):
            preflight(self.bundle, "0" * 64, self.root / "out")

    def test_existing_output(self):
        output = self.root / "out"
        output.mkdir()
        with self.assertRaises(RewardValidationError):
            preflight(self.bundle, self.pin, output)

    def test_output_inside_input(self):
        with self.assertRaises(RewardValidationError):
            preflight(self.bundle, self.pin, self.bundle / "out")

    def test_missing_input(self):
        with self.assertRaises((OSError, RewardValidationError)):
            preflight(self.root / "missing", self.pin, self.root / "out")

    def test_unapproved_runtime_provenance(self):
        with self.assertRaises(RewardValidationError):
            preflight(self.bundle, self.pin, self.root / "out")

    def test_invalid_budget_before_training(self):
        for budget in (-1, True, 2**63):
            with self.subTest(budget=budget), self.assertRaises(RewardValidationError):
                replay_seed42(
                    bundle_root=self.bundle,
                    expected_manifest_sha256=self.pin,
                    output=self.root / "out",
                    budget_units=budget,
                    phase_a_verified=True,
                )

    def test_genuine_replay_operation_on_synthetic_bundle(self):
        registry = create_registry(
            "fixture",
            participant_identities={
                name: "fixture:" + name for name in ("calyx", "bezero", "sylvera")
            },
        )
        reference = run_offline(
            bundle_root=self.bundle,
            expected_manifest_sha256=self.pin,
            identity=RunIdentity(
                "fixture", "reference", "adaptive_v1", CalculationScope.SIMULATION, 42
            ),
            registry=registry,
            output=self.root / "reference",
        )
        (self.bundle / "source_model.json").write_bytes(reference.best_model)
        (self.bundle / "source_frozen.json").write_bytes(
            json_bytes({"best_round": reference.best_round})
        )
        manifest = read_json((self.bundle / "manifest.json").read_bytes())
        manifest["prepared_versions"] = {"xgboost": "3.1.3"}
        for name in ("source_model.json", "source_frozen.json"):
            manifest["files"][name] = digest((self.bundle / name).read_bytes())
        raw = json_bytes(manifest)
        (self.bundle / "manifest.json").write_bytes(raw)
        report = replay_seed42(
            bundle_root=self.bundle,
            expected_manifest_sha256=digest(raw),
            output=self.root / "replay",
            budget_units=10000,
            phase_a_verified=True,
        )
        self.assertTrue(report.to_dict()["nonpayable"])
        self.assertTrue((self.root / "replay" / "reports" / "validation.csv").is_file())
        self.assertFalse((self.root / "replay" / "reviews.sqlite3").exists())
