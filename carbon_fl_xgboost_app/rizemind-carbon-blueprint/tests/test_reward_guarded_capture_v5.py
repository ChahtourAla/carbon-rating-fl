"""Remaining-seed versioned wrapper tests use tiny synthetic inputs, never real data."""

import json
import os
import shutil
import tempfile
import unittest
from dataclasses import replace
from pathlib import Path
from unittest.mock import patch

from scripts import guarded_reward_capture_v5 as driver
from src.rewards.budget import canonical_hash
from src.rewards.evidence import (
    _RoundCapture,
    digest,
    document,
    json_bytes,
    runtime_provenance,
)
from src.rewards.runner import run_offline
from src.rewards.schema import RewardValidationError
from tests.test_reward_prospective_budget import authorization_payload, ref
from tests.test_reward_runner import make_bundle, synthetic_context


class GuardedCaptureV5Tests(unittest.TestCase):
    SEED = 2026

    @classmethod
    def setUpClass(cls):
        cls.shared = tempfile.TemporaryDirectory()
        cls.addClassCleanup(cls.shared.cleanup)
        root = Path(cls.shared.name)
        bundle = root / "inputs"
        make_bundle(bundle, rounds=4)
        execution = bundle / "execution.json"
        execution.write_bytes(json_bytes(dict(seeds=[42, 123, 2026, 777, 1001])))
        manifest = json.loads((bundle / "manifest.json").read_text())
        manifest["seed"] = manifest["resolved_run_config"]["params"]["seed"] = cls.SEED
        manifest["stopping"]["min_delta"] = 1e-12
        manifest["files"]["execution.json"] = digest(execution.read_bytes())
        (bundle / "manifest.json").write_bytes(json_bytes(manifest))
        identity, cls.registry = synthetic_context()
        cls.identity = replace(
            identity,
            experiment_id="synthetic_guarded",
            run_id=f"capture_{cls.SEED}",
            seed=cls.SEED,
        )
        with patch.dict(os.environ, {"V7_PHASE_GATEWAY": ""}):
            cls.training = run_offline(
                bundle_root=bundle,
                expected_manifest_sha256=digest(
                    (bundle / "manifest.json").read_bytes()
                ),
                identity=replace(cls.identity, run_id=f"baseline_{cls.SEED}"),
                registry=cls.registry,
                output=root / "baseline",
                capture_evidence=False,
            )

    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.bundle = self.root / "inputs"
        self.baseline = self.root / "baseline_archive" / "baseline"
        shutil.copytree(Path(self.shared.name) / "inputs", self.bundle)
        shutil.copytree(Path(self.shared.name) / "baseline", self.baseline)
        self.registry_path = self.root / "registry.json"
        self.registry_path.write_bytes(json_bytes(document(self.registry)))
        self.auth_path = self.root / "prospective.json"
        payload = authorization_payload(self.identity, self.bundle, self.registry_path)
        self.auth_pin = canonical_hash(payload)
        self.auth_path.write_text(
            json.dumps(dict(payload=payload, canonical_sha256=self.auth_pin))
        )
        self.inventory = self.root / "baseline_inventory.json"
        self.inventory.write_text(
            json.dumps(
                dict(
                    schema_version="guarded_baseline_inventory_v1",
                    files={
                        p.relative_to(self.baseline).as_posix(): digest(p.read_bytes())
                        for p in self.baseline.rglob("*")
                        if p.is_file()
                    },
                )
            )
        )
        self.attempt = self.root / "attempt"
        self.config = dict(
            schema_version="guarded_capture_v5",
            identity=document(self.identity),
            bundle_root=str(self.bundle),
            manifest_sha256=digest((self.bundle / "manifest.json").read_bytes()),
            prospective_reference=ref(self.auth_path) | {"sha256": self.auth_pin},
            registry_reference=ref(self.registry_path),
            baseline_root=str(self.baseline),
            baseline_inventory_reference=ref(self.inventory),
            attempt_directory=str(self.attempt),
            diagnostics_directory=str(self.attempt / "handle_diagnostics"),
            source_sha256=runtime_provenance()["source_sha256"],
            wrapper_sha256=digest(Path(driver.__file__).read_bytes()),
            minimum_free_bytes=5 * 1024**3,
            nonpayable=True,
        )
        self.config_path = self.root / "guarded.json"
        self.approvals = self.root / "approvals.json"
        self.enabled = True
        self.write()
        self.patch = patch.object(driver, "APPROVALS", self.approvals)
        self.patch.start()
        self.addCleanup(self.patch.stop)

    def write(self):
        self.config_path.write_bytes(json_bytes(self.config))
        self.approvals.write_text(
            json.dumps(
                dict(
                    schema_version="guarded_capture_approvals_v5",
                    approvals=[
                        dict(
                            identity=self.config["identity"],
                            configuration_sha256=digest(self.config_path.read_bytes()),
                            prospective_sha256=self.auth_pin,
                            execution_enabled=self.enabled,
                        )
                    ],
                )
            )
        )

    def check(self):
        return driver.preflight(self.config_path)

    def reject(self):
        with self.assertRaises((RewardValidationError, FileNotFoundError, KeyError)):
            self.check()

    def modify_baseline(self, name, change):
        path = self.baseline / name
        data = json.loads(path.read_text())
        change(data)
        path.write_bytes(json_bytes(data))
        inventory = json.loads(self.inventory.read_text())
        inventory["files"][name] = digest(path.read_bytes())
        self.inventory.write_text(json.dumps(inventory))
        self.config["baseline_inventory_reference"] = ref(self.inventory)
        self.write()

    def test_valid_remaining_seed_preflight_no_execution(self):
        result = self.check()
        self.assertEqual(result[2].seed, self.SEED)
        self.assertFalse(self.attempt.exists())

    def crlf_authorization(self):
        from src.rewards.prospective import ProspectiveAuthorization

        self.registry_path.write_bytes(
            self.registry_path.read_bytes().replace(b"\n", b"\r\n")
        )
        body = json.loads(self.auth_path.read_bytes())["payload"]
        body["registry_reference"] = ref(self.registry_path)
        self.auth_pin = canonical_hash(body)
        self.auth_path.write_bytes(
            json_bytes(dict(payload=body, canonical_sha256=self.auth_pin))
        )
        self.config["registry_reference"] = ref(self.registry_path)
        self.config["prospective_reference"]["sha256"] = self.auth_pin
        self.write()
        return ProspectiveAuthorization(
            str(self.auth_path), self.auth_pin, self.identity
        )

    def test_crlf_incompatibility_detected_before_training(self):
        self.crlf_authorization()
        with (
            patch.object(
                driver, "run_offline", side_effect=AssertionError("must not train")
            ),
            self.assertRaisesRegex(ValueError, "resolved registry mismatch"),
        ):
            self.check()
        self.assertFalse(self.attempt.exists())

    def test_explicit_crlf_proof_through_guarded_capture(self):
        from src.rewards import registry_representation as representation

        auth = self.crlf_authorization()
        body = representation.proof_payload(auth, self.registry_path.read_bytes())
        proof = self.root / "registry_proof.json"
        proof.write_bytes(
            json_bytes(dict(payload=body, canonical_sha256=canonical_hash(body)))
        )
        catalog = self.root / "registry_proofs.json"
        catalog.write_bytes(
            json_bytes(
                dict(
                    schema_version="registry_representation_requirements_v1",
                    requirements=[
                        dict(
                            identity=document(self.identity),
                            reference=dict(
                                path=str(proof), sha256=canonical_hash(body)
                            ),
                        )
                    ],
                )
            )
        )
        with (
            patch.object(representation, "CATALOG", catalog),
            patch("socket.socket.connect", side_effect=AssertionError("no network")),
        ):
            result = driver.execute(self.config_path, approved=True)
        self.assertEqual(result["status"], "capture_parity_verified_nonpayable")
        self.assertIn(b"\r\n", self.registry_path.read_bytes())
        self.assertNotIn(
            b"\r", (self.attempt / "capture_enabled/registry.json").read_bytes()
        )

    def test_disk_floor_cannot_be_weakened(self):
        self.config["minimum_free_bytes"] = 1
        self.write()
        self.reject()

    def test_seed42_wrapper_is_not_replaced(self):
        old = Path("scripts/guarded_reward_capture.py")
        pinned = json.loads(
            Path(
                "reward_validation/step18_lifecycle_20261113/guarded_seed42.json"
            ).read_text()
        )
        self.assertEqual(digest(old.read_bytes()), pinned["driver_sha256"])

    def test_unknown_seed(self):
        self.config["identity"]["seed"] = 999
        self.write()
        self.reject()

    def test_unauthorized_frozen_seed(self):
        self.config["identity"]["seed"] = 123
        self.write()
        self.reject()

    def test_wrong_run_id(self):
        self.config["identity"]["run_id"] = "other"
        self.write()
        self.reject()

    def test_not_allowlisted(self):
        self.approvals.write_text(
            json.dumps(
                dict(schema_version="guarded_capture_approvals_v5", approvals=[])
            )
        )
        self.reject()

    def test_wrong_manifest(self):
        self.config["manifest_sha256"] = "0" * 64
        self.write()
        self.reject()

    def test_wrong_source_pin(self):
        self.config["source_sha256"]["src/v7_runtime.py"] = "0" * 64
        self.write()
        self.reject()

    def test_wrong_wrapper_pin(self):
        self.config["wrapper_sha256"] = "0" * 64
        self.write()
        self.reject()

    def test_wrong_registry(self):
        self.config["registry_reference"]["sha256"] = "0" * 64
        self.write()
        self.reject()

    def test_wrong_baseline_seed(self):
        self.modify_baseline("run_result.json", lambda d: d["identity"].update(seed=42))
        self.reject()

    def test_missing_baseline(self):
        (self.baseline / "run_result.json").unlink()
        self.reject()

    def test_no_per_round_model_hashes(self):
        self.modify_baseline(
            "run_result.json", lambda d: d.update(round_model_sha256=[])
        )
        self.reject()

    def test_missing_historical_source_provenance(self):
        self.modify_baseline(
            "provenance.json", lambda d: d["source_sha256"].pop("src/client.py")
        )
        self.reject()

    def test_stopping_metadata_unchanged(self):
        self.check()
        manifest = json.loads((self.bundle / "manifest.json").read_text())
        self.assertEqual(
            manifest["stopping"], dict(patience=20, minimum_cycles=10, min_delta=1e-12)
        )

    def test_invalid_budget_reference(self):
        self.config["prospective_reference"]["sha256"] = "0" * 64
        self.write()
        self.reject()

    def test_changed_rate_after_authorization(self):
        data = json.loads(self.auth_path.read_text())
        data["payload"]["rate_units"] = 10001
        self.auth_path.write_text(json.dumps(data))
        self.reject()

    def test_unsafe_output(self):
        self.config["attempt_directory"] = str(self.bundle / "new")
        self.config["diagnostics_directory"] = str(
            self.bundle / "new/handle_diagnostics"
        )
        self.write()
        self.reject()

    def test_preexisting_output(self):
        self.attempt.mkdir()
        self.reject()

    def test_diagnostics_cannot_enter_canonical_evidence(self):
        self.config["diagnostics_directory"] = str(self.attempt / "capture_enabled")
        self.write()
        self.reject()

    def test_execution_disabled_by_checkpoint(self):
        self.enabled = False
        self.write()
        with patch.object(
            driver, "run_offline", side_effect=AssertionError("must not train")
        ):
            with self.assertRaises(RewardValidationError):
                driver.execute(self.config_path, approved=True)
        self.assertFalse(self.attempt.exists())

    def test_acknowledgement_required(self):
        with self.assertRaises(RewardValidationError):
            driver.execute(self.config_path)

    def test_single_synthetic_capture_with_diagnostics_and_parity(self):
        with (
            patch.dict(os.environ, {"V7_PHASE_GATEWAY": ""}),
            patch("socket.socket.connect", side_effect=AssertionError("no network")),
        ):
            result = driver.execute(self.config_path, approved=True)
        self.assertEqual(result["status"], "capture_parity_verified_nonpayable")
        self.assertEqual(result["completed_rounds"], 4)
        self.assertTrue((self.attempt / "handle_diagnostics").is_dir())
        self.assertTrue(
            (
                self.attempt / "capture_enabled/rounds/round_000004/manifest.json"
            ).is_file()
        )
        with self.assertRaises(RewardValidationError):
            driver.execute(self.config_path, approved=True)
        self.assertFalse(list(self.attempt.rglob("*.sqlite3")))

    def test_commit_failure_preserves_stage_without_retry(self):
        calls = 0

        def fail(*args, **kwargs):
            nonlocal calls
            calls += 1
            raise PermissionError("injected commit failure")

        with (
            patch.object(_RoundCapture, "commit", fail),
            patch.dict(os.environ, {"V7_PHASE_GATEWAY": ""}),
        ):
            with self.assertRaises(PermissionError):
                driver.execute(self.config_path, approved=True)
        self.assertEqual(calls, 1)
        self.assertTrue(
            (self.attempt / "capture_enabled/.staging/round_000001").is_dir()
        )
        self.assertFalse(
            (self.attempt / "capture_enabled/rounds/round_000001").exists()
        )
        status = json.loads((self.attempt / "guard_status.json").read_text())
        self.assertEqual(status["status"], "failed_guarded_capture")
        self.assertEqual(status["reward_pipeline"], "not_started")

    def test_arbitrary_module_configuration_rejected(self):
        self.config["module"] = "untrusted.module"
        self.write()
        self.reject()

    def test_historical_baseline_parent_is_protected(self):
        target = self.baseline.parent / "new_capture"
        self.config["attempt_directory"] = str(target)
        self.config["diagnostics_directory"] = str(target / "handle_diagnostics")
        self.write()
        self.reject()

    def test_saved_baseline_predictions_match(self):
        path = self.baseline / "round_predictions.json"
        path.write_bytes(json_bytes(self.training.round_predictions))
        inventory = json.loads(self.inventory.read_text())
        inventory["files"][path.name] = digest(path.read_bytes())
        self.inventory.write_text(json.dumps(inventory))
        self.config["baseline_inventory_reference"] = ref(self.inventory)
        self.write()
        with patch.dict(os.environ, {"V7_PHASE_GATEWAY": ""}):
            result = driver.execute(self.config_path, approved=True)
        self.assertEqual(result["baseline_predictions"], "exact")

    def test_baseline_change_between_commits_stops_without_retry(self):
        original = _RoundCapture.commit
        calls = []

        def tamper(capture, *args):
            calls.append(capture.round_id)
            result = original(capture, *args)
            path = self.baseline / "history.json"
            path.write_bytes(path.read_bytes() + b" ")
            return result

        with (
            patch.object(_RoundCapture, "commit", tamper),
            patch.dict(os.environ, {"V7_PHASE_GATEWAY": ""}),
        ):
            with self.assertRaises(RewardValidationError):
                driver.execute(self.config_path, approved=True)
        self.assertEqual(calls, [1])
        self.assertTrue(
            (
                self.attempt / "capture_enabled/rounds/round_000001/manifest.json"
            ).is_file()
        )
        self.assertFalse(
            (self.attempt / "capture_enabled/rounds/round_000002").exists()
        )


class GuardedCaptureV5Seed777Tests(GuardedCaptureV5Tests):
    SEED = 777


class GuardedCaptureV5Seed1001Tests(GuardedCaptureV5Tests):
    SEED = 1001
