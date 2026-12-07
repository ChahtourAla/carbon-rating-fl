"""Actual synthetic capture lifecycle. No approved research bundle is loaded."""

import json
import os
import tempfile
import unittest
from contextlib import ExitStack
from pathlib import Path
from unittest.mock import patch

import pandas as pd

from scripts.diagnose_reward_commit import inventory
from src.rewards.capture_diagnostics import (
    CaptureDiagnosticsConfig,
    diagnostic_session,
    evidence_file,
)
from src.rewards.evidence import digest, json_bytes, read_json, validate_round_evidence
from src.rewards.runner import run_offline
from src.rewards.schema import RewardValidationError, TrainingStatus
from tests.test_reward_runner import make_bundle, synthetic_context


class LifecycleTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name)
        self.identity, self.registry = synthetic_context()
        self.bundle = self.root / "bundle"
        self.pin = make_bundle(self.bundle, rounds=5)

    def config(self, name="trace"):
        return CaptureDiagnosticsConfig(self.root / name)

    def events(self, name="trace"):
        return [
            json.loads(row)
            for row in (self.root / name / "events.jsonl")
            .read_text(encoding="utf-8")
            .splitlines()
        ]

    def train(self, name="captured", diagnostics=True):
        return run_offline(
            bundle_root=self.bundle,
            expected_manifest_sha256=self.pin,
            identity=self.identity,
            registry=self.registry,
            output=self.root / name,
            diagnostics=self.config() if diagnostics else None,
        )

    def change_bundle(self, *, rounds=5, early=False, large=False):
        manifest = read_json((self.bundle / "manifest.json").read_bytes())
        manifest["resolved_run_config"]["comparison-cycles"] = rounds
        if early:
            manifest["resolved_run_config"]["params"]["eta"] = 0
            manifest["stopping"] = {
                "patience": 1,
                "minimum_cycles": 5,
                "min_delta": 1e-12,
            }
        if large:
            path = self.bundle / "shared_human_validation.csv"
            frame = pd.concat([pd.read_csv(path)] * 100, ignore_index=True)
            frame["project_group_id"] = [
                f"synthetic_validation_{i}" for i in range(len(frame))
            ]
            frame.to_csv(path, index=False)
            manifest["files"][path.name] = digest(path.read_bytes())
        raw = json_bytes(manifest)
        (self.bundle / "manifest.json").write_bytes(raw)
        self.pin = digest(raw)

    def test_disabled_has_no_diagnostics(self):
        result = self.train(diagnostics=False)
        self.assertEqual(result.completed_rounds, 5)
        self.assertFalse((self.root / "trace").exists())

    def test_enabled_and_disabled_canonical_evidence_equal(self):
        first = self.train("disabled", diagnostics=False)
        second = self.train("enabled")
        self.assertEqual(first.round_model_sha256, second.round_model_sha256)
        self.assertEqual(first.round_predictions, second.round_predictions)
        self.assertEqual(first.round_manifests, second.round_manifests)
        left, right = (
            inventory(self.root / "disabled"),
            inventory(self.root / "enabled"),
        )
        # Original strategy timing checkpoints are not canonical capture evidence.
        left = {
            k: v for k, v in left.items() if not k.startswith("training_diagnostics/")
        }
        right = {
            k: v for k, v in right.items() if not k.startswith("training_diagnostics/")
        }
        self.assertEqual(left, right)

    def test_handles_closed_before_every_real_commit(self):
        self.train()
        events = self.events()
        active = set()
        for event in events:
            if event["event"] == "file_open":
                active.add(event["handle_id"])
            elif event["event"] == "file_closed":
                self.assertTrue(event["closed"])
                active.remove(event["handle_id"])
            elif event["event"] == "before_commit":
                self.assertFalse(active)
                self.assertTrue(event["instrumented_handles_closed"])
                self.assertFalse(event["destination_exists"])
        self.assertFalse(active)
        self.assertEqual(len([e for e in events if e["event"] == "before_commit"]), 5)

    def test_nineteen_large_rounds_reopen_with_hashes(self):
        self.change_bundle(rounds=19, large=True)
        result = self.train()
        self.assertEqual(result.completed_rounds, 19)
        output = self.root / "captured"
        for i, ref in enumerate(result.round_manifests, 1):
            evidence = validate_round_evidence(
                output,
                i,
                identity=self.identity,
                expected_run_manifest_sha256=result.run_manifest.sha256,
                expected_round_manifest_sha256=ref.sha256,
            )
            self.assertEqual(evidence.round_id, i)
            self.assertEqual(
                digest(
                    (
                        output / f"rounds/round_{i:06d}/aggregated_model.json"
                    ).read_bytes()
                ),
                result.round_model_sha256[i - 1],
            )
        self.assertGreater(
            (output / "rounds/round_000019/aggregated_model.json").stat().st_size, 70568
        )
        self.assertGreater(
            (output / "rounds/round_000004/validation_predictions.json").stat().st_size,
            31600,
        )
        self.assertEqual(
            len([e for e in self.events() if e["event"] == "commit_succeeded"]), 19
        )

    def test_early_stop_round_five(self):
        self.change_bundle(rounds=9, early=True)
        result = self.train()
        self.assertEqual(result.status, TrainingStatus.SUCCESS_EARLY_STOP)
        self.assertEqual(result.completed_rounds, 5)

    def test_round_four_permission_failure_preserves_stage(self):
        rename = os.rename

        def deny(source, destination):
            if Path(source).name == "round_000004":
                raise PermissionError(13, "injected diagnostic failure")
            return rename(source, destination)

        with patch("src.rewards.evidence.os.rename", side_effect=deny):
            with self.assertRaises(PermissionError):
                self.train()
        failure = [e for e in self.events() if e["event"] == "commit_failed"][0]
        self.assertEqual(failure["round_id"], 4)
        self.assertTrue(failure["stage_exists"])
        self.assertFalse(failure["destination_exists"])
        terminal = read_json((self.root / "captured/terminal.json").read_bytes())
        self.assertEqual(terminal["reason"], "failed")
        self.assertEqual(len(terminal["round_manifests"]), 3)

    @unittest.skipUnless(os.name == "nt", "Windows file sharing")
    def test_actual_commit_with_instrumented_open_handle(self):
        import src.rewards.evidence as module

        original = module._RoundCapture.commit

        def hold(capture, *args):
            if capture.round_id == 4:
                with evidence_file(
                    capture.stage / "starting_model.json", "rb", "deliberate test lock"
                ):
                    return original(capture, *args)
            return original(capture, *args)

        with patch.object(module._RoundCapture, "commit", hold):
            with self.assertRaises(PermissionError) as raised:
                self.train()
        self.assertEqual(raised.exception.winerror, 5)
        failure = [e for e in self.events() if e["event"] == "commit_failed"][0]
        self.assertFalse(failure["instrumented_handles_closed"])
        self.assertEqual(
            failure["known_open_handles"][0]["owner"], "deliberate test lock"
        )
        self.assertFalse(self.events()[-1]["known_open_handles"])

    def test_interrupted_write_closes_handle(self):
        with diagnostic_session(self.config(), self.root / "evidence", self.identity):
            (self.root / "evidence").mkdir()
            with self.assertRaises(InterruptedError):
                with evidence_file(
                    self.root / "evidence/temporary.tmp", "xb", "interrupted fixture"
                ) as stream:
                    stream.write(b"partial synthetic data")
                    raise InterruptedError("injected")
        self.assertTrue(self.events()[-2]["closed"])
        self.assertFalse(self.events()[-1]["known_open_handles"])

    def test_diagnostics_outside_evidence_required(self):
        with self.assertRaises(RewardValidationError):
            run_offline(
                bundle_root=self.bundle,
                expected_manifest_sha256=self.pin,
                identity=self.identity,
                registry=self.registry,
                output=self.root / "output",
                diagnostics=CaptureDiagnosticsConfig(self.root / "output/trace"),
            )

    def test_diagnostics_inside_bundle_rejected(self):
        with self.assertRaises(RewardValidationError):
            run_offline(
                bundle_root=self.bundle,
                expected_manifest_sha256=self.pin,
                identity=self.identity,
                registry=self.registry,
                output=self.root / "output",
                diagnostics=CaptureDiagnosticsConfig(self.bundle / "trace"),
            )

    def test_existing_conflict_untouched(self):
        import src.rewards.evidence as module

        original = module._RoundCapture.commit

        def conflict(capture, *args):
            if capture.round_id == 4:
                dest = capture.store.root / capture.prefix
                dest.mkdir()
                (dest / "manifest.json").write_bytes(b"do not overwrite")
            return original(capture, *args)

        with patch.object(module._RoundCapture, "commit", conflict):
            with self.assertRaises(RewardValidationError):
                self.train()
        self.assertEqual(
            (self.root / "captured/rounds/round_000004/manifest.json").read_bytes(),
            b"do not overwrite",
        )

    def test_diagnostic_events_exclude_file_contents(self):
        self.train()
        raw = (self.root / "trace/events.jsonl").read_text(encoding="utf-8")
        self.assertNotIn("y_encoded", raw)
        self.assertNotIn(str(self.root), raw)
        self.assertNotIn('"raw_model"', raw)

    def test_interrupted_actual_write_preserves_round_four(self):
        replace = os.replace

        def interrupt(source, destination):
            if "round_000004" in Path(destination).parts:
                raise InterruptedError("injected actual write interruption")
            return replace(source, destination)

        with patch("src.rewards.evidence.os.replace", side_effect=interrupt):
            with self.assertRaises(InterruptedError):
                self.train()
        self.assertFalse((self.root / "captured/rounds/round_000004").exists())
        self.assertTrue((self.root / "captured/.staging/round_000004").exists())
        self.assertFalse(self.events()[-1]["known_open_handles"])
        self.assertEqual(
            read_json((self.root / "captured/terminal.json").read_bytes())["reason"],
            "failed",
        )

    @unittest.skipUnless(os.name == "nt", "Windows file sharing")
    def test_uninstrumented_lock_is_explicit_observability_limit(self):
        import src.rewards.evidence as module

        original = module._RoundCapture.commit

        def hold(capture, *args):
            if capture.round_id == 4:
                with (capture.stage / "starting_model.json").open("rb"):
                    return original(capture, *args)
            return original(capture, *args)

        with patch.object(module._RoundCapture, "commit", hold):
            with self.assertRaises(PermissionError):
                self.train()
        failure = [e for e in self.events() if e["event"] == "commit_failed"][0]
        self.assertEqual(failure["winerror"], 5)
        self.assertTrue(failure["instrumented_handles_closed"])
        self.assertFalse(failure["known_open_handles"])

    def test_diagnostic_failure_stops_before_publication(self):
        from src.rewards.capture_diagnostics import _Trace

        emit = _Trace.emit

        def fail(trace, event, **details):
            if event == "before_commit" and details["round_id"] == 4:
                raise OSError("injected diagnostic sink failure")
            return emit(trace, event, **details)

        with patch.object(_Trace, "emit", fail):
            with self.assertRaises(OSError):
                self.train()
        self.assertFalse((self.root / "captured/rounds/round_000004").exists())
        self.assertTrue((self.root / "captured/.staging/round_000004").exists())

    def test_diagnostic_training_is_synthetic_and_offline(self):
        import src.v7_runtime  # noqa: F401
        from src.rewards.runner import _load_bundle

        def only_synthetic(root, pin):
            self.assertEqual(Path(root), self.bundle)
            return _load_bundle(root, pin)

        targets = (
            "src.v7_runtime.server_components",
            "src.server._safe_swarm_distribute",
            "src.server._submit_contract_transaction",
            "src.server._get_or_deploy_swarm",
            "src.server.StableDecentralShapleyValueStrategy.close_round",
            "web3.eth.Eth.send_transaction",
            "web3.eth.Eth.send_raw_transaction",
            "eth_account.Account.sign_transaction",
            "socket.socket.connect",
            "urllib.request.urlopen",
        )
        with ExitStack() as stack:
            mocks = [
                stack.enter_context(patch(name, side_effect=AssertionError(name)))
                for name in targets
            ]
            stack.enter_context(
                patch("src.rewards.runner._load_bundle", side_effect=only_synthetic)
            )
            self.train()
            for mock in mocks:
                mock.assert_not_called()


class GuardedCaptureTests(unittest.TestCase):
    def setUp(self):
        from src.rewards.evidence import runtime_provenance

        self.fixture = LifecycleTests()
        self.fixture.setUp()
        self.addCleanup(self.fixture.doCleanups)
        f = self.fixture
        old = f.root / "old_attempt/capture_disabled"
        self.baseline = run_offline(
            bundle_root=f.bundle,
            expected_manifest_sha256=f.pin,
            identity=f.identity,
            registry=f.registry,
            output=old,
            capture_evidence=False,
        )
        files = {
            p.relative_to(old.parent).as_posix(): digest(p.read_bytes())
            for p in old.rglob("*")
            if p.is_file()
        }
        inventory_file = old.parent / "inventory.json"
        inventory_file.write_bytes(json_bytes({"files": files}))
        self.config = {
            "schema_version": "guarded_seed42_capture_v1",
            "bundle_root": str(f.bundle),
            "manifest_sha256": f.pin,
            "baseline_root": str(old),
            "baseline_inventory": str(inventory_file),
            "baseline_inventory_sha256": digest(inventory_file.read_bytes()),
            "attempt_directory": str(f.root / "new_attempt"),
            "experiment_id": "synthetic_guarded",
            "run_id": "new_attempt_02",
            "minimum_free_bytes": 1,
            "source_sha256": runtime_provenance()["source_sha256"],
            "driver_sha256": digest(
                Path("scripts/guarded_reward_capture.py").read_bytes()
            ),
        }
        self.path = f.root / "guarded.json"
        self.path.write_bytes(json_bytes(self.config))

    def test_preflight_does_not_train(self):
        from scripts.guarded_reward_capture import preflight

        with patch(
            "scripts.guarded_reward_capture.run_offline",
            side_effect=AssertionError("no training"),
        ):
            preflight(self.path)
        self.assertFalse((self.fixture.root / "new_attempt").exists())

    def test_explicit_execution_acknowledgement_required(self):
        from scripts.guarded_reward_capture import execute

        with self.assertRaises(RewardValidationError):
            execute(self.path)

    def test_actual_synthetic_guarded_capture_reuses_baseline(self):
        from scripts.guarded_reward_capture import execute

        status = execute(self.path, approved=True)
        self.assertEqual(status["executed_rounds"], self.baseline.completed_rounds)
        self.assertTrue(status["nonpayable"])
        self.assertEqual(status["reward_pipeline"], "not_started")
        events = self.fixture.root / "new_attempt/handle_diagnostics/events.jsonl"
        self.assertTrue(events.is_file())
        self.assertFalse((self.fixture.root / "new_attempt/rewards.sqlite3").exists())

    def test_reused_identity_rejected(self):
        from scripts.guarded_reward_capture import preflight

        self.config["run_id"] = self.fixture.identity.run_id
        self.path.write_bytes(json_bytes(self.config))
        with self.assertRaises(RewardValidationError):
            preflight(self.path)

    def test_source_pin_change_rejected(self):
        from scripts.guarded_reward_capture import preflight

        self.config["source_sha256"]["src/rewards/evidence.py"] = "0" * 64
        self.path.write_bytes(json_bytes(self.config))
        with self.assertRaises(RewardValidationError):
            preflight(self.path)

    def test_wrong_baseline_pin_rejected(self):
        from scripts.guarded_reward_capture import preflight

        self.config["baseline_inventory_sha256"] = "0" * 64
        self.path.write_bytes(json_bytes(self.config))
        with self.assertRaises(RewardValidationError):
            preflight(self.path)
