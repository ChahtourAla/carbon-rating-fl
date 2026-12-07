"""Filesystem diagnosis and synthetic training only; never replay research data."""

import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from scripts.diagnose_reward_commit import inventory, probe
from src.rewards.evidence import digest, json_bytes, read_json, validate_round_evidence
from src.rewards.runner import run_offline
from src.rewards.schema import RewardValidationError, TrainingStatus
from tests.test_reward_runner import make_bundle, synthetic_context


class DirectoryCommitTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name)

    def test_absent_destination_atomic_namespace_commit(self):
        result = probe(self.root, "absent_destination")
        self.assertTrue(result["success"])
        self.assertTrue(result["final_manifest_visible"])
        self.assertTrue(result["finalized_copy_matches"])
        self.assertTrue(result["same_device"])

    def test_closed_file_allows_commit(self):
        self.assertTrue(probe(self.root, "closed_file")["success"])

    @unittest.skipUnless(os.name == "nt", "Windows sharing semantics")
    def test_open_python_file_reproduces_winerror5(self):
        result = probe(self.root, "open_python_file")
        self.assertFalse(result["success"])
        self.assertEqual(result["winerror"], 5)
        self.assertTrue(result["source_preserved"])
        self.assertFalse(result["final_manifest_visible"])

    @unittest.skipUnless(os.name == "nt", "Windows sharing semantics")
    def test_explicit_file_lock_reproduces_winerror5(self):
        result = probe(self.root, "locked_file")
        self.assertEqual(result["winerror"], 5)
        self.assertTrue(result["source_preserved"])

    @unittest.skipUnless(os.name == "nt", "Windows sharing semantics")
    def test_directory_handle_blocks_commit(self):
        result = probe(self.root, "locked_directory")
        self.assertFalse(result["success"])
        self.assertTrue(result["source_preserved"])

    @unittest.skipUnless(os.name == "nt", "Windows rejects existing directories")
    def test_existing_empty_destination_rejected(self):
        result = probe(self.root, "empty_destination")
        self.assertFalse(result["success"])
        self.assertEqual(result["winerror"], 183)
        self.assertTrue(result["existing_destination_preserved"])

    def test_existing_nonempty_destination_preserved(self):
        result = probe(self.root, "nonempty_destination")
        self.assertFalse(result["success"])
        self.assertTrue(result["source_preserved"])
        self.assertTrue(result["existing_destination_preserved"])

    def test_conflicting_destination_not_merged(self):
        result = probe(self.root, "conflicting_destination")
        self.assertFalse(result["success"])
        self.assertTrue(result["existing_destination_preserved"])
        self.assertFalse(result["finalized_copy_matches"])

    def test_injected_permission_denied_preserves_stage(self):
        result = probe(self.root, "injected_permission_denied")
        self.assertTrue(result["source_preserved"])
        self.assertFalse(result["final_manifest_visible"])

    def test_identical_second_commit_is_not_duplicate_success(self):
        result = probe(self.root, "absent_destination")
        self.assertEqual(result["second_commit_exception"], "FileNotFoundError")
        self.assertTrue(result["second_commit_preserved_final"])

    def test_owned_fixtures_are_cleaned(self):
        probe(self.root, "injected_permission_denied")
        self.assertEqual(list(self.root.iterdir()), [])

    def test_filesystem_probes_do_not_train_or_use_network(self):
        with (
            patch(
                "socket.socket.connect", side_effect=AssertionError("network forbidden")
            ),
            patch(
                "src.rewards.runner.run_offline",
                side_effect=AssertionError("training forbidden"),
            ),
        ):
            self.assertTrue(probe(self.root, "absent_destination")["success"])


class SyntheticCommitTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name)
        self.identity, self.registry = synthetic_context()

    def train(self, *, early=False, fail_round=None):
        bundle, output = self.root / "bundle", self.root / "captured"
        pin = make_bundle(bundle, rounds=8 if early else 6, early_stop=early)
        if early:
            manifest = read_json((bundle / "manifest.json").read_bytes())
            manifest["stopping"]["minimum_cycles"] = 5
            raw = json_bytes(manifest)
            (bundle / "manifest.json").write_bytes(raw)
            pin = digest(raw)
        rename = os.rename

        def intercept(source, destination):
            if (
                fail_round is not None
                and Path(source).name == f"round_{fail_round:06d}"
            ):
                raise PermissionError(13, "isolated evidence commit failure")
            return rename(source, destination)

        with (
            patch("src.rewards.evidence.os.rename", side_effect=intercept),
            patch(
                "socket.socket.connect", side_effect=AssertionError("network forbidden")
            ),
        ):
            result = run_offline(
                bundle_root=bundle,
                expected_manifest_sha256=pin,
                identity=self.identity,
                registry=self.registry,
                output=output,
            )
        return result, output

    def verify(self, result, output):
        before = inventory(output)
        for round_id, reference in enumerate(result.round_manifests, 1):
            evidence = validate_round_evidence(
                output,
                round_id,
                identity=self.identity,
                expected_run_manifest_sha256=result.run_manifest.sha256,
                expected_round_manifest_sha256=reference.sha256,
            )
            self.assertEqual(evidence.round_id, round_id)
            model = output / f"rounds/round_{round_id:06d}/aggregated_model.json"
            self.assertEqual(
                digest(model.read_bytes()), result.round_model_sha256[round_id - 1]
            )
        self.assertEqual(before, inventory(output))

    def test_six_normal_rounds_reopen_with_matching_hashes(self):
        result, output = self.train()
        self.assertEqual(result.status, TrainingStatus.SUCCESS_FULL)
        self.assertEqual(result.completed_rounds, 6)
        self.verify(result, output)

    def test_early_stop_commits_round_five(self):
        result, output = self.train(early=True)
        self.assertEqual(result.status, TrainingStatus.SUCCESS_EARLY_STOP)
        self.assertEqual(result.completed_rounds, 5)
        self.verify(result, output)

    def test_round_four_denial_does_not_fabricate_terminal_success(self):
        with self.assertRaises(PermissionError):
            self.train(fail_round=4)
        output = self.root / "captured"
        terminal = read_json((output / "terminal.json").read_bytes())
        self.assertEqual(terminal["reason"], "failed")
        self.assertEqual(len(terminal["round_manifests"]), 3)
        self.assertTrue((output / ".staging/round_000004/manifest.json").is_file())
        self.assertFalse((output / "rounds/round_000004").exists())
        self.assertFalse((self.root / "rewards.sqlite3").exists())
        with self.assertRaises(RewardValidationError):
            validate_round_evidence(output, 4, identity=self.identity)

    def test_production_destination_guard_preserves_existing_evidence(self):
        import src.rewards.evidence as evidence_module

        original = evidence_module._RoundCapture.commit
        existing_hashes = {}

        def conflict(capture, *args):
            if capture.round_id == 4:
                destination = capture.store.root / capture.prefix
                destination.mkdir()
                (destination / "manifest.json").write_bytes(b"conflicting fixture")
                existing_hashes.update(inventory(destination))
            return original(capture, *args)

        with patch.object(evidence_module._RoundCapture, "commit", conflict):
            with self.assertRaises(RewardValidationError):
                self.train()
        output = self.root / "captured"
        self.assertEqual(inventory(output / "rounds/round_000004"), existing_hashes)
        self.assertEqual(
            read_json((output / "terminal.json").read_bytes())["reason"], "failed"
        )
