from __future__ import annotations

import os
import shutil
import tempfile
import unittest
from dataclasses import replace
from pathlib import Path
from unittest.mock import patch

import numpy as np
import xgboost as xgb

from src.rewards import evidence as module
from src.rewards.evidence import (
    EvidenceStore,
    ObservedUpdate,
    digest,
    json_bytes,
    model_metadata,
    read_json,
    read_reference,
    safe_path,
    validate_round_evidence,
)
from src.rewards.runner import run_offline
from src.rewards.schema import ArtifactReference, RewardValidationError
from src.v7_bundle import Bundle
from tests.test_reward_runner import make_bundle, synthetic_context


class RewardEvidenceTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.fixture = tempfile.TemporaryDirectory()
        root = Path(cls.fixture.name)
        cls.bundle = root / "inputs"
        cls.expected = make_bundle(cls.bundle, rounds=2)
        cls.identity, cls.registry = synthetic_context()
        cls.original = root / "original"
        with patch.dict(os.environ, {"V7_PHASE_GATEWAY": ""}):
            cls.result = run_offline(
                bundle_root=cls.bundle,
                expected_manifest_sha256=cls.expected,
                identity=cls.identity,
                registry=cls.registry,
                output=cls.original,
            )
        cls.matrix = Bundle(cls.bundle, cls.expected).validation()

    @classmethod
    def tearDownClass(cls):
        cls.fixture.cleanup()

    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.base = Path(self.temporary.name)
        self.root = self.base / "run"
        shutil.copytree(self.original, self.root)
        self.round = self.root / "rounds/round_000001"

    def manifest(self, round_id=1):
        return read_json(
            (self.root / f"rounds/round_{round_id:06d}/manifest.json").read_bytes()
        )

    def write_manifest(self, manifest, round_id=1):
        (self.root / f"rounds/round_{round_id:06d}/manifest.json").write_bytes(
            json_bytes(manifest)
        )

    def validate(self, round_id=1, **changes):
        arguments = {
            "identity": self.identity,
            "expected_run_manifest_sha256": self.result.run_manifest.sha256,
            "validation_matrix": self.matrix,
            "bundle_root": self.bundle,
        }
        arguments.update(changes)
        return validate_round_evidence(self.root, round_id, **arguments)

    def store(self):
        def common(name):
            return read_json((self.original / name).read_bytes())

        return EvidenceStore(
            self.base / "new_store",
            identity=self.identity,
            registry=self.registry,
            configuration=common("configuration.json"),
            input_references=common("input_references.json"),
            provenance=common("provenance.json"),
        )

    def observed(self):
        return tuple(
            ObservedUpdate(
                agency,
                partition,
                (self.round / f"updates/{partition}_{agency}.json").read_bytes(),
                (self.round / f"updates/{partition}_{agency}.payload").read_bytes(),
                24,
            )
            for partition, agency in enumerate(("calyx", "bezero", "sylvera"))
        )

    def commit(self, capture):
        return capture.commit(
            (self.round / "aggregated_model.json").read_bytes(),
            read_json((self.round / "validation.json").read_bytes()),
            read_json((self.round / "validation_predictions.json").read_bytes()),
            self.matrix,
        )

    def test_committed_round_contains_complete_models_and_reference_bindings(self):
        saved = self.validate()
        self.assertTrue(saved.completed)
        self.assertIsNone(saved.starting_model)
        self.assertEqual(len(saved.updates), 3)
        self.assertEqual(
            saved.completion_reference.sha256, self.result.round_manifests[0].sha256
        )
        second = self.validate(2)
        self.assertEqual(second.starting_model.sha256, saved.resulting_model.sha256)

    def test_nested_reward_sources_versions_and_input_references_are_recorded(self):
        provenance = read_json((self.root / "provenance.json").read_bytes())
        for name in (
            "src/rewards/runner.py",
            "src/rewards/evidence.py",
            "src/rewards/registry.py",
            "src/client.py",
            "src/v7_runtime.py",
        ):
            self.assertIn(name, provenance["source_sha256"])
        self.assertEqual(provenance["versions"]["xgboost"], "3.1.3")
        inputs = read_json((self.root / "input_references.json").read_bytes())
        self.assertEqual(inputs["bundle_manifest"]["sha256"], self.expected)
        self.assertEqual(inputs["preprocessor"]["path"], "preprocessor.joblib")

    def test_exact_bytes_load_with_identical_predictions_and_tree_structure(self):
        raw = (self.round / "aggregated_model.json").read_bytes()
        loaded = xgb.Booster()
        loaded.load_model(bytearray(raw))
        predictions = read_json(
            (self.round / "validation_predictions.json").read_bytes()
        )
        self.assertTrue(
            np.array_equal(
                loaded.predict(self.matrix).astype(float), np.asarray(predictions)
            )
        )
        self.assertEqual(loaded.num_boosted_rounds(), 3)
        self.assertEqual(model_metadata(raw)["tree_info"], [0, 1, 2] * 3)
        self.assertEqual(
            (self.original / "rounds/round_000001/aggregated_model.json").read_bytes(),
            raw,
        )

    def test_modified_update_content_is_detected(self):
        path = self.round / "updates/0_calyx.json"
        path.write_bytes(path.read_bytes() + b"\n")
        with self.assertRaises(RewardValidationError):
            self.validate()

    def test_incorrect_hash_is_detected(self):
        manifest = self.manifest()
        manifest["updates"][0]["update_model"]["sha256"] = "0" * 64
        self.write_manifest(manifest)
        with self.assertRaises(RewardValidationError):
            self.validate()

    def test_missing_model_update_or_manifest_is_detected(self):
        for relative in (
            "aggregated_model.json",
            "updates/2_sylvera.json",
            "manifest.json",
        ):
            with self.subTest(relative=relative):
                path = self.round / relative
                raw = path.read_bytes()
                path.unlink()
                try:
                    with self.assertRaises(RewardValidationError):
                        self.validate()
                finally:
                    path.write_bytes(raw)

    def test_missing_and_duplicate_update_entries_are_detected(self):
        original = self.manifest()
        for updates in (original["updates"][:2], [original["updates"][0]] * 3):
            with self.subTest(count=len(updates)):
                manifest = self.manifest()
                manifest["updates"] = updates
                self.write_manifest(manifest)
                with self.assertRaises(RewardValidationError):
                    self.validate()
                self.write_manifest(original)

    def test_wrong_agency_partition_and_order_are_detected(self):
        original = self.manifest()
        for field, value in (
            ("agency_id", "unknown"),
            ("partition_id", 1),
            ("partition_id", False),
        ):
            with self.subTest(field=field, value=value):
                manifest = read_json(json_bytes(original))
                manifest["updates"][0][field] = value
                self.write_manifest(manifest)
                with self.assertRaises(RewardValidationError):
                    self.validate()
        manifest = read_json(json_bytes(original))
        manifest["agency_order"] = ["sylvera", "bezero", "calyx"]
        self.write_manifest(manifest)
        with self.assertRaises(RewardValidationError):
            self.validate()

    def test_wrong_run_round_and_snapshot_are_detected(self):
        original = self.manifest()
        for field, value in (
            ("round_id", 2),
            ("round_id", True),
            ("evidence_snapshot_id", "other"),
        ):
            with self.subTest(field=field):
                manifest = read_json(json_bytes(original))
                manifest[field] = value
                self.write_manifest(manifest)
                with self.assertRaises(RewardValidationError):
                    self.validate()
        self.write_manifest(original)
        with self.assertRaises(RewardValidationError):
            self.validate(identity=replace(self.identity, run_id="another"))
        manifest = self.manifest()
        manifest["updates"][0]["round_id"] = 2
        self.write_manifest(manifest)
        with self.assertRaises(RewardValidationError):
            self.validate()

    def test_unsafe_and_cross_round_references_are_detected(self):
        original = self.manifest()
        for value in (
            "../outside.json",
            "/outside.json",
            "C:/outside.json",
            "rounds/round_000002/updates/0_calyx.json",
        ):
            with self.subTest(value=value):
                manifest = read_json(json_bytes(original))
                manifest["updates"][0]["update_model"]["path"] = value
                self.write_manifest(manifest)
                with self.assertRaises(RewardValidationError):
                    self.validate()

    def test_normalized_paths_and_link_checks_are_enforced(self):
        for path in ("a/../b", "a//b", "a\\b", "file.json:stream", "."):
            with self.subTest(path=path), self.assertRaises(RewardValidationError):
                safe_path(self.root, path)
        original = Path.is_symlink
        target = self.round / "updates/0_calyx.json"
        with (
            patch.object(Path, "is_symlink", lambda p: p == target or original(p)),
            self.assertRaises(RewardValidationError),
        ):
            self.validate()

    def test_incomplete_manifest_never_counts_as_complete(self):
        manifest = self.manifest()
        manifest["status"] = "incomplete"
        self.write_manifest(manifest)
        with self.assertRaises(RewardValidationError):
            self.validate()

    def test_staging_files_are_not_visible_as_committed_rounds(self):
        store = self.store()
        capture = store.begin_round(1, None)
        capture.observe(self.observed()[0])
        self.assertTrue(
            (store.root / ".staging/round_000001/updates/0_calyx.json").exists()
        )
        with self.assertRaises(RewardValidationError):
            validate_round_evidence(store.root, 1, identity=self.identity)

    def test_identical_observation_retry_reuses_one_update_slot(self):
        store = self.store()
        capture = store.begin_round(1, None)
        updates = self.observed()
        for update in updates:
            capture.observe(update)
            capture.observe(update)
        self.assertEqual(len(capture.updates), 3)
        result = self.commit(capture)
        self.assertEqual(result.path, "rounds/round_000001/manifest.json")
        self.assertTrue(
            validate_round_evidence(
                store.root, 1, identity=self.identity, validation_matrix=self.matrix
            ).completed
        )

    def test_conflicting_observations_and_missing_observations_cannot_commit(self):
        store = self.store()
        capture = store.begin_round(1, None)
        first = self.observed()[0]
        capture.observe(first)
        with self.assertRaises(RewardValidationError):
            capture.observe(replace(first, num_examples=25))
        with self.assertRaises(RewardValidationError):
            self.commit(capture)
        self.assertFalse((store.root / "rounds/round_000001").exists())

    def test_write_damage_is_caught_before_round_publication(self):
        store = self.store()
        capture = store.begin_round(1, None)
        for update in self.observed():
            capture.observe(update)
        original = module._write_new

        def damage(root, relative, raw):
            ref = original(root, relative, raw)
            if relative == "aggregated_model.json":
                (root / relative).write_bytes(raw + b"\n")
            return ref

        with (
            patch.object(module, "_write_new", damage),
            self.assertRaises(RewardValidationError),
        ):
            self.commit(capture)
        self.assertFalse((store.root / "rounds/round_000001").exists())

    def test_failed_directory_publication_does_not_publish_completion(self):
        store = self.store()
        capture = store.begin_round(1, None)
        for update in self.observed():
            capture.observe(update)
        with (
            patch.object(
                module.os, "rename", side_effect=OSError("synthetic rename failure")
            ),
            self.assertRaises(OSError),
        ):
            self.commit(capture)
        self.assertFalse((store.root / "rounds/round_000001").exists())
        self.assertEqual(store.completed, [])
        with self.assertRaises(RewardValidationError):
            validate_round_evidence(store.root, 1, identity=self.identity)

    def test_inconsistent_model_metadata_and_unsupported_formats_are_rejected(self):
        raw = (self.round / "updates/0_calyx.json").read_bytes()
        for change in (
            "version",
            "class_group",
            "tree_count",
            "objective",
            "nonfinite",
        ):
            data = read_json(raw)
            if change == "version":
                data["version"] = [9, 9, 9]
            elif change == "class_group":
                data["learner"]["gradient_booster"]["model"]["tree_info"] = [0, 0, 2]
            elif change == "tree_count":
                data["learner"]["gradient_booster"]["model"]["gbtree_model_param"][
                    "num_trees"
                ] = "99"
            elif change == "objective":
                data["learner"]["objective"]["name"] = "reg:squarederror"
            else:
                with self.assertRaises(RewardValidationError):
                    model_metadata(b'{"number": 1e9999}')
                continue
            with self.subTest(change=change), self.assertRaises(RewardValidationError):
                model_metadata(json_bytes(data))
        manifest = self.manifest()
        manifest["updates"][0]["metadata"]["num_trees"] = 6
        self.write_manifest(manifest)
        with self.assertRaises(RewardValidationError):
            self.validate()

    def test_wrong_aggregated_model_is_rejected_even_after_rehashing(self):
        raw = (self.round / "updates/0_calyx.json").read_bytes()
        (self.round / "aggregated_model.json").write_bytes(raw)
        manifest = self.manifest()
        manifest["aggregated_model"]["sha256"] = digest(raw)
        self.write_manifest(manifest)
        with self.assertRaises(RewardValidationError):
            self.validate()

    def test_changed_predictions_are_checked_against_the_saved_model(self):
        values = read_json((self.round / "validation_predictions.json").read_bytes())
        values[0] = [0.90, 0.05, 0.05]
        raw = json_bytes(values)
        (self.round / "validation_predictions.json").write_bytes(raw)
        manifest = self.manifest()
        manifest["validation_predictions"]["sha256"] = digest(raw)
        self.write_manifest(manifest)
        with self.assertRaises(RewardValidationError):
            self.validate()

    def test_acceptance_identity_evidence_is_checked_even_after_rehashing(self):
        path = self.round / "updates/0_calyx_identity.json"
        data = read_json(path.read_bytes())
        data["identity_kind"] = "externally_verified"
        raw = json_bytes(data)
        path.write_bytes(raw)
        manifest = self.manifest()
        manifest["updates"][0]["identity_evidence"]["sha256"] = digest(raw)
        self.write_manifest(manifest)
        with self.assertRaises(RewardValidationError):
            self.validate()

    def test_supplied_manifest_pins_detect_rewritten_manifests(self):
        manifest = self.manifest()
        manifest["extra"] = "changed"
        self.write_manifest(manifest)
        with self.assertRaises(RewardValidationError):
            self.validate(
                expected_round_manifest_sha256=self.result.round_manifests[0].sha256
            )
        with self.assertRaises(RewardValidationError):
            self.validate(expected_run_manifest_sha256="0" * 64)

    def test_common_metadata_and_original_input_changes_are_detected(self):
        path = self.root / "configuration.json"
        original = path.read_bytes()
        path.write_bytes(original + b"\n")
        with self.assertRaises(RewardValidationError):
            self.validate()
        path.write_bytes(original)
        inputs = self.base / "changed_inputs"
        shutil.copytree(self.bundle, inputs)
        validation = inputs / "shared_human_validation.csv"
        validation.write_bytes(validation.read_bytes() + b"\n")
        with self.assertRaises(RewardValidationError):
            self.validate(bundle_root=inputs)

    def test_later_round_requires_actual_previous_global_model(self):
        manifest = self.manifest(2)
        manifest["starting_model"] = None
        self.write_manifest(manifest, 2)
        with self.assertRaises(RewardValidationError):
            self.validate(2)
        store = self.store()
        with self.assertRaises(RewardValidationError):
            store.begin_round(1, (self.round / "aggregated_model.json").read_bytes())

    def test_commit_preserves_all_supplied_model_bytes(self):
        store = self.store()
        updates = self.observed()
        original = tuple(u.raw_model for u in updates)
        capture = store.begin_round(1, None)
        for update in updates:
            capture.observe(update)
        self.commit(capture)
        self.assertEqual(tuple(u.raw_model for u in updates), original)
        for update in updates:
            saved = (
                store.root
                / f"rounds/round_000001/updates/{update.partition_id}_{update.agency_id}.json"
            )
            self.assertEqual(saved.read_bytes(), update.raw_model)

    def test_artifact_reader_rejects_missing_files_and_bad_hashes(self):
        with self.assertRaises(RewardValidationError):
            read_reference(self.root, ArtifactReference("missing.json", "0" * 64))
        with self.assertRaises(RewardValidationError):
            read_reference(self.root, ArtifactReference("registry.json", "0" * 64))


if __name__ == "__main__":
    unittest.main()
