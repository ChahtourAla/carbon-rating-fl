"""Exercise actual long-path writes/reads, without changing logical references."""

import os
import shutil
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from src.rewards.evidence import (
    _write_new,
    _write_state,
    digest,
    read_json,
    read_reference,
)
from src.rewards.local_filesystem import native_path


class LongEvidencePathTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        owner = Path(self.temp.name).resolve()
        first = owner / ("p" * 100)
        self.root = first / ("q" * max(10, 238 - len(str(first)) - 1))
        native_path(self.root).mkdir(parents=True)

        def cleanup():
            target = self.root.resolve()
            self.assertTrue(target.is_relative_to(owner) and target != owner)
            # Recursive APIs also need the prefix on their short root, since they
            # append longer child names internally.
            recursive = Path("\\\\?\\" + str(target)) if os.name == "nt" else target
            shutil.rmtree(recursive)

        self.addCleanup(cleanup)

    def test_hash_named_artifact_roundtrip_over_260(self):
        name = "coalition_models/" + "a" * 64 + ".json"
        raw = b'{"synthetic":true}\n'
        self.assertGreater(len(str(self.root / name)), 260)
        reference = _write_new(self.root, name, raw)
        self.assertEqual(reference.path, name)
        self.assertNotIn("\\\\?\\", reference.path)
        self.assertEqual(reference.sha256, digest(raw))
        self.assertEqual(read_reference(self.root, reference), raw)

    def test_existing_long_artifact_not_overwritten(self):
        name = "b" * 64 + ".json"
        reference = _write_new(self.root, name, b"original")
        with self.assertRaises(ValueError):
            _write_new(self.root, name, b"replacement")
        self.assertEqual(read_reference(self.root, reference), b"original")

    def test_inventory_includes_long_hash_named_artifact(self):
        from scripts.reward_workflow_v1 import inventory

        name = "coalition_models/" + "f" * 64 + ".json"
        ref = _write_new(self.root, name, b"inventory")
        self.assertEqual(inventory(self.root), {name: ref.sha256})

    def test_state_atomic_replace_supports_long_paths(self):
        name = "c" * 64 + ".json"
        _write_state(self.root, name, dict(status="first"))
        _write_state(self.root, name, dict(status="second"))
        self.assertEqual(
            read_json(native_path(self.root / name).read_bytes()), dict(status="second")
        )

    def test_permission_failure_preserves_temporary_file(self):
        name = "d" * 64 + ".json"
        with patch(
            "src.rewards.evidence.os.replace",
            side_effect=PermissionError("synthetic refusal"),
        ) as operation:
            with self.assertRaises(PermissionError):
                _write_new(self.root, name, b"staged")
        self.assertEqual(operation.call_count, 1)
        self.assertFalse(native_path(self.root / name).exists())
        files = list(native_path(self.root).glob(".w_*.tmp"))
        self.assertEqual(len(files), 1)
        self.assertEqual(files[0].read_bytes(), b"staged")

    def test_traversal_still_rejected(self):
        with self.assertRaises(ValueError):
            _write_new(self.root, "../escape.json", b"invalid")

    def test_native_spelling_not_added_to_short_paths(self):
        file = Path(self.temp.name) / "short.json"
        self.assertEqual(native_path(file), file)

    def test_platform_mapping(self):
        value = native_path(self.root / ("e" * 64 + ".json"))
        if os.name == "nt":
            self.assertTrue(str(value).startswith("\\\\?\\"))
        else:
            self.assertEqual(value, self.root / ("e" * 64 + ".json"))


if __name__ == "__main__":
    unittest.main()
