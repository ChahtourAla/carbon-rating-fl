from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

from carbon_fl_xgboost.dataset_manifest import ManifestError, VerificationError, build_manifest, sha256_file, verify_manifest, write_manifest


def catalog_entry(relative_path: str = "input.csv") -> dict:
    return {"dataset_name": "test_data", "agency_source": "Test agency", "relative_path": relative_path, "artifact_class": "raw", "target_rating_fields": ["rating"], "source_url": None, "collection_note": "Test fixture; source metadata unknown.", "collection_date": None, "used_by": ["test"]}


class DatasetManifestTests(unittest.TestCase):
    def setUp(self) -> None:
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name)

    def tearDown(self) -> None:
        self.temp.cleanup()

    def write_catalog(self, entry: dict | None = None) -> Path:
        path = self.root / "catalog.json"
        path.write_text(json.dumps({"catalog_version": "test", "datasets": [entry or catalog_entry()]}), encoding="utf-8")
        return path

    def test_hash_is_stable(self) -> None:
        path = self.root / "bytes.bin"
        path.write_bytes(b"stable-content\n")
        self.assertEqual(sha256_file(path), sha256_file(path))
        self.assertEqual(len(sha256_file(path)), 64)

    def test_missing_input_fails(self) -> None:
        with self.assertRaises(FileNotFoundError):
            build_manifest(self.root, self.write_catalog())

    def test_changed_input_fails_verification(self) -> None:
        input_path = self.root / "input.csv"
        input_path.write_text("rating,value\nTier 1,10\n", encoding="utf-8")
        saved, _ = write_manifest(build_manifest(self.root, self.write_catalog()), self.root / "metadata" / "v1")
        input_path.write_text("rating,value\nTier 1,99\n", encoding="utf-8")
        with self.assertRaises(VerificationError):
            verify_manifest(self.root, saved)

    def test_malformed_catalog_entry_fails(self) -> None:
        entry = catalog_entry()
        del entry["agency_source"]
        with self.assertRaises(ManifestError):
            build_manifest(self.root, self.write_catalog(entry))

    def test_malformed_saved_manifest_fails(self) -> None:
        path = self.root / "manifest.json"
        entry = catalog_entry()
        entry.update({"file_size_bytes": 1, "sha256": "bad", "row_count": 1, "column_count": 1, "column_names": [], "columns": []})
        path.write_text(json.dumps({"datasets": [entry]}), encoding="utf-8")
        with self.assertRaises(ManifestError):
            verify_manifest(self.root, path)

    def test_existing_manifest_directory_is_not_overwritten(self) -> None:
        output = self.root / "metadata" / "v1"
        output.mkdir(parents=True)
        with self.assertRaises(FileExistsError):
            write_manifest({"datasets": []}, output)


if __name__ == "__main__":
    unittest.main()
