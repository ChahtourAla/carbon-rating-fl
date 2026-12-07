"""Real Flower 1.25 DiskFfs race reproduction, without training or blockchain."""
import hashlib
import io
import tempfile
import threading
import unittest
import zipfile
from pathlib import Path
from unittest.mock import patch

from flwr.supercore.ffs.disk_ffs import DiskFfs


class FlowerCacheTests(unittest.TestCase):
    def test_shared_store_exposes_truncation_but_separate_agency_does_not(self):
        archive = io.BytesIO()
        with zipfile.ZipFile(archive, "w") as z:
            z.writestr("example.txt", "valid package payload")
        payload = archive.getvalue()
        key = hashlib.sha256(payload).hexdigest()
        with tempfile.TemporaryDirectory() as tmp:
            shared = DiskFfs(str(Path(tmp) / "shared"))
            isolated = DiskFfs(str(Path(tmp) / "agency1"))
            shared.put(payload, {})
            isolated.put(payload, {})
            truncated, release = threading.Event(), threading.Event()
            original = Path.write_bytes
            failures = []

            def paused_write(path, data):
                if path == shared.base_dir / key:
                    with path.open("wb") as f:
                        truncated.set()
                        if not release.wait(5):
                            raise TimeoutError("Test writer was not released")
                        return f.write(data)
                return original(path, data)

            def writer():
                try:
                    shared.put(payload, {})
                except Exception as exc:
                    failures.append(exc)

            with patch.object(Path, "write_bytes", paused_write):
                thread = threading.Thread(target=writer)
                thread.start()
                try:
                    self.assertTrue(truncated.wait(5))
                    broken, _ = shared.get(key)
                    self.assertEqual(broken, b"")
                    with self.assertRaises(zipfile.BadZipFile):
                        zipfile.ZipFile(io.BytesIO(broken))
                    intact, _ = isolated.get(key)
                    self.assertEqual(hashlib.sha256(intact).hexdigest(), key)
                    with zipfile.ZipFile(io.BytesIO(intact)) as z:
                        self.assertIsNone(z.testzip())
                finally:
                    release.set()
                    thread.join(5)
            self.assertFalse(thread.is_alive())
            self.assertEqual(failures, [])
            self.assertEqual(shared.get(key)[0], payload)

    def test_launcher_assigns_paired_agency_homes_and_records_revision(self):
        launcher = (Path(__file__).resolve().parents[1] / "scripts/native-services.ps1").read_text()
        self.assertIn("'^(node|client)([0-2])$'", launcher)
        self.assertIn('".f/$CacheOwner"', launcher)
        self.assertIn("transport_revision = 'isolated-short-cache-v2'", launcher)
