from __future__ import annotations

import json
import os
import tempfile
import unittest
from datetime import datetime, timezone
from pathlib import Path
from unittest.mock import patch

from carbon_fl_xgboost.output_layout import (
    RUN_DIR_ENV,
    configured_run_directory,
    require_absent,
    reserve_run_directory,
    safe_experiment_id,
)


class OutputLayoutTests(unittest.TestCase):
    def test_safe_experiment_id(self) -> None:
        self.assertEqual(safe_experiment_id("Agency / Human Only"), "agency-human-only")
        self.assertEqual(safe_experiment_id("***"), "run")

    def test_reserve_run_directory_is_versioned_and_records_provenance(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            project_root = root / "app"
            project_root.mkdir()
            created = datetime(2026, 9, 18, 12, 30, tzinfo=timezone.utc)
            run_dir = reserve_run_directory(
                project_root,
                "Agency Human Only",
                repo_root=root,
                now=created,
                unique_suffix="abc123",
            )

            self.assertEqual(run_dir.parent, project_root / "artifacts" / "runs")
            self.assertEqual(run_dir.name, "20260918T123000Z__agency-human-only__no-git__abc123")
            payload = json.loads((run_dir / "provenance.json").read_text(encoding="utf-8"))
            self.assertEqual(payload["experiment_id"], "agency-human-only")
            self.assertIsNone(payload["git_commit"])
            self.assertIsNone(payload["git_dirty"])

    def test_requested_nonempty_directory_is_rejected(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            requested = root / "existing"
            requested.mkdir()
            (requested / "old-result.json").write_text("{}", encoding="utf-8")
            with self.assertRaisesRegex(FileExistsError, "non-empty"):
                reserve_run_directory(root, requested_path=requested, repo_root=root)

    def test_require_absent_rejects_existing_result(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            result = Path(temp_dir) / "metrics.json"
            result.write_text("{}", encoding="utf-8")
            with self.assertRaisesRegex(FileExistsError, "overwrite"):
                require_absent(result)

    def test_configured_directory_must_have_provenance(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            run_dir = root / "unreserved"
            run_dir.mkdir()
            with patch.dict(os.environ, {RUN_DIR_ENV: str(run_dir)}):
                with self.assertRaisesRegex(FileNotFoundError, "reserved"):
                    configured_run_directory(root)


if __name__ == "__main__":
    unittest.main()
