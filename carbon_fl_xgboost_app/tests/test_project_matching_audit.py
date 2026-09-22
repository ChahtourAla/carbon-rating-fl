from __future__ import annotations

import sys
import tempfile
import unittest
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT / "Full_process"))

from project_matching_audit import build_matching_audit, write_matching_audit


class ProjectMatchingAuditTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.report = build_matching_audit(REPO_ROOT)

    def test_audit_reconciles_current_matcher(self) -> None:
        summary = self.report["summary"]
        self.assertEqual(summary["input_rows"], sum(int(size) * count for size, count in self.report["group_size_distribution"].items()))
        self.assertEqual(summary["final_groups"], sum(self.report["group_size_distribution"].values()))
        self.assertEqual(summary["final_groups"], len(self.report["groups"]))

    def test_all_required_match_types_are_reported(self) -> None:
        methods = {edge["method"] for edge in self.report["edges"]}
        self.assertEqual(methods, {"exact_project_key", "canonical_registry_project_id", "name_country_fallback"})

    def test_transitive_and_possible_false_match_flags_have_examples(self) -> None:
        self.assertGreater(self.report["summary"]["transitive_groups"], 0)
        self.assertGreater(self.report["summary"]["possible_false_match_flags"], 0)
        self.assertTrue(any(issue["issue_type"] == "name_country_conflicting_canonical_ids" for issue in self.report["issues"]))

    def test_outputs_are_deterministic(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            first = write_matching_audit(self.report, Path(temp_dir) / "first")
            second = write_matching_audit(self.report, Path(temp_dir) / "second")
            for kind in first:
                self.assertEqual(first[kind].read_bytes(), second[kind].read_bytes())

    def test_existing_directory_is_not_overwritten(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            output = Path(temp_dir) / "existing"
            output.mkdir()
            with self.assertRaises(FileExistsError):
                write_matching_audit(self.report, output)


if __name__ == "__main__":
    unittest.main()
