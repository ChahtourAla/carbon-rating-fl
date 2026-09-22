from __future__ import annotations

import json
import sys
import tempfile
import unittest
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT / "Full_process"))

from label_mapping_report import build_label_mapping_report, write_label_mapping_report


class LabelMappingReportTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.report = build_label_mapping_report(repo_root=REPO_ROOT)

    def test_real_counts_reconcile(self) -> None:
        expected = {
            "calyx": (1027, 1007, 20, 0, {"Tier 1": 119, "Tier 2": 386, "Tier 3": 502}),
            "bezero": (629, 629, 0, 0, {"Tier 1": 73, "Tier 2": 409, "Tier 3": 147}),
            "sylvera": (3412, 3168, 244, 0, {"Tier 1": 52, "Tier 2": 2012, "Tier 3": 1104}),
        }
        for agency, (raw, retained, excluded, unmapped, tiers) in expected.items():
            summary = self.report["agency_summaries"][agency]
            self.assertEqual((summary["raw_rows"], summary["retained_rows"], summary["excluded_rows"], summary["unmapped_rows"], summary["harmonized_tier_counts"]), (raw, retained, excluded, unmapped, tiers))

    def test_every_configured_mapping_is_reported_including_zero_counts(self) -> None:
        rows = self.report["mapping_rows"]
        self.assertTrue(all(row["configured"] for row in rows))
        self.assertTrue(any(row["count"] == 0 for row in rows))

    def test_sylvera_fallback_counts_are_selected_from_range_min(self) -> None:
        fallback = [row for row in self.report["mapping_rows"] if row["agency_id"] == "sylvera" and row["source_rating_field"] == "latest_rating_range_min" and row["status"] == "retained"]
        self.assertEqual(sum(row["count"] for row in fallback), 2494)

    def test_outputs_are_deterministic(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            first = write_label_mapping_report(self.report, Path(temp_dir) / "first")
            second = write_label_mapping_report(build_label_mapping_report(repo_root=REPO_ROOT), Path(temp_dir) / "second")
            for kind in first:
                self.assertEqual(first[kind].read_bytes(), second[kind].read_bytes())

    def test_existing_report_directory_is_not_overwritten(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            output = Path(temp_dir) / "existing"
            output.mkdir()
            with self.assertRaises(FileExistsError):
                write_label_mapping_report(self.report, output)

    def test_unmapped_rows_are_counted_and_exposed(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            config = json.loads((REPO_ROOT / "configs" / "label_harmonization_v1.json").read_text(encoding="utf-8"))
            mapping_path = root / "mapping.json"
            mapping_path.write_text(json.dumps(config), encoding="utf-8")
            pd_data = {
                "calyx.csv": "ghg_rating\nTier 1\n",
                "bezero.csv": "rating_headline\nE\n",
                "sylvera.csv": "latest_rating_score,latest_rating_range_min\nA,B\n",
            }
            for name, content in pd_data.items():
                (root / name).write_text(content, encoding="utf-8")
            catalog = {"datasets": [
                {"dataset_name": "calyx_projects", "relative_path": "calyx.csv"},
                {"dataset_name": "bezero_projects", "relative_path": "bezero.csv"},
                {"dataset_name": "sylvera_projects", "relative_path": "sylvera.csv"},
            ]}
            catalog_path = root / "catalog.json"
            catalog_path.write_text(json.dumps(catalog), encoding="utf-8")
            report = build_label_mapping_report(root, mapping_path, catalog_path)
            self.assertEqual(report["total_unmapped_rows"], 1)
            unmapped = [row for row in report["mapping_rows"] if row["status"] == "unmapped"]
            self.assertEqual([(row["agency_id"], row["original_rating"], row["count"]) for row in unmapped], [("bezero", "E", 1)])


if __name__ == "__main__":
    unittest.main()
