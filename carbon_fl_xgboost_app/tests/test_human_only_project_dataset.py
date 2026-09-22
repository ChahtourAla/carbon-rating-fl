from __future__ import annotations

import json
import sys
import tempfile
import unittest
from pathlib import Path

import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT / "Full_process"))
from human_only_project_dataset import build_human_only_dataset, write_human_only_dataset


class HumanOnlyProjectDatasetTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.result = build_human_only_dataset(REPO_ROOT)

    def test_only_human_agencies_and_no_cadt_tags(self) -> None:
        rows = self.result["rating_records"]
        self.assertEqual(set(rows["agency"]), {"calyx", "bezero", "sylvera"})
        source_text = rows[["agency", "source_agency", "source_file"]].fillna("").astype(str).agg(" ".join, axis=1).str.lower()
        self.assertFalse(source_text.str.contains("cadt", regex=False).any())

    def test_original_and_harmonized_ratings_are_complete(self) -> None:
        columns = ["source_rating_field", "original_rating", "normalized_rating", "harmonized_tier", "mapping_rule_id"]
        self.assertFalse(self.result["rating_records"][columns].isna().any().any())
        sylvera_fallback = self.result["rating_records"].query("agency == 'sylvera' and source_rating_field == 'latest_rating_range_min'")
        self.assertGreater(len(sylvera_fallback), 0)
        self.assertFalse(sylvera_fallback["source_tier_raw"].isna().any())

    def test_every_project_has_traceable_ratings_and_match_evidence(self) -> None:
        projects = self.result["projects"]
        self.assertEqual(len(projects), projects["project_group_id"].nunique())
        self.assertTrue(projects["rating_records_json"].map(lambda value: len(json.loads(value)) >= 1).all())
        self.assertTrue({"match_method", "match_status", "match_confidence"}.issubset(projects.columns))
        self.assertEqual(set(projects["project_group_id"]), set(self.result["rating_records"]["match_group_id"]))

    def test_no_primary_policy_or_automatic_target(self) -> None:
        projects = self.result["projects"]
        self.assertIsNone(self.result["summary"]["primary_conflict_resolution_policy"])
        self.assertEqual(set(projects["conflict_resolution_policy"]), {"UNSELECTED"})
        self.assertTrue(projects["resolved_target_tier"].isna().all())

    def test_reconciliation_and_policy_counts(self) -> None:
        summary = self.result["summary"]
        self.assertEqual(summary["retained_human_rating_rows"], len(self.result["rating_records"]))
        self.assertEqual(summary["project_groups"], len(self.result["projects"]))
        self.assertEqual(summary["project_groups"], summary["agreement_groups"] + summary["disagreement_groups"])
        outcomes = self.result["policy_outcomes"]
        self.assertTrue((outcomes.groupby("conflict_resolution_policy").size() == summary["project_groups"]).all())
        all_rows = self.result["row_reconciliation"].query("agency == 'all'").iloc[0]
        self.assertEqual(int(all_rows["retained_harmonized_rows"]), len(self.result["rating_records"]))

    def test_build_is_deterministic(self) -> None:
        second = build_human_only_dataset(REPO_ROOT)
        pd.testing.assert_frame_equal(self.result["rating_records"], second["rating_records"])
        pd.testing.assert_frame_equal(self.result["projects"], second["projects"])
        pd.testing.assert_frame_equal(self.result["policy_outcomes"], second["policy_outcomes"])

    def test_writer_refuses_to_overwrite(self) -> None:
        with tempfile.TemporaryDirectory() as temporary_directory:
            destination = Path(temporary_directory) / "human-v1"
            write_human_only_dataset(self.result, destination)
            with self.assertRaises(FileExistsError):
                write_human_only_dataset(self.result, destination)


if __name__ == "__main__":
    unittest.main()
