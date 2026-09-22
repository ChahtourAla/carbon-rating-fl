from __future__ import annotations

import sys
import tempfile
import unittest
from pathlib import Path

import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT / "Full_process"))
from split_integrity import SplitIntegrityError, assert_split_integrity, audit_configured_families, audit_split_frames, load_integrity_config, write_audit_report
from project_matching_v2 import load_matching_policy


def frame(group: str, key: str, registry_id: str, **extra: object) -> pd.DataFrame:
    row = {"project_group_id": group, "project_key_primary": key, "registry_name": "Verra", "registry_project_id": registry_id, "has_human_rating": 1, "has_cadt_predicted": 0, "label_source_type": "human"}
    row.update(extra)
    return pd.DataFrame([row])


class SplitIntegrityTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.config = load_integrity_config()
        cls.matching = load_matching_policy(REPO_ROOT / cls.config["project_matching_config"])

    def test_clean_splits_pass(self) -> None:
        report = assert_split_integrity({"train": frame("g1", "vcs|1", "1"), "validation": frame("g2", "vcs|2", "2"), "test": frame("g3", "vcs|3", "3")}, config=self.config, matching_policy=self.matching)
        self.assertEqual(report["overall_status"], "pass")

    def test_each_overlap_type_fails(self) -> None:
        train = frame("g1", "vcs|1", "1")
        for test in [frame("g1", "vcs|9", "9"), frame("g9", "vcs|1", "9"), frame("g9", "other", "VCS1")]:
            with self.assertRaises(SplitIntegrityError):
                assert_split_integrity({"train": train, "test": test}, config=self.config, matching_policy=self.matching)

    def test_all_three_split_pairs_are_checked(self) -> None:
        for duplicate_pair in (("train", "validation"), ("train", "test"), ("validation", "test")):
            splits = {"train": frame("g1", "vcs|1", "1"), "validation": frame("g2", "vcs|2", "2"), "test": frame("g3", "vcs|3", "3")}
            splits[duplicate_pair[1]] = splits[duplicate_pair[0]].copy()
            with self.assertRaises(SplitIntegrityError, msg=str(duplicate_pair)):
                assert_split_integrity(splits, config=self.config, matching_policy=self.matching)

    def test_record_identity_uses_one_common_column_across_splits(self) -> None:
        train = frame("g1", "vcs|1", "1")
        train["agency_record_id"] = 99
        test = frame("g1", "vcs|9", "9")
        with self.assertRaises(SplitIntegrityError):
            assert_split_integrity({"train": train, "test": test}, config=self.config, matching_policy=self.matching)

    def test_cadt_and_pseudo_labels_fail_in_validation_or_test(self) -> None:
        contaminated = frame("g2", "cadt|2", "2", has_human_rating=0, has_cadt_predicted=1, label_source_type="cadt_predicted")
        with self.assertRaises(SplitIntegrityError):
            assert_split_integrity({"train": frame("g1", "vcs|1", "1"), "validation": contaminated}, config=self.config, matching_policy=self.matching)

    def test_pseudo_label_tag_fails_without_cadt_flag(self) -> None:
        pseudo = frame("g2", "vcs|2", "2", label_source_type="teacher_pseudo_label")
        with self.assertRaises(SplitIntegrityError):
            assert_split_integrity({"train": frame("g1", "vcs|1", "1"), "test": pseudo}, config=self.config, matching_policy=self.matching)

    def test_cadt_is_allowed_only_in_training(self) -> None:
        cadt_train = frame("g1", "cadt|1", "1", has_human_rating=0, has_cadt_predicted=1, label_source_type="cadt_predicted")
        report = assert_split_integrity({"train": cadt_train, "validation": frame("g2", "vcs|2", "2")}, config=self.config, matching_policy=self.matching)
        self.assertEqual(report["overall_status"], "pass")

    def test_missing_identifiers_fail_closed_for_new_outputs(self) -> None:
        with self.assertRaises(SplitIntegrityError):
            assert_split_integrity({"train": pd.DataFrame({"x": [1]}), "test": pd.DataFrame({"x": [2]})}, config=self.config, matching_policy=self.matching)

    def test_lossy_scientific_notation_ids_are_not_overlap_evidence(self) -> None:
        train = frame("g1", "puro.earth|6.43E+17", "6.43E+17")
        test = frame("g2", "puro.earth|6.43E+17", "6.43E+17")
        report = assert_split_integrity(
            {"train": train, "test": test}, config=self.config, matching_policy=self.matching
        )
        self.assertEqual(report["overall_status"], "pass")

    def test_legacy_mode_reports_instead_of_raising(self) -> None:
        report = audit_split_frames({"train": frame("g1", "vcs|1", "1"), "test": frame("g1", "vcs|1", "1")}, config=self.config, matching_policy=self.matching, family_name="legacy")
        self.assertEqual(report["overall_status"], "fail")

    def test_configured_legacy_families_are_all_audited(self) -> None:
        report = audit_configured_families(REPO_ROOT)
        self.assertEqual(report["summary"]["families_audited"], len(self.config["families"]))
        self.assertGreaterEqual(report["summary"]["failed"], 1)
        self.assertGreaterEqual(report["summary"]["not_fully_checkable"], 1)

    def test_report_writer_refuses_overwrite(self) -> None:
        report = {"summary": {"families_audited": 0, "passed": 0, "failed": 0, "not_fully_checkable": 0, "missing_files": 0}, "families": [], "findings": []}
        with tempfile.TemporaryDirectory() as temporary_directory:
            destination = Path(temporary_directory) / "audit-v1"
            write_audit_report(report, destination)
            with self.assertRaises(FileExistsError): write_audit_report(report, destination)


if __name__ == "__main__": unittest.main()
