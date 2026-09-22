from __future__ import annotations

import sys
import tempfile
from pathlib import Path

import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT / "Full_process"))
from project_group_split_audit import audit_seed, load_audit_config, write_audit_reports
from project_matching_v2 import load_matching_policy


def fixtures():
    assignments = pd.DataFrame({"split_seed": [42,42,42], "project_group_id": ["g1","g2","g3"], "resolved_target_tier": [1,2,3], "split": ["train","validation","test"]})
    projects = pd.DataFrame({"project_group_id": ["g1","g2","g3"], "project_key_primary": ["VCS|1","VCS|2","VCS|3"], "registry_name": "VCS", "registry_project_id": ["1","2","3"]})
    ratings = pd.DataFrame({"match_group_id": ["g1","g2","g3"], "agency": ["calyx","bezero","sylvera"], "source_agency": ["calyx","bezero","sylvera"], "source_file": ["a.csv","b.csv","s.csv"]})
    return assignments, projects, ratings


def test_clean_seed_passes_all_checks() -> None:
    config = load_audit_config()
    matching = load_matching_policy(REPO_ROOT / config["project_matching_config"])
    report = audit_seed(*fixtures(), seed=42, config=config, matching_policy=matching)
    assert report["status"] == "pass"
    assert all(item["count"] == 0 for item in report["findings"])


def test_required_failures_are_reported_without_mutation() -> None:
    config = load_audit_config()
    matching = load_matching_policy(REPO_ROOT / config["project_matching_config"])
    assignments, projects, ratings = fixtures()
    original = assignments.copy(deep=True)
    assignments = pd.concat([assignments, assignments.iloc[[0]].assign(split="test")], ignore_index=True)
    assignments.loc[1, "resolved_target_tier"] = None
    ratings.loc[0, "agency"] = "unknown"
    ratings.loc[1, "source_file"] = "cadt_predicted.csv"
    report = audit_seed(assignments, projects, ratings, seed=42, config=config, matching_policy=matching)
    failed = {item["check"] for item in report["findings"] if item["status"] == "fail"}
    assert "canonical_project_groups_crossing_splits" in failed
    assert "missing_target_labels" in failed
    assert "unknown_agencies" in failed
    assert "cadt_in_human_splits" in failed
    assert "pseudo_labeled_rows_in_validation_or_test" in failed
    pd.testing.assert_frame_equal(original, fixtures()[0])


def test_per_seed_writer_refuses_overwrite() -> None:
    report = {"audit_version":"v","split_version":"s","status":"pass","reports":[{"audit_version":"v","split_version":"s","seed":42,"status":"pass","counts":{"assignments":3,"assigned_human_rating_records":3},"findings":[]} ]}
    with tempfile.TemporaryDirectory() as temporary:
        destination = Path(temporary) / "reports"
        paths = write_audit_reports(report, destination)
        assert {path.name for path in paths} >= {"audit.json","findings.csv","audit.md","audit_index.json"}
        try: write_audit_reports(report, destination)
        except FileExistsError: pass
        else: raise AssertionError("audit reports were overwritten")
