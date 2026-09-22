from __future__ import annotations

import hashlib
import json
import sys
import tempfile
from pathlib import Path

import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT / "Full_process"))
from human_only_project_dataset import (
    _voting_records,
    build_human_only_dataset,
    write_human_only_dataset,
)

CONFIG = REPO_ROOT / "configs" / "human_only_project_dataset_v2.json"


def test_one_vote_per_agency_and_same_agency_conflict() -> None:
    duplicate = pd.DataFrame({
        "agency": ["calyx", "calyx", "bezero"],
        "target_tier_num": [2, 2, 3],
        "source_rating_field": ["r", "r", "r"],
        "original_rating": ["B", "B", "C"],
        "project_key": ["p", "p", "p"],
    })
    voting, status, collapsed = _voting_records(duplicate)
    assert status == "ready" and collapsed == 1
    assert voting is not None and len(voting) == 2
    conflict = duplicate.copy()
    conflict.loc[1, "target_tier_num"] = 1
    voting, status, _ = _voting_records(conflict)
    assert voting is None and status == "same_agency_conflict_unresolved"


def test_v2_dataset_preserves_audit_rows_and_applies_only_approved_policy() -> None:
    result = build_human_only_dataset(REPO_ROOT, CONFIG)
    projects, ratings = result["projects"], result["rating_records"]
    assert result["summary"]["primary_conflict_resolution_policy"] == "majority_vote"
    assert set(projects["conflict_resolution_policy"]) == {"majority_vote"}
    assert len(ratings) == result["summary"]["mapped_rows"]
    assert set(ratings["agency"]) == {"calyx", "bezero", "sylvera"}
    assert not ratings[["agency", "source_agency", "source_file"]].fillna("").astype(str).agg(" ".join, axis=1).str.contains("cadt", case=False).any()
    provenance = ["original_rating", "normalized_rating", "harmonized_tier", "mapping_rule_id", "mapping_explanation"]
    assert not ratings[provenance].isna().any().any()
    assert {"match_method", "match_status", "match_confidence", "rating_records_json"}.issubset(projects)
    assert projects.loc[~projects["model_ready"], "resolved_target_tier"].isna().all()
    assert projects.loc[projects["model_ready"], "resolved_target_tier"].isin([1, 2, 3]).all()
    assert result["summary"]["resolved_projects"] + result["summary"]["unresolved_projects"] == len(projects)


def test_v2_writer_hashes_every_other_output_and_refuses_overwrite() -> None:
    result = build_human_only_dataset(REPO_ROOT, CONFIG)
    with tempfile.TemporaryDirectory() as temporary:
        destination = Path(temporary) / "human-v2"
        paths = write_human_only_dataset(result, destination)
        manifest = json.loads(paths["hashes"].read_text(encoding="utf-8"))["outputs"]
        assert set(manifest) == set(paths) - {"hashes"}
        for item in manifest.values():
            path = destination / item["relative_path"]
            assert hashlib.sha256(path.read_bytes()).hexdigest() == item["sha256"]
        model_ready = pd.read_csv(paths["model_ready_projects"])
        assert model_ready["resolved_target_tier"].notna().all()
        try:
            write_human_only_dataset(result, destination)
        except FileExistsError:
            pass
        else:
            raise AssertionError("writer overwrote an existing version")
