from __future__ import annotations

import hashlib
import json
import sys
import tempfile
from pathlib import Path

import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT / "Full_process"))
from project_group_splits import build_repository_splits, write_split_outputs

CONFIG = REPO_ROOT / "configs/project_group_splits_v2.json"


def test_approved_repository_splits_are_deterministic_complete_and_shared() -> None:
    first = build_repository_splits(REPO_ROOT, CONFIG)
    second = build_repository_splits(REPO_ROOT, CONFIG)
    pd.testing.assert_frame_equal(first["registry"], second["registry"])
    registry = first["registry"]
    assert first["summary"]["included_project_groups"] == 2995
    assert first["summary"]["excluded_unresolved_groups"] == 260
    assert first["summary"]["common_within_seed_across"] == ["centralized", "local", "federated", "cadt"]
    for seed, rows in registry.groupby("split_seed"):
        assert len(rows) == 2995
        assert rows["project_group_id"].nunique() == 2995
        assert set(rows["split"]) == {"train", "validation", "test"}
        fractions = rows["split"].value_counts(normalize=True)
        assert abs(fractions["train"] - .64) < .01
        assert abs(fractions["validation"] - .16) < .01
        assert abs(fractions["test"] - .20) < .01
        overall = rows["resolved_target_tier"].value_counts(normalize=True)
        for _, split in rows.groupby("split"):
            distribution = split["resolved_target_tier"].value_counts(normalize=True)
            assert max(abs(distribution[tier] - overall[tier]) for tier in (1, 2, 3)) < .01


def test_v2_writer_hashes_outputs_and_refuses_overwrite() -> None:
    result = build_repository_splits(REPO_ROOT, CONFIG)
    with tempfile.TemporaryDirectory() as temporary:
        destination = Path(temporary) / "splits-v2"
        paths = write_split_outputs(result, destination)
        hashes = json.loads(paths["hashes"].read_text())["outputs"]
        for item in hashes.values():
            path = destination / item["path"]
            assert hashlib.sha256(path.read_bytes()).hexdigest() == item["sha256"]
        try:
            write_split_outputs(result, destination)
        except FileExistsError:
            pass
        else:
            raise AssertionError("split outputs were overwritten")
