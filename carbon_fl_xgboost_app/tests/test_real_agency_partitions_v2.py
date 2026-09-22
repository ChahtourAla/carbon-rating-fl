from __future__ import annotations

import hashlib
import json
from pathlib import Path

import pandas as pd

from carbon_fl_xgboost.real_agency_partitions import (
    build_real_agency_partitions, load_real_agency_partition_config,
    write_real_agency_partitions,
)

REPO_ROOT = Path(__file__).resolve().parents[2]
CONFIG_PATH = REPO_ROOT / "configs/real_agency_partitions_v2.json"
DATA = REPO_ROOT / "derived_data/human_only_project_datasets/human_only_project_dataset_v2"
SPLITS = REPO_ROOT / "derived_data/project_group_splits/project_group_splits_v2/split_assignment_registry.csv"


def test_all_real_seed_partitions_are_human_training_only_and_isolated(tmp_path: Path) -> None:
    config = load_real_agency_partition_config(CONFIG_PATH)
    ratings = pd.read_csv(DATA / "human_rating_records.csv", low_memory=False)
    projects = pd.read_csv(DATA / "human_projects_model_ready.csv", low_memory=False)
    registry = pd.read_csv(SPLITS, low_memory=False)
    for seed in config["seeds"]:
        clients, observations, audit, agency_summary, summary = build_real_agency_partitions(
            ratings, projects, registry, seed=seed, config=config
        )
        seed_registry = registry[registry["split_seed"].eq(seed)]
        train = set(seed_registry.loc[seed_registry["split"].eq("train"), "project_group_id"])
        evaluation = set(seed_registry.loc[seed_registry["split"].isin(["validation", "test"]), "project_group_id"])
        assert set(observations["project_group_id"]).issubset(train)
        assert set(observations["project_group_id"]).isdisjoint(evaluation)
        assert set(observations["agency"]) == {"calyx", "bezero", "sylvera"}
        assert summary["cadt_rows"] == 0
        assert agency_summary["total_rows"].sum() == len(observations)
        for frame in clients.values():
            assert set(frame["split"]) == {"train"}
            assert frame["has_cadt_predicted"].eq(0).all()
            assert frame["has_human_rating"].eq(1).all()
        output = tmp_path / f"seed_{seed}"
        paths = write_real_agency_partitions(clients=clients, observations=observations,
            multi_agency_audit=audit, agency_summary=agency_summary, summary=summary,
            output_directory=output, config=config)
        hashes = json.loads(paths["hashes"].read_text())["outputs"]
        for item in hashes.values():
            path = output / item["path"]
            assert hashlib.sha256(path.read_bytes()).hexdigest() == item["sha256"]
