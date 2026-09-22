import json
import pandas as pd
import pytest
from pandas.testing import assert_frame_equal
from carbon_fl_xgboost.real_agency_partitions import (RealAgencyPartitionError,
    build_real_agency_partitions, load_real_agency_partition_config, write_real_agency_partitions)


def inputs():
    projects = pd.DataFrame({"project_group_id": ["g1", "g2", "g3", "g4", "g5"], "feature": range(5)})
    registry = pd.DataFrame({"split_seed": 42, "project_group_id": ["g1", "g2", "g3", "g4", "g5"],
        "split": ["train", "train", "train", "validation", "test"], "resolved_target_tier": [1, 2, 3, 1, 2]})
    ratings = pd.DataFrame({"agency": ["calyx", "calyx", "bezero", "bezero", "sylvera", "sylvera", "calyx"],
        "source_agency": ["calyx", "calyx", "bezero", "bezero", "sylvera", "sylvera", "calyx"],
        "match_group_id": ["g1", "g1", "g1", "g2", "g3", "g4", "g5"],
        "target_tier_num": [1, 1, 2, 2, 3, 1, 2], "label_source_type": "human"})
    return ratings, projects, registry


def test_config_is_real_agency_human_only_and_separate_from_artificial():
    config = load_real_agency_partition_config()
    assert config["partition_family"] == "real_agency"
    assert [row["agency"] for row in config["clients"]] == ["calyx", "bezero", "sylvera"]
    assert config["cadt_allowed"] is False and config["pseudo_labels_allowed"] is False
    assert "iid" not in config["partition_family"] and "dirichlet" not in config["partition_family"]


def test_multi_agency_projects_are_once_per_rating_agency_and_group_split_isolation_holds():
    ratings, projects, registry = inputs(); clients, observations, audit, summary_frame, summary = build_real_agency_partitions(
        ratings, projects, registry, seed=42)
    assert clients[0]["project_group_id"].tolist() == ["g1"]
    assert clients[1]["project_group_id"].tolist() == ["g1", "g2"]
    assert clients[2]["project_group_id"].tolist() == ["g3"]
    assert len(observations.loc[observations["project_group_id"].eq("g1")]) == 2
    calyx_g1 = observations.loc[observations["project_group_id"].eq("g1") & observations["agency"].eq("calyx")].iloc[0]
    assert calyx_g1["agency_original_rating_count"] == 2
    assert len(json.loads(calyx_g1["source_rating_records_json"])) == 2
    g1 = audit.loc[audit["project_group_id"].eq("g1")].iloc[0]
    assert json.loads(g1["rating_agencies"]) == ["bezero", "calyx"]
    assert json.loads(g1["training_clients_containing_project"]) == ["bezero", "calyx"]
    assert g1["is_multi_agency"]
    all_training = set(observations["project_group_id"])
    assert all_training.isdisjoint({"g4", "g5"})
    assert summary["unique_training_project_groups"] == 3
    assert summary["agency_training_observations"] == 4
    assert summary["cadt_rows"] == 0
    assert summary_frame["total_rows"].tolist() == [1, 2, 1]


def test_deterministic_and_tier_distributions_are_complete():
    ratings, projects, registry = inputs(); first = build_real_agency_partitions(ratings, projects, registry, seed=42)
    second = build_real_agency_partitions(ratings.sample(frac=1, random_state=7), projects.sample(frac=1, random_state=8),
        registry.sample(frac=1, random_state=9), seed=42)
    assert_frame_equal(first[1], second[1]); assert_frame_equal(first[3], second[3])
    bezero = first[3].loc[first[3]["agency"].eq("bezero")].iloc[0]
    assert (bezero["tier_1_count"], bezero["tier_2_count"], bezero["tier_3_count"]) == (0, 2, 0)
    assert bezero["tier_2_proportion"] == 1.0


def test_cadt_unknown_groups_duplicate_splits_and_training_conflicts_fail():
    ratings, projects, registry = inputs(); contaminated = ratings.copy(); contaminated.loc[0, "label_source_type"] = "cadt_predicted"
    with pytest.raises(RealAgencyPartitionError, match="CADT"):
        build_real_agency_partitions(contaminated, projects, registry, seed=42)
    unknown = ratings.copy(); unknown.loc[0, "match_group_id"] = "missing"
    with pytest.raises(RealAgencyPartitionError, match="missing from the global split"):
        build_real_agency_partitions(unknown, projects, registry, seed=42)
    duplicate_registry = pd.concat([registry, registry.iloc[[0]]], ignore_index=True)
    with pytest.raises(RealAgencyPartitionError, match="exactly one"):
        build_real_agency_partitions(ratings, projects, duplicate_registry, seed=42)
    conflict = pd.concat([ratings, pd.DataFrame({"agency": ["calyx"], "source_agency": ["calyx"],
        "match_group_id": ["g1"], "target_tier_num": [3], "label_source_type": ["human"]})], ignore_index=True)
    with pytest.raises(RealAgencyPartitionError, match="conflicting tiers"):
        build_real_agency_partitions(conflict, projects, registry, seed=42)


def test_bundle_outputs_distributions_audit_and_locked_evaluation_without_overwrite(tmp_path):
    ratings, projects, registry = inputs(); clients, observations, audit, agency_summary, summary = build_real_agency_partitions(
        ratings, projects, registry, seed=42)
    output = tmp_path / "real_agency_seed_42"
    paths = write_real_agency_partitions(clients=clients, observations=observations,
        multi_agency_audit=audit, agency_summary=agency_summary, summary=summary, output_directory=output)
    assert set(paths) == {"client_0", "client_1", "client_2", "observations", "multi_agency_audit",
        "agency_summary", "summary", "locked_evaluation", "config"}
    locked = json.loads(paths["locked_evaluation"].read_text())
    assert locked["validation_loaded_as_training"] is False and locked["test_loaded_as_training"] is False
    saved_summary = pd.read_csv(paths["agency_summary"])
    assert saved_summary["total_rows"].sum() == 4
    with pytest.raises(FileExistsError):
        write_real_agency_partitions(clients=clients, observations=observations,
            multi_agency_audit=audit, agency_summary=agency_summary, summary=summary, output_directory=output)
