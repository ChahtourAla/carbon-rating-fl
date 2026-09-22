import json
import pandas as pd
import pytest
from pandas.testing import assert_frame_equal
from carbon_fl_xgboost.controlled_iid_partition import (ControlledIidPartitionError,
    build_controlled_iid_partitions, load_controlled_iid_config, write_controlled_iid_partitions)


def pool(counts=(31, 20, 10)):
    rows = []; counter = 0
    for label, count in enumerate(counts):
        for _ in range(count):
            rows.append({"project_group_id": f"project-{counter:03d}", "y_encoded": label,
                "split": "train", "has_human_rating": 1, "has_cadt_predicted": 0,
                "label_source_type": "human", "feature": counter})
            counter += 1
    return pd.DataFrame(rows)


def test_configuration_requires_exactly_three_clients():
    config = load_controlled_iid_config()
    assert config["client_count"] == 3 and config["partition_type"] == "iid"


def test_complete_exclusive_deterministic_and_balanced_partition():
    source = pool(); first = build_controlled_iid_partitions(source, seed=42)
    second = build_controlled_iid_partitions(source.sample(frac=1, random_state=99), seed=42)
    clients, registry, summary = first
    assert_frame_equal(registry, second[1])
    combined = pd.concat(clients.values(), ignore_index=True)
    assert len(combined) == len(source) == registry["project_group_id"].nunique()
    assert set(combined["project_group_id"]) == set(source["project_group_id"])
    assert sum(len(frame) for frame in clients.values()) == len(source)
    assert summary["dropped_record_count"] == 0 and summary["duplicated_record_count"] == 0
    assert summary["total_count_difference"] <= 1
    assert max(summary["per_tier_count_differences"].values()) <= 1
    for label in (0, 1, 2):
        counts = [int(frame["y_encoded"].eq(label).sum()) for frame in clients.values()]
        assert max(counts) - min(counts) <= 1


def test_different_seed_changes_assignment_but_not_coverage():
    source = pool(); first = build_controlled_iid_partitions(source, seed=42)[1]
    second = build_controlled_iid_partitions(source, seed=123)[1]
    assert not first[["project_group_id", "client_id"]].equals(second[["project_group_id", "client_id"]])
    assert set(first["project_group_id"]) == set(second["project_group_id"])


@pytest.mark.parametrize("mutation, message", [
    (lambda df: pd.concat([df, df.iloc[[0]]], ignore_index=True), "duplicate record"),
    (lambda df: df.assign(split="validation"), "training rows only"),
    (lambda df: df.assign(has_cadt_predicted=1), "CADT rows"),
    (lambda df: df.assign(y_encoded=4), "0, 1, or 2"),
])
def test_invalid_or_contaminated_source_fails(mutation, message):
    with pytest.raises(ControlledIidPartitionError, match=message):
        build_controlled_iid_partitions(mutation(pool()), seed=42)


def test_complete_summary_and_nonoverwriting_outputs(tmp_path):
    clients, registry, summary = build_controlled_iid_partitions(pool(), seed=2026)
    output = tmp_path / "iid_seed_2026"
    paths = write_controlled_iid_partitions(clients=clients, assignment_registry=registry,
        summary=summary, output_directory=output)
    assert set(paths) == {"client_0", "client_1", "client_2", "assignments", "client_summary", "summary", "config"}
    saved = json.loads(paths["summary"].read_text())
    assert saved["client_count"] == 3 and saved["assigned_row_count"] == len(pool())
    assert len(saved["assignment_sha256"]) == 64 and len(saved["source_pool_sha256"]) == 64 and len(saved["clients"]) == 3
    with pytest.raises(FileExistsError):
        write_controlled_iid_partitions(clients=clients, assignment_registry=registry,
            summary=summary, output_directory=output)


def test_protocol_minimum_client_size_is_enforced():
    with pytest.raises(ControlledIidPartitionError, match="at least 10"):
        build_controlled_iid_partitions(pool((9, 9, 9)), seed=42)
