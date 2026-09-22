import hashlib
import json
from pathlib import Path
import pandas as pd
import pytest
from carbon_fl_xgboost.controlled_partition_report import (ControlledPartitionReportError,
    build_controlled_partition_report, inspect_partition_bundle, load_controlled_partition_report_config,
    write_controlled_partition_report)


def make_bundle(root: Path, seed: int, partition_type: str, alpha, *, source_hash=None):
    name = f"{seed}_{partition_type}_{alpha}"; directory = root / name; (directory / "clients").mkdir(parents=True)
    frames = {
        0: pd.DataFrame({"project_group_id": [f"{seed}-a-{i}" for i in range(3)], "y_encoded": [0, 0, 1]}),
        1: pd.DataFrame({"project_group_id": [f"{seed}-b-{i}" for i in range(3)], "y_encoded": [0, 1, 2]}),
        2: pd.DataFrame({"project_group_id": [f"{seed}-c-{i}" for i in range(3)], "y_encoded": [1, 2, 2]}),
    }
    assignments = []
    for client, frame in frames.items():
        frame.to_csv(directory / "clients" / f"client_{client}_train.csv", index=False)
        assigned = frame.copy(); assigned["client_id"] = client; assignments.append(assigned)
    assignments = pd.concat(assignments, ignore_index=True); assignments.to_csv(directory / "partition_assignments.csv", index=False)
    source_hash = source_hash or hashlib.sha256(f"source-{seed}".encode()).hexdigest()
    summary = {"partition_type": partition_type, "seed": seed, "source_pool_sha256": source_hash,
        "source_row_count": len(assignments)}
    if partition_type == "dirichlet": summary["alpha"] = alpha
    (directory / "partition_summary.json").write_text(json.dumps(summary), encoding="utf-8")
    return directory


def complete_bundles(tmp_path):
    bundles = []
    for seed in [42, 123, 2026, 777, 1001]:
        source_hash = hashlib.sha256(f"source-{seed}".encode()).hexdigest()
        bundles.append(make_bundle(tmp_path, seed, "iid", None, source_hash=source_hash))
        for alpha in [1.0, .5, .1]: bundles.append(make_bundle(tmp_path, seed, "dirichlet", alpha, source_hash=source_hash))
    return bundles


def test_config_declares_complete_sixty_row_matrix():
    config = load_controlled_partition_report_config()
    assert len(config["seeds"]) * len(config["partition_families"]) * len(config["client_ids"]) == 60


def test_bundle_report_recomputes_counts_missing_classes_and_hashes(tmp_path):
    bundle = make_bundle(tmp_path, 42, "iid", None)
    rows = inspect_partition_bundle(bundle)
    assert len(rows) == 3 and sum(row["total_rows"] for row in rows) == 9
    assert rows[0]["tier_1_count"] == 2 and rows[0]["tier_1_proportion"] == pytest.approx(2 / 3)
    assert rows[0]["missing_classes"] == ["Tier 3"]
    assert rows[0]["source_dataset_identifier"].startswith("sha256:")
    assert len(rows[0]["partition_hash"]) == 64
    assert rows == inspect_partition_bundle(bundle)


def test_complete_matrix_writes_json_csv_markdown_without_overwrite(tmp_path):
    frame = build_controlled_partition_report(complete_bundles(tmp_path / "bundles"))
    assert len(frame) == 60
    assert frame.groupby(["seed", "partition_type", "alpha"], dropna=False)["total_rows"].sum().eq(9).all()
    output = tmp_path / "report"; paths = write_controlled_partition_report(frame, output)
    assert set(paths) == {"json", "csv", "markdown"}
    payload = json.loads(paths["json"].read_text())
    assert payload["row_count"] == payload["expected_row_count"] == 60
    assert payload["count_reconciliation_passed"] is True
    assert len(pd.read_csv(paths["csv"])) == 60
    with pytest.raises(FileExistsError): write_controlled_partition_report(frame, output)


def test_incomplete_matrix_and_different_source_pool_fail(tmp_path):
    bundles = complete_bundles(tmp_path / "incomplete")
    with pytest.raises(ControlledPartitionReportError, match="Incomplete"):
        build_controlled_partition_report(bundles[:-1])
    bundles = complete_bundles(tmp_path / "mismatch")
    summary_path = bundles[1] / "partition_summary.json"; summary = json.loads(summary_path.read_text())
    summary["source_pool_sha256"] = "f" * 64; summary_path.write_text(json.dumps(summary))
    with pytest.raises(ControlledPartitionReportError, match="different source"):
        build_controlled_partition_report(bundles)


def test_dropped_overlapping_or_misassigned_records_fail(tmp_path):
    bundle = make_bundle(tmp_path, 42, "iid", None)
    client = pd.read_csv(bundle / "clients" / "client_0_train.csv").iloc[:-1]
    client.to_csv(bundle / "clients" / "client_0_train.csv", index=False)
    with pytest.raises(ControlledPartitionReportError, match="assignment registry"):
        inspect_partition_bundle(bundle)
    bundle = make_bundle(tmp_path / "overlap", 42, "iid", None)
    client0 = pd.read_csv(bundle / "clients" / "client_0_train.csv")
    client1 = pd.read_csv(bundle / "clients" / "client_1_train.csv")
    client1 = pd.concat([client1, client0.iloc[[0]]], ignore_index=True)
    client1.to_csv(bundle / "clients" / "client_1_train.csv", index=False)
    with pytest.raises(ControlledPartitionReportError): inspect_partition_bundle(bundle)
