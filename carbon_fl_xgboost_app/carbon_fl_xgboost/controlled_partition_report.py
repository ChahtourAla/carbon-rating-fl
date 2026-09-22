"""Machine-readable reports for controlled IID and Dirichlet partition bundles."""
from __future__ import annotations
import hashlib
import json
from pathlib import Path
from typing import Any
import numpy as np
import pandas as pd

from .feature_schema import REPO_ROOT

DEFAULT_CONFIG = REPO_ROOT / "configs" / "controlled_partition_report_v1.json"


class ControlledPartitionReportError(ValueError):
    pass


def load_controlled_partition_report_config(path: Path = DEFAULT_CONFIG) -> dict[str, Any]:
    config = json.loads(path.read_text(encoding="utf-8"))
    if config.get("schema_version") != "1.0" or config.get("report_id") != "controlled_partition_report_v1":
        raise ControlledPartitionReportError("Unsupported controlled-partition report configuration")
    if config.get("seeds") != [42, 123, 2026, 777, 1001] or config.get("client_ids") != [0, 1, 2]:
        raise ControlledPartitionReportError("Partition report requires five fixed seeds and three clients")
    expected = [("iid", None), ("dirichlet", 1.0), ("dirichlet", 0.5), ("dirichlet", 0.1)]
    observed = [(item.get("partition_type"), item.get("alpha")) for item in config.get("partition_families", [])]
    if observed != expected or config.get("require_complete_matrix") is not True:
        raise ControlledPartitionReportError("Partition report matrix is incomplete")
    if config.get("outputs", {}).get("overwrite_allowed") is not False:
        raise ControlledPartitionReportError("Partition reports must prohibit overwrites")
    return config


def _canonical_partition_hash(frame: pd.DataFrame, record_id: str, label_col: str) -> str:
    canonical = frame[[record_id, label_col]].copy(); canonical[record_id] = canonical[record_id].astype(str)
    text = canonical.sort_values(record_id, kind="stable").to_csv(index=False, lineterminator="\n")
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def inspect_partition_bundle(bundle_directory: Path, *, config: dict[str, Any] | None = None) -> list[dict[str, Any]]:
    policy = config or load_controlled_partition_report_config(); summary_path = bundle_directory / "partition_summary.json"
    assignment_path = bundle_directory / "partition_assignments.csv"; client_dir = bundle_directory / "clients"
    if not summary_path.is_file() or not assignment_path.is_file() or not client_dir.is_dir():
        raise ControlledPartitionReportError(f"Incomplete partition bundle: {bundle_directory}")
    summary = json.loads(summary_path.read_text(encoding="utf-8")); assignments = pd.read_csv(assignment_path, low_memory=False)
    partition_type, seed = summary.get("partition_type"), summary.get("seed")
    alpha = summary.get("alpha") if partition_type == "dirichlet" else None
    allowed = {(item["partition_type"], item["alpha"]) for item in policy["partition_families"]}
    if (partition_type, alpha) not in allowed or seed not in policy["seeds"]:
        raise ControlledPartitionReportError(f"Unexpected partition coordinates: seed={seed}, type={partition_type}, alpha={alpha}")
    source_hash = summary.get("source_pool_sha256")
    if not isinstance(source_hash, str) or len(source_hash) != 64:
        raise ControlledPartitionReportError("Partition summary lacks a source-pool SHA-256")
    record_id, label_col = policy["record_id_column"], policy["label_column"]
    required_assignment = {record_id, label_col, "client_id"}
    if missing := required_assignment - set(assignments):
        raise ControlledPartitionReportError(f"Assignment registry lacks columns: {sorted(missing)}")
    if assignments[record_id].astype(str).duplicated().any():
        raise ControlledPartitionReportError("Assignment registry contains duplicate records")
    rows = []; observed_ids = set()
    for client_id in policy["client_ids"]:
        path = client_dir / f"client_{client_id}_train.csv"
        if not path.is_file(): raise ControlledPartitionReportError(f"Missing client file: {path}")
        frame = pd.read_csv(path, low_memory=False)
        if missing := {record_id, label_col} - set(frame):
            raise ControlledPartitionReportError(f"Client {client_id} lacks columns: {sorted(missing)}")
        ids = frame[record_id].astype(str)
        if ids.duplicated().any(): raise ControlledPartitionReportError(f"Client {client_id} contains duplicate records")
        overlap = observed_ids & set(ids)
        if overlap: raise ControlledPartitionReportError(f"Records occur in multiple clients: {sorted(overlap)[:10]}")
        observed_ids.update(ids)
        expected_ids = set(assignments.loc[pd.to_numeric(assignments["client_id"], errors="raise").eq(client_id), record_id].astype(str))
        if set(ids) != expected_ids: raise ControlledPartitionReportError(f"Client {client_id} disagrees with assignment registry")
        labels = pd.to_numeric(frame[label_col], errors="coerce")
        if labels.isna().any() or not set(labels.astype(int).unique()).issubset({0, 1, 2}):
            raise ControlledPartitionReportError(f"Client {client_id} contains invalid tiers")
        labels = labels.astype(int); total = len(frame); counts = {label: int(labels.eq(label).sum()) for label in range(3)}
        rows.append({"seed": int(seed), "partition_type": partition_type, "alpha": alpha,
            "client_id": int(client_id), "total_rows": int(total),
            **{f"tier_{label + 1}_count": counts[label] for label in range(3)},
            **{f"tier_{label + 1}_proportion": (counts[label] / total if total else 0.0) for label in range(3)},
            "missing_classes": [f"Tier {label + 1}" for label in range(3) if counts[label] == 0],
            "source_dataset_identifier": f"sha256:{source_hash}",
            "partition_hash": _canonical_partition_hash(frame, record_id, label_col)})
    assignment_ids = set(assignments[record_id].astype(str)); declared_count = int(summary.get("source_row_count", -1))
    summed_count = sum(row["total_rows"] for row in rows)
    if observed_ids != assignment_ids or summed_count != len(assignments) or summed_count != declared_count:
        raise ControlledPartitionReportError(
            f"Client counts do not reconcile with training pool: clients={summed_count}, assignments={len(assignments)}, declared={declared_count}")
    return rows


def build_controlled_partition_report(bundle_directories: list[Path], *, config: dict[str, Any] | None = None) -> pd.DataFrame:
    policy = config or load_controlled_partition_report_config(); rows = []
    for directory in bundle_directories: rows.extend(inspect_partition_bundle(directory, config=policy))
    frame = pd.DataFrame(rows)
    if frame.empty: raise ControlledPartitionReportError("No controlled partition bundles supplied")
    keys = ["seed", "partition_type", "alpha", "client_id"]
    normalized = frame.copy(); normalized["alpha_key"] = normalized["alpha"].map(lambda value: "none" if pd.isna(value) else str(float(value)))
    if normalized[["seed", "partition_type", "alpha_key", "client_id"]].duplicated().any():
        raise ControlledPartitionReportError("Duplicate seed/type/alpha/client report entries")
    expected = {(seed, family["partition_type"], "none" if family["alpha"] is None else str(float(family["alpha"])), client)
        for seed in policy["seeds"] for family in policy["partition_families"] for client in policy["client_ids"]}
    observed = set(normalized[["seed", "partition_type", "alpha_key", "client_id"]].itertuples(index=False, name=None))
    if observed != expected:
        raise ControlledPartitionReportError(f"Incomplete partition report matrix: missing={len(expected-observed)}, unexpected={len(observed-expected)}")
    for seed in policy["seeds"]:
        seed_rows = frame.loc[frame["seed"].eq(seed)]
        if seed_rows["source_dataset_identifier"].nunique() != 1:
            raise ControlledPartitionReportError(f"Seed {seed} partition families use different source training pools")
        totals = seed_rows.groupby(["partition_type", "alpha"], dropna=False)["total_rows"].sum()
        if totals.nunique() != 1:
            raise ControlledPartitionReportError(f"Seed {seed} partition-family counts do not match")
    return frame.sort_values(["seed", "partition_type", "alpha", "client_id"], na_position="first", kind="stable").reset_index(drop=True)


def write_controlled_partition_report(frame: pd.DataFrame, output_directory: Path,
                                      *, config: dict[str, Any] | None = None) -> dict[str, Path]:
    policy = config or load_controlled_partition_report_config()
    if output_directory.exists(): raise FileExistsError(f"Refusing to overwrite partition report: {output_directory}")
    output_directory.mkdir(parents=True, exist_ok=False); outputs = policy["outputs"]
    paths = {kind: output_directory / outputs[kind] for kind in ("json", "csv", "markdown")}
    records = frame.to_dict(orient="records")
    for record in records:
        if pd.isna(record["alpha"]): record["alpha"] = None
    payload = {"report_id": policy["report_id"], "row_count": len(records), "expected_row_count": 60,
        "count_reconciliation_passed": True, "rows": records}
    paths["json"].write_text(json.dumps(payload, indent=2, sort_keys=True, allow_nan=False) + "\n", encoding="utf-8")
    csv_frame = frame.copy(); csv_frame["missing_classes"] = csv_frame["missing_classes"].map(json.dumps)
    csv_frame.to_csv(paths["csv"], index=False, lineterminator="\n")
    display = csv_frame.fillna(""); columns = list(display.columns)
    markdown = "| " + " | ".join(columns) + " |\n| " + " | ".join(["---"] * len(columns)) + " |\n"
    markdown += "".join("| " + " | ".join(str(value) for value in row) + " |\n" for row in display.itertuples(index=False, name=None))
    paths["markdown"].write_text("# Controlled partition report\n\nAll client counts reconcile with each training pool.\n\n" + markdown, encoding="utf-8")
    return paths
