"""Deterministic, stratified IID partitioning of one locked human training pool."""
from __future__ import annotations
import hashlib
import json
from pathlib import Path
from typing import Any
import numpy as np
import pandas as pd

from .feature_schema import REPO_ROOT

DEFAULT_CONFIG = REPO_ROOT / "configs" / "controlled_iid_partition_v1.json"
EXPECTED_CLIENTS = (0, 1, 2)
EXPECTED_LABELS = (0, 1, 2)


class ControlledIidPartitionError(ValueError):
    pass


def load_controlled_iid_config(path: Path = DEFAULT_CONFIG) -> dict[str, Any]:
    config = json.loads(path.read_text(encoding="utf-8"))
    if config.get("schema_version") != "1.0" or config.get("policy_id") != "controlled_iid_three_clients_v1":
        raise ControlledIidPartitionError("Unsupported controlled-IID configuration")
    if config.get("partition_type") != "iid" or config.get("client_count") != 3:
        raise ControlledIidPartitionError("Controlled IID requires exactly three clients")
    if config.get("source_pool") != "locked_human_only_training_pool_shared_with_controlled_dirichlet_experiments":
        raise ControlledIidPartitionError("Controlled IID source-pool contract changed")
    if config.get("minimum_client_size") != 10:
        raise ControlledIidPartitionError("Controlled IID minimum client size must match the protocol value of 10")
    limits = config.get("balance_limits", {})
    if limits.get("maximum_total_count_difference") != 1 or limits.get("maximum_per_tier_count_difference") != 1:
        raise ControlledIidPartitionError("Controlled IID balance limits must both be one record")
    if config.get("outputs", {}).get("overwrite_allowed") is not False:
        raise ControlledIidPartitionError("Controlled-IID outputs must prohibit overwrites")
    return config


def validate_controlled_human_training_pool(frame: pd.DataFrame, config: dict[str, Any]) -> pd.DataFrame:
    record_id, label_col = config["record_id_column"], config["label_column"]
    missing = {record_id, label_col, "split"} - set(frame)
    if missing: raise ControlledIidPartitionError(f"Human training pool lacks columns: {sorted(missing)}")
    if frame.empty: raise ControlledIidPartitionError("Human training pool is empty")
    ids = frame[record_id]
    if ids.isna().any() or ids.astype(str).str.strip().eq("").any():
        raise ControlledIidPartitionError("Controlled records require non-empty canonical project-group IDs")
    if ids.astype(str).duplicated().any():
        duplicates = sorted(ids.astype(str)[ids.astype(str).duplicated(keep=False)].unique())
        raise ControlledIidPartitionError(f"Controlled project-level pool contains duplicate record IDs: {duplicates[:10]}")
    if set(frame["split"].astype(str).str.lower()) != {config["required_split"]}:
        raise ControlledIidPartitionError("Controlled partition source must contain training rows only")
    if "has_human_rating" in frame and not pd.to_numeric(frame["has_human_rating"], errors="coerce").eq(1).all():
        raise ControlledIidPartitionError("Controlled partition source contains non-human rows")
    if "has_cadt_predicted" in frame and not pd.to_numeric(frame["has_cadt_predicted"], errors="coerce").fillna(0).eq(0).all():
        raise ControlledIidPartitionError("Controlled partition source contains CADT rows")
    for column in ("source_group", "label_source_type", "source_agency"):
        if column in frame and frame[column].fillna("").astype(str).str.lower().str.contains("cadt|pseudo", regex=True).any():
            raise ControlledIidPartitionError(f"Controlled partition source contains CADT/pseudo provenance in {column}")
    labels = pd.to_numeric(frame[label_col], errors="coerce")
    if labels.isna().any() or not set(labels.astype(int).unique()).issubset(EXPECTED_LABELS):
        raise ControlledIidPartitionError("Controlled partition labels must be encoded as 0, 1, or 2")
    checked = frame.copy(); checked[label_col] = labels.astype(int)
    return checked


def controlled_source_pool_sha256(frame: pd.DataFrame, config: dict[str, Any]) -> str:
    """Hash canonical record ID and label pairs for IID/Dirichlet comparability."""
    checked = validate_controlled_human_training_pool(frame, config)
    record_id, label_col = config["record_id_column"], config["label_column"]
    canonical = checked[[record_id, label_col]].copy(); canonical[record_id] = canonical[record_id].astype(str)
    text = canonical.sort_values(record_id, kind="stable").to_csv(index=False, lineterminator="\n")
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def build_controlled_iid_partitions(human_training_pool: pd.DataFrame, *, seed: int,
                                    config: dict[str, Any] | None = None) -> tuple[dict[int, pd.DataFrame], pd.DataFrame, dict[str, Any]]:
    policy = config or load_controlled_iid_config(); checked = validate_controlled_human_training_pool(human_training_pool, policy)
    record_id, label_col = policy["record_id_column"], policy["label_column"]
    rng = np.random.default_rng(int(seed)); assignments: dict[str, int] = {}
    total_counts = {client: 0 for client in EXPECTED_CLIENTS}
    tier_counts = {client: {label: 0 for label in EXPECTED_LABELS} for client in EXPECTED_CLIENTS}
    for label in EXPECTED_LABELS:
        label_rows = checked.loc[checked[label_col].eq(label)].sort_values(record_id, kind="stable")
        indices = label_rows.index.to_numpy(); shuffled = rng.permutation(indices)
        tie_order = rng.permutation(np.asarray(EXPECTED_CLIENTS)).tolist()
        tie_rank = {client: rank for rank, client in enumerate(tie_order)}
        for row_index in shuffled:
            client = min(EXPECTED_CLIENTS, key=lambda value: (tier_counts[value][label], total_counts[value], tie_rank[value]))
            key = str(checked.at[row_index, record_id]); assignments[key] = client
            tier_counts[client][label] += 1; total_counts[client] += 1
    registry = checked[[record_id, label_col]].copy()
    registry[record_id] = registry[record_id].astype(str); registry["client_id"] = registry[record_id].map(assignments)
    registry["partition_type"] = "iid"; registry["partition_seed"] = int(seed)
    registry = registry.sort_values(["client_id", label_col, record_id], kind="stable").reset_index(drop=True)
    if registry["client_id"].isna().any() or len(registry) != len(checked) or registry[record_id].nunique() != len(checked):
        raise ControlledIidPartitionError("Controlled IID assignment lost or duplicated records")
    clients = {client: checked.loc[checked[record_id].astype(str).isin(
        set(registry.loc[registry["client_id"].eq(client), record_id]))].copy().sort_values(record_id, kind="stable").reset_index(drop=True)
        for client in EXPECTED_CLIENTS}
    summary_rows = []
    for client in EXPECTED_CLIENTS:
        counts = clients[client][label_col].value_counts().to_dict(); size = len(clients[client])
        summary_rows.append({"client_id": client, "sample_count": size,
            **{f"tier_{label + 1}_count": int(counts.get(label, 0)) for label in EXPECTED_LABELS},
            **{f"tier_{label + 1}_proportion": (float(counts.get(label, 0)) / size if size else 0.0) for label in EXPECTED_LABELS}})
    summary_frame = pd.DataFrame(summary_rows)
    if summary_frame["sample_count"].min() < int(policy["minimum_client_size"]):
        raise ControlledIidPartitionError(
            f"Controlled training pool cannot provide at least {policy['minimum_client_size']} records to every client")
    total_difference = int(summary_frame["sample_count"].max() - summary_frame["sample_count"].min())
    tier_differences = {f"Tier {label + 1}": int(summary_frame[f"tier_{label + 1}_count"].max() - summary_frame[f"tier_{label + 1}_count"].min()) for label in EXPECTED_LABELS}
    if total_difference > policy["balance_limits"]["maximum_total_count_difference"] or any(
        value > policy["balance_limits"]["maximum_per_tier_count_difference"] for value in tier_differences.values()):
        raise ControlledIidPartitionError("Controlled IID balance limits were not achieved")
    digest_source = registry[[record_id, label_col, "client_id"]].sort_values(record_id, kind="stable").to_csv(index=False, lineterminator="\n")
    summary = {"policy_id": policy["policy_id"], "partition_type": "iid", "client_count": 3, "seed": int(seed),
        "source_pool": policy["source_pool"], "source_row_count": int(len(checked)),
        "source_pool_sha256": controlled_source_pool_sha256(checked, policy),
        "assigned_row_count": int(len(registry)), "unique_record_count": int(registry[record_id].nunique()),
        "dropped_record_count": 0, "duplicated_record_count": 0,
        "source_tier_counts": {f"Tier {label + 1}": int(checked[label_col].eq(label).sum()) for label in EXPECTED_LABELS},
        "total_count_difference": total_difference, "per_tier_count_differences": tier_differences,
        "assignment_sha256": hashlib.sha256(digest_source.encode("utf-8")).hexdigest(),
        "clients": summary_frame.to_dict(orient="records")}
    return clients, registry, summary


def write_controlled_iid_partitions(*, clients: dict[int, pd.DataFrame], assignment_registry: pd.DataFrame,
                                    summary: dict[str, Any], output_directory: Path,
                                    config: dict[str, Any] | None = None) -> dict[str, Path]:
    policy = config or load_controlled_iid_config()
    if output_directory.exists(): raise FileExistsError(f"Refusing to overwrite controlled-IID output: {output_directory}")
    if set(clients) != set(EXPECTED_CLIENTS): raise ControlledIidPartitionError("Exactly clients 0, 1, and 2 are required")
    output_directory.mkdir(parents=True, exist_ok=False); client_dir = output_directory / policy["outputs"]["clients_directory"]; client_dir.mkdir()
    paths = {}
    for client in EXPECTED_CLIENTS:
        paths[f"client_{client}"] = client_dir / f"client_{client}_train.csv"
        clients[client].to_csv(paths[f"client_{client}"], index=False, lineterminator="\n")
    paths["assignments"] = output_directory / policy["outputs"]["assignment_registry"]
    assignment_registry.to_csv(paths["assignments"], index=False, lineterminator="\n")
    summary_frame = pd.DataFrame(summary["clients"]); paths["client_summary"] = output_directory / policy["outputs"]["client_summary_csv"]
    summary_frame.to_csv(paths["client_summary"], index=False, lineterminator="\n")
    paths["summary"] = output_directory / policy["outputs"]["summary_json"]
    paths["summary"].write_text(json.dumps(summary, indent=2, sort_keys=True, allow_nan=False) + "\n", encoding="utf-8")
    paths["config"] = output_directory / policy["outputs"]["configuration_snapshot"]
    paths["config"].write_text(json.dumps(policy, indent=2, sort_keys=True, allow_nan=False) + "\n", encoding="utf-8")
    return paths
