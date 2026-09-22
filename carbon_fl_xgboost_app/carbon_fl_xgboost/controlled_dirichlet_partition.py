"""Controlled three-client Dirichlet partitions with complete attempt auditing."""
from __future__ import annotations
import hashlib
import json
import re
from pathlib import Path
from typing import Any
import numpy as np
import pandas as pd

from .controlled_iid_partition import (EXPECTED_CLIENTS, EXPECTED_LABELS,
    controlled_source_pool_sha256, validate_controlled_human_training_pool)
from .feature_schema import REPO_ROOT

DEFAULT_CONFIG = REPO_ROOT / "configs" / "controlled_dirichlet_partition_v1.json"


class ControlledDirichletPartitionError(ValueError):
    def __init__(self, message: str, *, attempts: pd.DataFrame | None = None):
        super().__init__(message); self.attempts = attempts if attempts is not None else pd.DataFrame()


def load_controlled_dirichlet_config(path: Path = DEFAULT_CONFIG) -> dict[str, Any]:
    config = json.loads(path.read_text(encoding="utf-8"))
    if config.get("schema_version") != "1.0" or config.get("policy_id") != "controlled_dirichlet_three_clients_v1":
        raise ControlledDirichletPartitionError("Unsupported controlled-Dirichlet configuration")
    if config.get("partition_type") != "dirichlet" or config.get("client_count") != 3:
        raise ControlledDirichletPartitionError("Controlled Dirichlet requires exactly three clients")
    if config.get("supported_alphas") != [1.0, 0.5, 0.1]:
        raise ControlledDirichletPartitionError("Supported alphas must be exactly 1.0, 0.5, and 0.1")
    if config.get("minimum_client_size") != 10 or config.get("maximum_allocation_attempts") != 128:
        raise ControlledDirichletPartitionError("Minimum size or attempt limit differs from the experimental protocol")
    if config.get("selection_rule") != "first_seeded_allocation_attempt_satisfying_minimum_client_size_only":
        raise ControlledDirichletPartitionError("Dirichlet attempts may be selected only by minimum-size feasibility")
    if config.get("outputs", {}).get("overwrite_allowed") is not False:
        raise ControlledDirichletPartitionError("Controlled-Dirichlet outputs must prohibit overwrites")
    return config


def _iid_compatible_validation_config(policy: dict[str, Any]) -> dict[str, Any]:
    return {"record_id_column": policy["record_id_column"], "label_column": policy["label_column"],
        "required_split": policy["required_split"]}


def _distribution_heterogeneity(client_summary: pd.DataFrame, global_counts: dict[int, int]) -> float:
    total = float(sum(global_counts.values())); global_p = np.asarray([global_counts.get(label, 0) / total for label in EXPECTED_LABELS])
    distances = []
    for row in client_summary.itertuples(index=False):
        size = float(row.sample_count)
        local = np.asarray([getattr(row, f"tier_{label + 1}_count") / size for label in EXPECTED_LABELS])
        distances.append(0.5 * float(np.abs(local - global_p).sum()))
    return float(np.mean(distances))


def validate_control_context(context: dict[str, Any] | None, policy: dict[str, Any]) -> tuple[dict[str, Any], str]:
    required = policy["required_control_context"]
    if not isinstance(context, dict) or set(context) != set(required):
        raise ControlledDirichletPartitionError(f"control_context must contain exactly {required}")
    for name in ("validation_ids_sha256", "locked_test_ids_sha256", "feature_pipeline_sha256", "training_policy_sha256"):
        if not isinstance(context[name], str) or re.fullmatch(r"[0-9a-fA-F]{64}", context[name]) is None:
            raise ControlledDirichletPartitionError(f"{name} must be a 64-character SHA-256 digest")
    if not isinstance(context["model_family"], str) or not context["model_family"].strip():
        raise ControlledDirichletPartitionError("model_family must be a non-empty string")
    canonical = json.dumps(context, sort_keys=True, separators=(",", ":"))
    return context, hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def build_controlled_dirichlet_partitions(human_training_pool: pd.DataFrame, *, seed: int, alpha: float,
                                          control_context: dict[str, Any] | None,
                                          config: dict[str, Any] | None = None):
    policy = config or load_controlled_dirichlet_config()
    if float(alpha) not in policy["supported_alphas"]:
        raise ControlledDirichletPartitionError(f"Unsupported alpha {alpha}; choose 1.0, 0.5, or 0.1")
    validation_policy = _iid_compatible_validation_config(policy)
    resolved_context, context_sha256 = validate_control_context(control_context, policy)
    checked = validate_controlled_human_training_pool(human_training_pool, validation_policy)
    record_id, label_col = policy["record_id_column"], policy["label_column"]
    if len(checked) < policy["minimum_client_size"] * policy["client_count"]:
        raise ControlledDirichletPartitionError("Training pool is too small to satisfy the minimum-size rule")
    rng = np.random.default_rng(int(seed)); attempt_rows = []; selected = None; selected_attempt = None
    sorted_by_label = {label: checked.loc[checked[label_col].eq(label)].sort_values(record_id, kind="stable").index.to_numpy()
        for label in EXPECTED_LABELS}
    for attempt in range(1, int(policy["maximum_allocation_attempts"]) + 1):
        allocations = {client: [] for client in EXPECTED_CLIENTS}; proportions_by_label = {}
        tier_counts = {client: {label: 0 for label in EXPECTED_LABELS} for client in EXPECTED_CLIENTS}
        for label in EXPECTED_LABELS:
            shuffled = rng.permutation(sorted_by_label[label]); proportions = rng.dirichlet(np.full(3, float(alpha)))
            counts = rng.multinomial(len(shuffled), proportions); proportions_by_label[label] = proportions
            cursor = 0
            for client, count in zip(EXPECTED_CLIENTS, counts):
                chunk = shuffled[cursor:cursor + count]; cursor += count
                allocations[client].extend(int(index) for index in chunk); tier_counts[client][label] = int(count)
        sizes = {client: len(allocations[client]) for client in EXPECTED_CLIENTS}; success = min(sizes.values()) >= int(policy["minimum_client_size"])
        for client in EXPECTED_CLIENTS:
            row = {"attempt": attempt, "alpha": float(alpha), "seed": int(seed), "client_id": client,
                "sample_count": sizes[client], "minimum_size_satisfied": bool(sizes[client] >= policy["minimum_client_size"]),
                "attempt_succeeded": bool(success)}
            for label in EXPECTED_LABELS:
                row[f"tier_{label + 1}_count"] = tier_counts[client][label]
                row[f"tier_{label + 1}_sampled_proportion"] = float(proportions_by_label[label][client])
            attempt_rows.append(row)
        if success:
            selected, selected_attempt = allocations, attempt; break
    attempts = pd.DataFrame(attempt_rows)
    if selected is None:
        raise ControlledDirichletPartitionError(
            f"Unable to satisfy minimum client size {policy['minimum_client_size']} after {policy['maximum_allocation_attempts']} attempts",
            attempts=attempts)
    assignment_map = {str(checked.at[index, record_id]): client for client, indices in selected.items() for index in indices}
    registry = checked[[record_id, label_col]].copy(); registry[record_id] = registry[record_id].astype(str)
    registry["client_id"] = registry[record_id].map(assignment_map); registry["partition_type"] = "dirichlet"
    registry["dirichlet_alpha"] = float(alpha); registry["partition_seed"] = int(seed); registry["selected_attempt"] = int(selected_attempt)
    registry = registry.sort_values(["client_id", label_col, record_id], kind="stable").reset_index(drop=True)
    if registry["client_id"].isna().any() or registry[record_id].nunique() != len(checked) or len(registry) != len(checked):
        raise ControlledDirichletPartitionError("Dirichlet allocation dropped or duplicated records", attempts=attempts)
    clients = {client: checked.loc[checked[record_id].astype(str).isin(set(
        registry.loc[registry["client_id"].eq(client), record_id]))].copy().sort_values(record_id, kind="stable").reset_index(drop=True)
        for client in EXPECTED_CLIENTS}
    summary_rows = []
    for client in EXPECTED_CLIENTS:
        counts = clients[client][label_col].value_counts().to_dict(); size = len(clients[client])
        summary_rows.append({"client_id": client, "sample_count": size,
            **{f"tier_{label + 1}_count": int(counts.get(label, 0)) for label in EXPECTED_LABELS},
            **{f"tier_{label + 1}_proportion": float(counts.get(label, 0)) / size for label in EXPECTED_LABELS}})
    client_summary = pd.DataFrame(summary_rows); global_counts = {label: int(checked[label_col].eq(label).sum()) for label in EXPECTED_LABELS}
    assignment_text = registry[[record_id, label_col, "client_id"]].sort_values(record_id, kind="stable").to_csv(index=False, lineterminator="\n")
    summary = {"policy_id": policy["policy_id"], "partition_type": "dirichlet", "alpha": float(alpha),
        "client_count": 3, "seed": int(seed), "source_pool": policy["source_pool"], "source_row_count": len(checked),
        "source_pool_sha256": controlled_source_pool_sha256(checked, validation_policy),
        "assigned_row_count": len(registry), "unique_record_count": int(registry[record_id].nunique()),
        "dropped_record_count": 0, "duplicated_record_count": 0, "minimum_client_size": policy["minimum_client_size"],
        "allocation_attempt_count": int(selected_attempt), "selected_attempt": int(selected_attempt),
        "heterogeneity_metric": policy["heterogeneity_metric"],
        "heterogeneity_score": _distribution_heterogeneity(client_summary, global_counts),
        "source_tier_counts": {f"Tier {label + 1}": count for label, count in global_counts.items()},
        "assignment_sha256": hashlib.sha256(assignment_text.encode("utf-8")).hexdigest(),
        "controlled_constants": policy["controlled_constants"], "control_context": resolved_context,
        "control_context_sha256": context_sha256, "clients": client_summary.to_dict(orient="records")}
    return clients, registry, client_summary, attempts, summary


def write_controlled_dirichlet_partitions(*, clients: dict[int, pd.DataFrame], assignment_registry: pd.DataFrame,
        client_summary: pd.DataFrame, attempts: pd.DataFrame, summary: dict[str, Any], output_directory: Path,
        config: dict[str, Any] | None = None) -> dict[str, Path]:
    policy = config or load_controlled_dirichlet_config()
    if output_directory.exists(): raise FileExistsError(f"Refusing to overwrite controlled-Dirichlet output: {output_directory}")
    if set(clients) != set(EXPECTED_CLIENTS): raise ControlledDirichletPartitionError("Exactly clients 0, 1, and 2 are required")
    output_directory.mkdir(parents=True, exist_ok=False); client_dir = output_directory / policy["outputs"]["clients_directory"]; client_dir.mkdir()
    paths = {}
    for client in EXPECTED_CLIENTS:
        paths[f"client_{client}"] = client_dir / f"client_{client}_train.csv"; clients[client].to_csv(paths[f"client_{client}"], index=False, lineterminator="\n")
    for key, frame, filename in (("assignments", assignment_registry, policy["outputs"]["assignment_registry"]),
        ("attempts", attempts, policy["outputs"]["allocation_attempts"]), ("client_summary", client_summary, policy["outputs"]["client_summary_csv"])):
        paths[key] = output_directory / filename; frame.to_csv(paths[key], index=False, lineterminator="\n")
    paths["summary"] = output_directory / policy["outputs"]["summary_json"]
    paths["summary"].write_text(json.dumps(summary, indent=2, sort_keys=True, allow_nan=False) + "\n", encoding="utf-8")
    paths["config"] = output_directory / policy["outputs"]["configuration_snapshot"]
    paths["config"].write_text(json.dumps(policy, indent=2, sort_keys=True, allow_nan=False) + "\n", encoding="utf-8")
    return paths


def write_failed_allocation_attempts(error: ControlledDirichletPartitionError, output_directory: Path,
                                     *, seed: int, alpha: float, config: dict[str, Any] | None = None) -> dict[str, Path]:
    policy = config or load_controlled_dirichlet_config()
    if output_directory.exists(): raise FileExistsError(f"Refusing to overwrite failed allocation audit: {output_directory}")
    output_directory.mkdir(parents=True, exist_ok=False); attempts_path = output_directory / policy["outputs"]["allocation_attempts"]
    error.attempts.to_csv(attempts_path, index=False, lineterminator="\n")
    failure_path = output_directory / policy["outputs"]["failure_json"]
    failure_path.write_text(json.dumps({"status": "failed", "reason": str(error), "seed": int(seed), "alpha": float(alpha),
        "attempt_count": int(error.attempts["attempt"].nunique()) if "attempt" in error.attempts else 0,
        "final_test_accessed": False}, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return {"attempts": attempts_path, "failure": failure_path}
