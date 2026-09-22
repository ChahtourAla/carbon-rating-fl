"""Validated, non-overwriting experiment-result records."""
from __future__ import annotations

import importlib.metadata
import json
import platform
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from .evaluation import flatten_evaluation_metrics
from .feature_schema import REPO_ROOT
from .output_layout import git_provenance, require_absent, reserve_run_directory, safe_experiment_id

DEFAULT_SCHEMA = REPO_ROOT / "configs" / "experiment_result_schema_v1.json"


class ExperimentResultError(ValueError):
    pass


def load_result_schema(path: Path = DEFAULT_SCHEMA) -> dict[str, Any]:
    schema = json.loads(path.read_text(encoding="utf-8"))
    if schema.get("schema_version") != "1.0" or schema.get("result_schema_version") != "experiment_result_v1":
        raise ExperimentResultError("Unsupported experiment-result schema")
    if schema.get("overwrite_allowed") is not False:
        raise ExperimentResultError("Experiment-result schema must prohibit overwrites")
    return schema


def software_versions() -> dict[str, str | None]:
    packages = ["numpy", "pandas", "scikit-learn", "xgboost", "flwr"]
    versions: dict[str, str | None] = {"python": platform.python_version()}
    for package in packages:
        try:
            versions[package] = importlib.metadata.version(package)
        except importlib.metadata.PackageNotFoundError:
            versions[package] = None
    return versions


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat().replace("+00:00", "Z")


def _valid_timestamp(value: object) -> bool:
    if not isinstance(value, str):
        return False
    try:
        parsed = datetime.fromisoformat(value.replace("Z", "+00:00"))
    except ValueError:
        return False
    return parsed.tzinfo is not None and parsed.utcoffset() == timezone.utc.utcoffset(parsed)


def _validate_evaluation(value: object, name: str) -> None:
    if value is None:
        return
    if not isinstance(value, dict):
        raise ExperimentResultError(f"{name} must be null or a structured evaluation object")
    required = {"evaluation_version", "label_order", "sample_count", "metrics", "per_tier", "confusion_matrix", "conditions"}
    if missing := required - set(value):
        raise ExperimentResultError(f"{name} is missing fields: {sorted(missing)}")
    try:
        flatten_evaluation_metrics(value)
    except (KeyError, TypeError, ValueError) as exc:
        raise ExperimentResultError(f"{name} is not a valid common evaluation result: {exc}") from exc


def _validate_counts(result: dict[str, Any], schema: dict[str, Any]) -> None:
    counts = result["split_counts"]
    distributions = result["class_distributions"]
    if not isinstance(counts, dict) or not isinstance(distributions, dict):
        raise ExperimentResultError("split_counts and class_distributions must be objects")
    for split in schema["required_splits"]:
        if split not in counts or split not in distributions:
            raise ExperimentResultError(f"Missing required split count/distribution: {split}")
    if set(counts) != set(distributions):
        raise ExperimentResultError("split_counts and class_distributions must describe the same splits")
    for split, count in counts.items():
        if not isinstance(count, int) or isinstance(count, bool) or count < 0:
            raise ExperimentResultError(f"Invalid split count for {split}: {count!r}")
        distribution = distributions[split]
        if not isinstance(distribution, dict) or set(distribution) != set(schema["class_order"]):
            raise ExperimentResultError(f"Class distribution for {split} must contain exactly {schema['class_order']}")
        if any(not isinstance(value, int) or isinstance(value, bool) or value < 0 for value in distribution.values()):
            raise ExperimentResultError(f"Class distribution for {split} contains invalid counts")
        if sum(distribution.values()) != count:
            raise ExperimentResultError(f"Class distribution for {split} does not sum to split count {count}")


def validate_experiment_result(result: dict[str, Any], schema: dict[str, Any] | None = None) -> dict[str, Any]:
    schema = schema or load_result_schema()
    if not isinstance(result, dict):
        raise ExperimentResultError("Experiment result must be an object")
    if missing := set(schema["required_fields"]) - set(result):
        raise ExperimentResultError(f"Experiment result is missing fields: {sorted(missing)}")
    if result["result_schema_version"] != schema["result_schema_version"]:
        raise ExperimentResultError("Result schema version mismatch")
    if result["experiment_id"] != safe_experiment_id(result["experiment_id"]):
        raise ExperimentResultError("experiment_id must already be filesystem-safe")
    if not _valid_timestamp(result["timestamp_utc"]):
        raise ExperimentResultError("timestamp_utc must be an ISO-8601 UTC timestamp")
    git = result["git"]
    if not isinstance(git, dict) or set(git) != {"commit", "dirty"} or not isinstance(git["dirty"], (bool, type(None))):
        raise ExperimentResultError("git must contain commit and boolean/null dirty status")
    if git["commit"] is not None and not isinstance(git["commit"], str):
        raise ExperimentResultError("git.commit must be a string or null when Git is unavailable")
    dataset = result["dataset"]
    if not isinstance(dataset, dict) or set(dataset) != {"version", "sha256"}:
        raise ExperimentResultError("dataset must contain version and sha256")
    if not isinstance(dataset["version"], str) or not dataset["version"].strip():
        raise ExperimentResultError("dataset version is required")
    if not isinstance(dataset["sha256"], str) or len(dataset["sha256"]) != 64 or any(c not in "0123456789abcdef" for c in dataset["sha256"].lower()):
        raise ExperimentResultError("dataset sha256 must be a 64-character hexadecimal digest")
    configuration = result["configuration"]
    if not isinstance(configuration, dict) or set(configuration) != {"path", "resolved"} or not isinstance(configuration["path"], str) or not isinstance(configuration["resolved"], dict):
        raise ExperimentResultError("configuration must contain path and resolved object")
    if not isinstance(result["seed"], int) or isinstance(result["seed"], bool):
        raise ExperimentResultError("seed must be an integer")
    for field in ("protocol_version", "scenario", "model", "cadt_policy"):
        if not isinstance(result[field], str) or not result[field].strip():
            raise ExperimentResultError(f"{field} must be a non-empty string")
    if result["client_count"] is not None and (not isinstance(result["client_count"], int) or isinstance(result["client_count"], bool) or result["client_count"] < 1):
        raise ExperimentResultError("client_count must be null or a positive integer")
    if result["partition"] not in schema["partitions"]:
        raise ExperimentResultError(f"Unsupported partition: {result['partition']!r}")
    alpha = result["dirichlet_alpha"]
    if result["partition"] == "dirichlet":
        if not isinstance(alpha, (int, float)) or isinstance(alpha, bool) or alpha <= 0:
            raise ExperimentResultError("Dirichlet runs require a positive dirichlet_alpha")
    elif alpha is not None:
        raise ExperimentResultError("dirichlet_alpha must be null unless partition=dirichlet")
    if result["teacher_type"] is not None and not isinstance(result["teacher_type"], str):
        raise ExperimentResultError("teacher_type must be null or a string")
    if not isinstance(result["hyperparameters"], dict):
        raise ExperimentResultError("hyperparameters must be an object")
    _validate_counts(result, schema)
    _validate_evaluation(result["validation_metrics"], "validation_metrics")
    _validate_evaluation(result["final_test_metrics"], "final_test_metrics")
    authorization = result["final_test_authorization"]
    if not isinstance(authorization, dict) or set(authorization) != {"authorized", "frozen_configuration_path", "authorized_at_utc"}:
        raise ExperimentResultError("final_test_authorization has invalid structure")
    if not isinstance(authorization["authorized"], bool):
        raise ExperimentResultError("final_test_authorization.authorized must be boolean")
    if result["final_test_metrics"] is not None:
        if not authorization["authorized"] or not authorization["frozen_configuration_path"] or not _valid_timestamp(authorization["authorized_at_utc"]):
            raise ExperimentResultError("Final-test metrics require recorded frozen-configuration authorization")
    elif authorization["authorized"]:
        raise ExperimentResultError("Final-test authorization cannot be true when final_test_metrics is null")
    elif authorization["frozen_configuration_path"] is not None or authorization["authorized_at_utc"] is not None:
        raise ExperimentResultError("Unauthorized final-test records cannot retain authorization metadata")
    artifacts = result["artifacts"]
    if not isinstance(artifacts, dict) or set(artifacts) != {"model_path", "preprocessor_path"}:
        raise ExperimentResultError("artifacts must contain model_path and preprocessor_path")
    if any(value is not None and not isinstance(value, str) for value in artifacts.values()):
        raise ExperimentResultError("Artifact paths must be strings or null")
    runtime = result["runtime"]
    if not isinstance(runtime, dict) or set(runtime) != {"started_at_utc", "finished_at_utc", "duration_seconds"}:
        raise ExperimentResultError("runtime has invalid structure")
    if not _valid_timestamp(runtime["started_at_utc"]) or not _valid_timestamp(runtime["finished_at_utc"]):
        raise ExperimentResultError("runtime timestamps must be ISO-8601 UTC")
    if not isinstance(runtime["duration_seconds"], (int, float)) or isinstance(runtime["duration_seconds"], bool) or runtime["duration_seconds"] < 0:
        raise ExperimentResultError("runtime.duration_seconds must be non-negative")
    if not isinstance(result["software_versions"], dict) or "python" not in result["software_versions"]:
        raise ExperimentResultError("software_versions must include Python")
    if result["status"] not in schema["statuses"]:
        raise ExperimentResultError(f"Unsupported status: {result['status']!r}")
    if result["status"] == "completed" and result["error"] is not None:
        raise ExperimentResultError("Completed results cannot contain error details")
    if result["status"] == "completed" and result["validation_metrics"] is None:
        raise ExperimentResultError("Completed results must contain validation metrics")
    if result["status"] == "completed" and any(not artifacts[name] for name in ("model_path", "preprocessor_path")):
        raise ExperimentResultError("Completed results must record model and preprocessor paths")
    if result["status"] == "failed":
        error = result["error"]
        if not isinstance(error, dict) or not isinstance(error.get("type"), str) or not isinstance(error.get("message"), str):
            raise ExperimentResultError("Failed results require error type and message")
    try:
        json.dumps(result, allow_nan=False)
    except (TypeError, ValueError) as exc:
        raise ExperimentResultError(f"Result is not strict JSON data: {exc}") from exc
    return result


def build_experiment_result(
    *,
    experiment_id: str,
    dataset_version: str,
    dataset_sha256: str,
    protocol_version: str,
    configuration_path: str,
    resolved_configuration: dict[str, Any],
    seed: int,
    scenario: str,
    model: str,
    client_count: int | None,
    partition: str,
    dirichlet_alpha: float | None,
    cadt_policy: str,
    teacher_type: str | None,
    hyperparameters: dict[str, Any],
    split_counts: dict[str, int],
    class_distributions: dict[str, dict[str, int]],
    validation_metrics: dict[str, Any] | None,
    final_test_metrics: dict[str, Any] | None,
    final_test_authorization: dict[str, Any],
    model_path: str | None,
    preprocessor_path: str | None,
    started_at_utc: str,
    finished_at_utc: str,
    duration_seconds: float,
    status: str,
    error: dict[str, Any] | None,
    repo_root: Path = REPO_ROOT,
) -> dict[str, Any]:
    provenance = git_provenance(repo_root)
    result = {
        "result_schema_version": "experiment_result_v1",
        "experiment_id": safe_experiment_id(experiment_id),
        "timestamp_utc": utc_now(),
        "git": {"commit": provenance["git_commit"], "dirty": provenance["git_dirty"]},
        "dataset": {"version": dataset_version, "sha256": dataset_sha256.lower()},
        "protocol_version": protocol_version,
        "configuration": {"path": configuration_path, "resolved": resolved_configuration},
        "seed": seed, "scenario": scenario, "model": model, "client_count": client_count,
        "partition": partition, "dirichlet_alpha": dirichlet_alpha, "cadt_policy": cadt_policy,
        "teacher_type": teacher_type, "hyperparameters": hyperparameters,
        "split_counts": split_counts, "class_distributions": class_distributions,
        "validation_metrics": validation_metrics, "final_test_metrics": final_test_metrics,
        "final_test_authorization": final_test_authorization,
        "artifacts": {"model_path": model_path, "preprocessor_path": preprocessor_path},
        "runtime": {"started_at_utc": started_at_utc, "finished_at_utc": finished_at_utc, "duration_seconds": duration_seconds},
        "software_versions": software_versions(), "status": status, "error": error,
    }
    return validate_experiment_result(result)


def reserve_result_directory(project_root: Path, experiment_id: str, *, requested_path: Path | None = None) -> Path:
    return reserve_run_directory(project_root, experiment_id, requested_path=requested_path, repo_root=project_root.parent)


def save_experiment_result(result: dict[str, Any], run_directory: Path, schema: dict[str, Any] | None = None) -> Path:
    schema = schema or load_result_schema()
    validate_experiment_result(result, schema)
    if not (run_directory / "provenance.json").is_file():
        raise ExperimentResultError("Result directory must be reserved and contain provenance.json")
    output = run_directory / schema["result_filename"]
    require_absent(output)
    with output.open("x", encoding="utf-8") as handle:
        json.dump(result, handle, indent=2, sort_keys=True, allow_nan=False)
        handle.write("\n")
    return output
