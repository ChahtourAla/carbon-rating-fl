"""Validation-only selection, configuration freezing, and final-test authorization."""

from __future__ import annotations

import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
REPO_ROOT = PROJECT_ROOT.parent
DEFAULT_CONFIG = REPO_ROOT / "configs" / "development_workflow_v1.json"


class WorkflowGateError(ValueError):
    pass


def load_workflow_config(path: Path = DEFAULT_CONFIG) -> dict[str, Any]:
    from .embedded_deployment_config import enabled
    if enabled() and path == DEFAULT_CONFIG and not path.is_file():
        from .embedded_deployment_config import CONFIGS
        config = CONFIGS["development_workflow_v1"]
    else:
        config = json.loads(path.read_text(encoding="utf-8"))
    if config.get("schema_version") != "1.0" or config.get("stages") != ["prepare_data", "tune", "freeze", "final_test"]:
        raise WorkflowGateError("Development workflow must define the four ordered stages")
    return config


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def reject_test_metrics(columns: list[str] | pd.Index, config: dict[str, Any] | None = None) -> None:
    config = config or load_workflow_config()
    forbidden = [str(column) for column in columns if any(pattern in str(column).lower() for pattern in config["forbidden_development_metric_patterns"])]
    if forbidden:
        raise WorkflowGateError(f"Development data contains forbidden final-test fields: {sorted(forbidden)}")


def select_validation_only_trial(summary: pd.DataFrame, config: dict[str, Any] | None = None) -> dict[str, Any]:
    config = config or load_workflow_config()
    reject_test_metrics(summary.columns, config)
    required = {"trial_id", "status", "best_val_f1_macro", "best_val_accuracy"}
    if missing := required - set(summary.columns):
        raise WorkflowGateError(f"Tuning summary lacks validation-selection fields: {sorted(missing)}")
    eligible = summary.loc[summary["status"] == "ok"].dropna(subset=["best_val_f1_macro"]).copy()
    if eligible.empty:
        raise WorkflowGateError("No successful validation-only trial is available to freeze")
    selected = eligible.sort_values(["best_val_f1_macro", "best_val_accuracy", "trial_id"], ascending=[False, False, True], kind="stable").iloc[0]
    return selected.to_dict()


def freeze_configuration(tuning_dir: Path, output_dir: Path, config: dict[str, Any] | None = None) -> Path:
    config = config or load_workflow_config()
    if output_dir.exists():
        raise FileExistsError(f"Refusing to overwrite frozen-configuration directory: {output_dir}")
    summary_path = tuning_dir / "summary.csv"
    if not summary_path.is_file():
        raise FileNotFoundError(f"Missing tuning summary: {summary_path}")
    selected = select_validation_only_trial(pd.read_csv(summary_path), config)
    trial_id = int(selected["trial_id"])
    trial_dir = tuning_dir / f"trial_{trial_id:04d}"
    model_path = trial_dir / "candidate_model.json"
    trial_config_path = trial_dir / "trial_config.json"
    if not model_path.is_file() or not trial_config_path.is_file():
        raise FileNotFoundError("Selected trial lacks candidate_model.json or trial_config.json")
    trial_config = json.loads(trial_config_path.read_text(encoding="utf-8"))
    reject_test_metrics(list(selected), config)
    output_dir.mkdir(parents=True, exist_ok=False)
    relative_model = model_path.resolve().relative_to(REPO_ROOT.resolve()).as_posix()
    artifact = {
        "artifact_schema_version": "1.0",
        "workflow_version": config["workflow_version"],
        "status": "frozen",
        "frozen_at_utc": datetime.now(timezone.utc).isoformat(),
        "selection_metric": config["selection_metric"],
        "selection_direction": config["selection_direction"],
        "tie_breakers": config["tie_breakers"],
        "selected_trial_id": trial_id,
        "selected_validation_metrics": {"best_val_f1_macro": float(selected["best_val_f1_macro"]), "best_val_accuracy": float(selected["best_val_accuracy"])},
        "model_path": relative_model,
        "model_sha256": sha256_file(model_path),
        "trial_config": trial_config,
        "source_tuning_summary": summary_path.resolve().relative_to(REPO_ROOT.resolve()).as_posix(),
        "final_test_evaluated": False,
    }
    artifact_path = output_dir / config["frozen_artifact_name"]
    artifact_path.write_text(json.dumps(artifact, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return artifact_path


def validate_frozen_artifact(path: Path, repo_root: Path = REPO_ROOT) -> dict[str, Any]:
    if not path.is_file():
        raise WorkflowGateError(f"Frozen configuration artifact does not exist: {path}")
    artifact = json.loads(path.read_text(encoding="utf-8"))
    if artifact.get("status") != "frozen" or artifact.get("artifact_schema_version") != "1.0":
        raise WorkflowGateError("Final-test evaluation requires a schema-1.0 artifact with status=frozen")
    reject_test_metrics(list(artifact.get("selected_validation_metrics", {})))
    model_path = repo_root / artifact.get("model_path", "")
    if not model_path.is_file() or sha256_file(model_path) != artifact.get("model_sha256"):
        raise WorkflowGateError("Frozen model is missing or its SHA-256 hash changed")
    return artifact


def authorize_test_loader(path: Path, requested: dict[str, str], repo_root: Path = REPO_ROOT) -> dict[str, Any]:
    artifact = validate_frozen_artifact(path, repo_root)
    run_config = artifact.get("trial_config", {}).get("run_config", {})
    mismatches = {name: (str(run_config.get(key, default)), str(requested[name])) for name, key, default in [("partition_type", "partition-type", "iid"), ("active_agencies", "active-agencies", "all"), ("agency_test_scope", "agency-test-scope", "selected"), ("agency_data_mode", "agency-data-mode", "default")] if str(run_config.get(key, default)) != str(requested[name])}
    if mismatches:
        raise WorkflowGateError(f"Final-test request differs from frozen configuration: {mismatches}")
    return artifact
