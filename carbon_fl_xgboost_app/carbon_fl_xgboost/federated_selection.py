"""Validation-only selection and freezing for a completed federated run."""
from __future__ import annotations

import csv
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import xgboost as xgb

from .development_workflow import reject_test_metrics, sha256_file, validate_frozen_artifact
from .feature_schema import REPO_ROOT
from .output_layout import require_absent

DEFAULT_CONFIG = REPO_ROOT / "configs" / "federated_model_selection_v1.json"


class FederatedSelectionError(ValueError):
    pass


def load_federated_selection_config(path: Path = DEFAULT_CONFIG) -> dict[str, Any]:
    from .embedded_deployment_config import enabled
    if enabled() and path == DEFAULT_CONFIG and not path.is_file():
        from .embedded_deployment_config import CONFIGS
        config = CONFIGS["federated_model_selection_v1"]
    else:
        config = json.loads(path.read_text(encoding="utf-8"))
    if config.get("schema_version") != "1.0" or config.get("selection_metric") != "val_f1_macro":
        raise FederatedSelectionError("Unsupported federated selection configuration")
    policy = config.get("data_policy", {})
    if policy.get("round_evaluation") != "centralized_human_validation_only":
        raise FederatedSelectionError("Federated round selection requires centralized human validation")
    if policy.get("final_test_access") is not False or policy.get("test_metrics_in_selection") is not False:
        raise FederatedSelectionError("Federated development configuration permits final-test access")
    if config.get("outputs", {}).get("overwrite_allowed") is not False:
        raise FederatedSelectionError("Federated selection outputs must prohibit overwrites")
    return config


def select_best_validation_round(history: list[dict[str, Any]]) -> dict[str, Any]:
    if not history:
        raise FederatedSelectionError("Cannot select a federated model without validation history")
    all_keys = sorted({str(key) for row in history for key in row})
    reject_test_metrics(all_keys)
    required = {"round", "val_f1_macro", "val_accuracy"}
    rows: list[dict[str, Any]] = []
    for row in history:
        if missing := required - set(row):
            raise FederatedSelectionError(f"Validation history row is missing: {sorted(missing)}")
        try:
            normalized = dict(row)
            normalized["round"] = int(row["round"])
            normalized["val_f1_macro"] = float(row["val_f1_macro"])
            normalized["val_accuracy"] = float(row["val_accuracy"])
        except (TypeError, ValueError) as exc:
            raise FederatedSelectionError(f"Invalid validation history row: {row}") from exc
        if normalized["round"] < 1:
            continue
        rows.append(normalized)
    if not rows:
        raise FederatedSelectionError("No trained round has usable validation metrics")
    return sorted(rows, key=lambda row: (-row["val_f1_macro"], -row["val_accuracy"], row["round"]))[0]


def persist_and_freeze_federated_run(
    *, run_directory: Path, best_booster: xgb.Booster, history: list[dict[str, Any]],
    resolved_run_config: dict[str, Any], best_round: int, scenario: str,
    repo_root: Path = REPO_ROOT, selection_config: dict[str, Any] | None = None,
    common_history: list[dict[str, Any]] | None = None,
    strict_improvement_delta: float | None = None,
) -> dict[str, Path]:
    config = selection_config or load_federated_selection_config()
    reject_test_metrics(list(resolved_run_config))
    selected = select_best_validation_round(history)
    tie_breakers = ["val_accuracy", "earliest_round"]
    artifact_tie_breakers = ["accuracy", "earliest_round"]
    if strict_improvement_delta is not None:
        if strict_improvement_delta < 0:
            raise FederatedSelectionError("Strict improvement delta must be nonnegative")
        selected = None
        for row in sorted(history, key=lambda item: int(item["round"])):
            if int(row["round"]) < 1:
                continue
            if selected is None or float(row["val_f1_macro"]) > float(selected["val_f1_macro"]) + strict_improvement_delta:
                selected = row
        if selected is None:
            raise FederatedSelectionError("No trained round has usable validation metrics")
        tie_breakers = ["earliest_strict_improvement"]
        artifact_tie_breakers = ["earliest_strict_improvement"]
    if int(selected["round"]) != int(best_round):
        raise FederatedSelectionError(
            f"Preserved best model round {best_round} disagrees with validation-selected round {selected['round']}"
        )
    outputs = config["outputs"]
    model_path = run_directory / outputs["best_model"]
    csv_path = run_directory / outputs["per_round_csv"]
    json_path = run_directory / outputs["per_round_json"]
    selected_path = run_directory / outputs["selected_configuration"]
    trial_path = run_directory / outputs["trial_configuration"]
    frozen_dir = run_directory / outputs["frozen_directory"]
    frozen_path = frozen_dir / outputs["frozen_artifact"]
    require_absent(model_path, csv_path, json_path, selected_path, trial_path, frozen_dir)
    best_booster.save_model(model_path)
    fieldnames = ["round", "val_accuracy", "val_f1_macro", "val_f1_weighted"]
    with csv_path.open("x", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames, extrasaction="ignore")
        writer.writeheader(); writer.writerows(history)
    json_path.write_text(json.dumps(common_history if common_history is not None else history,
        indent=2, sort_keys=True, allow_nan=False) + "\n", encoding="utf-8")
    selected_payload = {
        "selection_source": "centralized_human_validation_only", "selection_metric": "val_f1_macro",
        "tie_breakers": tie_breakers, "best_round": int(best_round),
        "selected_validation_metrics": selected, "resolved_run_config": resolved_run_config,
        "final_test_accessed": False,
    }
    selected_path.write_text(json.dumps(selected_payload, indent=2, sort_keys=True, allow_nan=False) + "\n", encoding="utf-8")
    trial_payload = {"workflow_stage": "tune", "scenario": scenario, "run_config": resolved_run_config,
        "selection_metric": "val_f1_macro", "best_round": int(best_round)}
    trial_path.write_text(json.dumps(trial_payload, indent=2, sort_keys=True, allow_nan=False) + "\n", encoding="utf-8")
    try:
        stored_model_path = model_path.resolve().relative_to(repo_root.resolve()).as_posix()
        stored_summary_path = csv_path.resolve().relative_to(repo_root.resolve()).as_posix()
    except ValueError:
        stored_model_path = str(model_path.resolve()); stored_summary_path = str(csv_path.resolve())
    frozen_dir.mkdir(exist_ok=False)
    artifact = {
        "artifact_schema_version": "1.0", "workflow_version": "development_workflow_v1",
        "model_family": "federated_xgboost", "scenario": scenario, "status": "frozen",
        "frozen_at_utc": datetime.now(timezone.utc).isoformat(), "selection_metric": "macro_f1",
        "selection_direction": "maximize", "tie_breakers": artifact_tie_breakers,
        "selected_trial_id": None, "best_round": int(best_round),
        "selected_validation_metrics": selected, "model_path": stored_model_path,
        "model_sha256": sha256_file(model_path), "trial_config": trial_payload,
        "source_tuning_summary": stored_summary_path, "final_test_evaluated": False,
    }
    frozen_path.write_text(json.dumps(artifact, indent=2, sort_keys=True, allow_nan=False) + "\n", encoding="utf-8")
    validate_frozen_artifact(frozen_path, repo_root=repo_root)
    return {"model": model_path, "history_csv": csv_path, "history_json": json_path,
        "selected_configuration": selected_path, "trial_configuration": trial_path,
        "frozen_configuration": frozen_path}
