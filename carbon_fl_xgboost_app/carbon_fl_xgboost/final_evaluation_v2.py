"""One-time, explicitly authorized evaluation of a frozen v2 model."""
from __future__ import annotations

import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
import xgboost as xgb

from .development_workflow import validate_frozen_artifact
from .evaluation import evaluate_multiclass, flatten_evaluation_metrics
from .experiment_execution_v2 import ExecutionV2Error
from .feature_schema import load_feature_schema, select_predictive_features
from .leakage_detector import assert_preprocessor_safe
from .preprocessing import prepare_project_feature_frame


def load_locked_test_frame(repo_root: Path, config: dict[str, Any], seed: int) -> pd.DataFrame:
    """The only v2 loader allowed to materialize test features."""
    registry = pd.read_csv(repo_root / config["split_registry"], low_memory=False)
    assignments = registry.loc[
        pd.to_numeric(registry["split_seed"], errors="raise").eq(seed)
        & registry["split"].eq("test"),
        ["project_group_id", "resolved_target_tier", "split"],
    ]
    if assignments.empty:
        raise ExecutionV2Error(f"No locked test assignments for seed {seed}")
    projects = pd.read_csv(repo_root / config["human_projects"], low_memory=False)
    frame = projects.drop(columns="resolved_target_tier").merge(
        assignments, on="project_group_id", how="inner", validate="one_to_one"
    )
    frame = prepare_project_feature_frame(frame)
    frame["y_encoded"] = pd.to_numeric(frame["resolved_target_tier"], errors="raise").astype(int) - 1
    if set(frame["split"]) != {"test"} or len(frame) != len(assignments):
        raise ExecutionV2Error("Locked final-test materialization failed reconciliation")
    return frame


def evaluate_frozen_v2(
    repo_root: Path, config: dict[str, Any], *, frozen_artifact: Path,
    output_directory: Path, authorization_token: str, experiment_id: str,
) -> dict[str, Path]:
    if authorization_token != "I_AUTHORIZE_ONE_TIME_FINAL_TEST_EVALUATION":
        raise PermissionError("Exact one-time final-test authorization token is required")
    if output_directory.exists():
        raise FileExistsError(f"Refusing to overwrite final evaluation: {output_directory}")
    if not experiment_id or any(character not in "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789-_" for character in experiment_id):
        raise ValueError("experiment_id must contain only letters, numbers, hyphens, and underscores")
    artifact = validate_frozen_artifact(frozen_artifact, repo_root=repo_root)
    trial = artifact.get("trial_config", {})
    run_config = trial.get("run_config", {})
    seed = int(run_config.get("seed", trial.get("seed", -1)))
    if seed not in config["seeds"]:
        raise ExecutionV2Error("Frozen artifact does not declare an approved v2 seed")
    test = load_locked_test_frame(repo_root, config, seed)
    schema = load_feature_schema(repo_root / config["feature_schema"])
    features = select_predictive_features(test, schema)
    preprocessor_path = repo_root / config["preprocessing_root"] / f"seed_{seed}" / "preprocessor.joblib"
    preprocessor = joblib.load(preprocessor_path); assert_preprocessor_safe(preprocessor)
    transformed = preprocessor.transform(features)
    model_path = Path(artifact["model_path"])
    if not model_path.is_absolute():
        model_path = repo_root / model_path
    if artifact["model_family"] == "federated_xgboost":
        model = xgb.Booster(); model.load_model(model_path)
        probabilities = np.asarray(model.predict(xgb.DMatrix(transformed)))
        predicted = probabilities.argmax(axis=1)
    else:
        model = joblib.load(model_path)
        predicted = np.asarray(model.predict(transformed)).astype(int)
    evaluation = evaluate_multiclass(test["y_encoded"].to_numpy(), predicted, label_format="encoded")
    output_directory.mkdir(parents=True, exist_ok=False)
    test_ids_hash = hashlib.sha256(("\n".join(sorted(test["project_group_id"].astype(str))) + "\n").encode()).hexdigest()
    payload = {
        "schema_version": "final_evaluation_v2", "experiment_id": experiment_id,
        "evaluated_at_utc": datetime.now(timezone.utc).isoformat(), "seed": seed,
        "dataset_version": config["dataset_version"], "protocol_version": config["protocol_version"],
        "model_family": artifact["model_family"], "scenario": artifact.get("scenario", "centralized_or_local"),
        "trial_configuration": trial,
        "model_sha256": artifact["model_sha256"], "preprocessor_path": str(preprocessor_path),
        "locked_test_rows": len(test), "locked_test_project_ids_sha256": test_ids_hash,
        "final_test_authorized": True, "metrics": evaluation,
    }
    result_path = output_directory / "final_test_result.json"
    result_path.write_text(json.dumps(payload, indent=2, sort_keys=True, allow_nan=False) + "\n", encoding="utf-8")
    flat_path = output_directory / "final_test_metrics.csv"
    pd.DataFrame([{**{"seed": seed, "model_family": artifact["model_family"]},
                   **flatten_evaluation_metrics(evaluation)}]).to_csv(flat_path, index=False)
    access_path = output_directory / "final_test_access_log.json"
    access_path.write_text(json.dumps({"authorized": True, "frozen_artifact": str(frozen_artifact.resolve()),
        "timestamp_utc": payload["evaluated_at_utc"], "test_ids_sha256": test_ids_hash},
        indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return {"result": result_path, "metrics_csv": flat_path, "access_log": access_path}
