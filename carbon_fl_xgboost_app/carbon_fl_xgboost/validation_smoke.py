"""Small validation-only pipeline checks using approved seed-specific artifacts."""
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

from .evaluation import evaluate_multiclass
from .feature_schema import load_feature_schema, select_predictive_features
from .federated_xgboost_strategies import validate_fair_strategy_pair, validate_multiclass_cyclic_model
from .leakage_detector import assert_no_feature_leakage, assert_preprocessor_safe
from .multiclass_fedxgb_bagging import _aggregate_multiclass_bagging
from .preprocessing import prepare_project_feature_frame
from .task import local_boost_full_model

AGENCIES = ("calyx", "bezero", "sylvera")


class ValidationSmokeError(ValueError):
    """Raised when a validation-only smoke contract is violated."""


def load_smoke_config(path: Path) -> dict[str, Any]:
    config = json.loads(path.read_text(encoding="utf-8"))
    if config.get("configuration_id") != "validation_smoke_seed42_v1":
        raise ValidationSmokeError("Unsupported smoke configuration")
    if config.get("seed") != 42 or config.get("final_test_access") is not False:
        raise ValidationSmokeError("Smoke execution must be seed 42 and prohibit final-test access")
    serialized = json.dumps(config).lower()
    forbidden_keys = ('"test_file"', '"test_path"', '"human_test"', '"final_test_file"')
    if any(key in serialized for key in forbidden_keys):
        raise ValidationSmokeError("Smoke configuration must not contain a final-test data path")
    if config.get("overwrite_allowed") is not False:
        raise ValidationSmokeError("Smoke outputs must refuse overwrite")
    return config


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _assert_human_role(frame: pd.DataFrame, role: str) -> None:
    if frame.empty:
        raise ValidationSmokeError(f"{role} is empty")
    if "dataset_kind" in frame and not frame["dataset_kind"].eq("human_only").all():
        raise ValidationSmokeError(f"{role} contains non-human dataset rows")
    for column in ("agency_name", "source_group", "label_source_type"):
        if column in frame and frame[column].fillna("").astype(str).str.contains(
            "cadt|pseudo", case=False, regex=True
        ).any():
            raise ValidationSmokeError(f"{role} contains CADT/pseudo provenance")
    if "split" in frame:
        expected = "validation" if role == "validation" else "train"
        if set(frame["split"].astype(str).str.lower()) != {expected}:
            raise ValidationSmokeError(f"{role} contains a non-{expected} split")


def _dmatrix(frame: pd.DataFrame, preprocessor, schema: dict[str, Any]) -> xgb.DMatrix:
    features = select_predictive_features(frame, schema)
    assert_no_feature_leakage(features.columns, stage="smoke_raw_predictive_inputs")
    labels = pd.to_numeric(frame["y_encoded"], errors="raise").astype(int).to_numpy()
    if not set(np.unique(labels)).issubset({0, 1, 2}):
        raise ValidationSmokeError("Smoke labels must be encoded 0/1/2")
    return xgb.DMatrix(preprocessor.transform(features), label=labels)


def _metrics(booster: xgb.Booster, validation: xgb.DMatrix) -> dict[str, Any]:
    probabilities = np.asarray(booster.predict(validation))
    predictions = probabilities.argmax(axis=1)
    return evaluate_multiclass(
        validation.get_label().astype(int), predictions, label_format="encoded"
    )


def _save_run(
    output: Path,
    booster: xgb.Booster,
    *,
    payload: dict[str, Any],
) -> None:
    if output.exists():
        raise FileExistsError(f"Refusing to overwrite smoke run: {output}")
    output.mkdir(parents=True, exist_ok=False)
    model_path = output / "model.json"
    booster.save_model(model_path)
    payload["model_sha256"] = _sha256(model_path)
    payload["final_test_loaded"] = False
    payload["status"] = "completed"
    (output / "result.json").write_text(
        json.dumps(payload, indent=2, sort_keys=True, allow_nan=False) + "\n",
        encoding="utf-8",
    )


def _load_frames(config: dict[str, Any], repo_root: Path):
    projects_path = repo_root / config["human_projects"]
    registry_path = repo_root / config["split_registry"]
    projects = pd.read_csv(projects_path, low_memory=False)
    registry_columns = ["split_seed", "project_group_id", "resolved_target_tier", "split"]
    registry = pd.read_csv(registry_path, usecols=registry_columns, low_memory=False)
    assignments = registry.loc[pd.to_numeric(registry["split_seed"]).eq(config["seed"])].copy()
    development = assignments.loc[assignments["split"].isin(["train", "validation"])].copy()
    development = development.drop(columns="split_seed")
    frame = projects.drop(columns="resolved_target_tier").merge(
        development, on="project_group_id", how="inner", validate="one_to_one"
    )
    frame = prepare_project_feature_frame(frame)
    frame["y_encoded"] = pd.to_numeric(frame["resolved_target_tier"], errors="raise").astype(int) - 1
    frame["has_human_rating"] = 1
    frame["has_cadt_predicted"] = 0
    frame["source_group"] = "human"
    centralized_train = frame.loc[frame["split"].eq("train")].copy()
    validation = frame.loc[frame["split"].eq("validation")].copy()
    clients: dict[str, pd.DataFrame] = {}
    agency_root = repo_root / config["agency_training_root"]
    for agency in AGENCIES:
        client = pd.read_csv(agency_root / config["agency_training_files"][agency], low_memory=False)
        clients[agency] = prepare_project_feature_frame(client)
    return centralized_train, validation, clients, projects_path, registry_path


def run_validation_smoke(config_path: Path, repo_root: Path, output_directory: Path) -> Path:
    config = load_smoke_config(config_path)
    if output_directory.exists():
        raise FileExistsError(f"Refusing to overwrite smoke suite: {output_directory}")
    schema = load_feature_schema(repo_root / config["feature_schema"])
    preprocessor_path = repo_root / config["preprocessor"]
    preprocessor = joblib.load(preprocessor_path)
    assert_preprocessor_safe(preprocessor)
    expected_inputs = schema["included_numeric"] + schema["included_categorical"]
    if list(preprocessor.feature_names_in_) != expected_inputs:
        raise ValidationSmokeError("Frozen preprocessor and finalized feature schema disagree")
    train, validation, clients, projects_path, registry_path = _load_frames(config, repo_root)
    _assert_human_role(train, "centralized_train")
    _assert_human_role(validation, "validation")
    for agency, frame in clients.items():
        _assert_human_role(frame, f"{agency}_train")
    train_groups = set(train["project_group_id"].astype(str))
    validation_groups = set(validation["project_group_id"].astype(str))
    if train_groups & validation_groups:
        raise ValidationSmokeError("Training and validation project groups overlap")
    for agency, frame in clients.items():
        if set(frame["project_group_id"].astype(str)) & validation_groups:
            raise ValidationSmokeError(f"{agency} training overlaps validation")

    output_directory.mkdir(parents=True, exist_ok=False)
    common = {
        "purpose": config["purpose"],
        "seed": 42,
        "dataset_version": config["dataset_version"],
        "feature_schema": config["feature_schema"],
        "preprocessor_path": config["preprocessor"],
        "preprocessor_sha256": _sha256(preprocessor_path),
        "human_projects_sha256": _sha256(projects_path),
        "split_registry_sha256": _sha256(registry_path),
        "evaluation_split": "human_validation_only",
        "validation_rows": len(validation),
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
    }
    params = dict(config["xgboost_parameters"])
    dtrain = _dmatrix(train, preprocessor, schema)
    dvalidation = _dmatrix(validation, preprocessor, schema)

    central = xgb.train(params, dtrain, num_boost_round=config["centralized_boosting_rounds"])
    _save_run(output_directory / "centralized_xgboost", central, payload={
        **common,
        "scenario": "centralized_human_only_smoke",
        "model": "xgboost",
        "training_rows": len(train),
        "boosting_rounds": config["centralized_boosting_rounds"],
        "validation_metrics": _metrics(central, dvalidation),
    })

    client_matrices = {
        agency: _dmatrix(frame, preprocessor, schema) for agency, frame in clients.items()
    }
    for agency in AGENCIES:
        local = xgb.train(
            params,
            client_matrices[agency],
            num_boost_round=config["local_boosting_rounds"],
        )
        _save_run(output_directory / f"local_{agency}_xgboost", local, payload={
            **common,
            "scenario": "local_agency_human_only_smoke",
            "agency": agency,
            "model": "xgboost",
            "training_rows": len(clients[agency]),
            "boosting_rounds": config["local_boosting_rounds"],
            "validation_metrics": _metrics(local, dvalidation),
        })

    plans = validate_fair_strategy_pair(
        local_boosting_rounds=config["federated_local_boosting_rounds_per_update"],
        comparison_cycles=config["federated_comparison_cycles"],
    )
    bagging_raw: bytes | None = None
    for agency in AGENCIES:
        update = xgb.train(
            params,
            client_matrices[agency],
            num_boost_round=config["federated_local_boosting_rounds_per_update"],
        )
        bagging_raw = _aggregate_multiclass_bagging(
            bagging_raw, bytes(update.save_raw("json"))
        )
    bagging = xgb.Booster(params=params)
    bagging.load_model(bytearray(bagging_raw))
    _save_run(output_directory / "scenario_a_fedxgb_bagging", bagging, payload={
        **common,
        "scenario": "scenario_a_human_only_smoke",
        "strategy": "fedxgb_bagging",
        "client_rows": {agency: len(clients[agency]) for agency in AGENCIES},
        "budget": plans["fedxgb_bagging"],
        "validation_metrics": _metrics(bagging, dvalidation),
    })

    cyclic: xgb.Booster | None = None
    for agency in AGENCIES:
        if cyclic is None:
            cyclic = xgb.train(
                params,
                client_matrices[agency],
                num_boost_round=config["federated_local_boosting_rounds_per_update"],
            )
        else:
            cyclic = local_boost_full_model(
                cyclic,
                config["federated_local_boosting_rounds_per_update"],
                client_matrices[agency],
            )
        validate_multiclass_cyclic_model(bytes(cyclic.save_raw("json")))
    _save_run(output_directory / "scenario_a_fedxgb_cyclic", cyclic, payload={
        **common,
        "scenario": "scenario_a_human_only_smoke",
        "strategy": "fedxgb_cyclic",
        "deterministic_client_order": list(AGENCIES),
        "client_rows": {agency: len(clients[agency]) for agency in AGENCIES},
        "budget": plans["fedxgb_cyclic"],
        "validation_metrics": _metrics(cyclic, dvalidation),
    })
    if plans["fedxgb_bagging"]["total_local_boosting_steps"] != plans["fedxgb_cyclic"]["total_local_boosting_steps"]:
        raise ValidationSmokeError("Federated smoke budgets are not comparable")
    summary = {
        **common,
        "runs": [
            "centralized_xgboost",
            "local_calyx_xgboost",
            "local_bezero_xgboost",
            "local_sylvera_xgboost",
            "scenario_a_fedxgb_bagging",
            "scenario_a_fedxgb_cyclic",
        ],
        "federated_budget_comparison": plans,
        "comparable_total_local_boosting_steps": True,
        "final_test_loaded": False,
    }
    (output_directory / "smoke_summary.json").write_text(
        json.dumps(summary, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    return output_directory
