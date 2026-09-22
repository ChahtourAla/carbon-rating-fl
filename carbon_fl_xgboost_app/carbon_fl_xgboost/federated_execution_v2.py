"""Deterministic validation-only federated XGBoost execution on approved v2 data."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
import xgboost as xgb
from sklearn.utils.class_weight import compute_class_weight

from .controlled_dirichlet_partition import build_controlled_dirichlet_partitions
from .controlled_iid_partition import build_controlled_iid_partitions
from .evaluation import evaluate_multiclass
from .experiment_execution_v2 import (
    ExecutionV2Error,
    load_agency_training_frame,
    load_development_frames,
)
from .feature_schema import load_feature_schema, select_predictive_features
from .federated_selection import persist_and_freeze_federated_run
from .federated_xgboost_strategies import validate_fair_strategy_pair
from .multiclass_fedxgb_bagging import _aggregate_multiclass_bagging
from .task import local_boost_and_slice, local_boost_full_model
from .scenario_b import load_scenario_b_data, load_scenario_b_validation


def _hash_values(values) -> str:
    text = "\n".join(sorted(str(value) for value in values)) + "\n"
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _dmatrix(frame: pd.DataFrame, preprocessor, schema: dict[str, Any],
             class_weights: dict[int, float] | None = None) -> xgb.DMatrix:
    labels = pd.to_numeric(frame["y_encoded"], errors="raise").astype(int).to_numpy()
    weights = None if class_weights is None else np.asarray(
        [class_weights[int(label)] for label in labels], dtype=float
    )
    return xgb.DMatrix(preprocessor.transform(select_predictive_features(frame, schema)),
                       label=labels, weight=weights)


def _global_class_weights(clients: dict[int, pd.DataFrame], policy: str) -> dict[int, float] | None:
    """Compute one shared weighting map from federated human training labels only."""
    if policy == "none":
        return None
    supported = {"global_balanced": 1.0, "global_balanced_power_0.25": 0.25,
                 "global_balanced_power_0.5": 0.5, "global_balanced_power_0.75": 0.75}
    if policy not in supported:
        raise ExecutionV2Error(f"Unsupported federated training_weight_policy: {policy}")
    labels = np.concatenate([
        pd.to_numeric(frame["y_encoded"], errors="raise").astype(int).to_numpy()
        for frame in clients.values()
    ])
    classes = np.unique(labels)
    if set(classes) != {0, 1, 2}:
        raise ExecutionV2Error("Global balanced weighting requires all three tiers in the training pool")
    values = compute_class_weight(class_weight="balanced", classes=classes, y=labels)
    if policy != "global_balanced":
        values = np.power(values, supported[policy]); values = values / values.mean()
    return {int(label): float(weight) for label, weight in zip(classes, values)}


def _client_order(client_ids, *, cycle: int, seed: int, policy: str) -> list[int]:
    ordered = sorted(int(value) for value in client_ids)
    if policy == "fixed":
        return ordered
    if policy != "rotating":
        raise ExecutionV2Error(f"Unsupported cyclic_client_order: {policy}")
    offset = (int(seed) + int(cycle) - 1) % len(ordered)
    return ordered[offset:] + ordered[:offset]


def _validation_metrics(booster: xgb.Booster, validation: xgb.DMatrix) -> tuple[dict[str, Any], dict[str, float]]:
    probabilities = np.asarray(booster.predict(validation))
    predictions = probabilities.argmax(axis=1)
    common = evaluate_multiclass(validation.get_label().astype(int), predictions, label_format="encoded")
    flat = {
        "val_accuracy": common["metrics"]["accuracy"],
        "val_f1_macro": common["metrics"]["macro_f1"],
        "val_f1_weighted": common["metrics"]["weighted_f1"],
    }
    return common, flat


def _controlled_clients(
    repo_root: Path, config: dict[str, Any], train: pd.DataFrame,
    validation: pd.DataFrame, seed: int, partition: str, alpha: float | None,
) -> tuple[dict[int, pd.DataFrame], dict[str, Any]]:
    if partition == "iid":
        clients, _, summary = build_controlled_iid_partitions(train, seed=seed)
        return clients, summary
    registry = pd.read_csv(
        repo_root / config["split_registry"],
        usecols=["split_seed", "project_group_id", "split"],
    )
    locked_ids = registry.loc[
        pd.to_numeric(registry["split_seed"]).eq(seed) & registry["split"].eq("test"),
        "project_group_id",
    ]
    preprocessor_path = repo_root / config["preprocessing_root"] / f"seed_{seed}" / "preprocessor.joblib"
    context = {
        "validation_ids_sha256": _hash_values(validation["project_group_id"]),
        "locked_test_ids_sha256": _hash_values(locked_ids),
        "model_family": "multiclass_xgboost",
        "feature_pipeline_sha256": hashlib.sha256(preprocessor_path.read_bytes()).hexdigest(),
        "training_policy_sha256": hashlib.sha256(
            json.dumps(config["federated"], sort_keys=True).encode("utf-8")
        ).hexdigest(),
    }
    clients, _, _, _, summary = build_controlled_dirichlet_partitions(
        train, seed=seed, alpha=float(alpha), control_context=context
    )
    return clients, summary


def build_federated_clients_v2(
    repo_root: Path, config: dict[str, Any], *, seed: int,
    partition: str, alpha: float | None,
) -> tuple[dict[int, pd.DataFrame], pd.DataFrame, dict[str, Any]]:
    train, validation = load_development_frames(repo_root, config, seed)
    if partition == "agency":
        clients = {
            index: load_agency_training_frame(repo_root, config, seed, agency)[0]
            for index, agency in enumerate(config["agencies"])
        }
        summary = {"partition_type": "agency", "client_count": 3,
                   "clients": [{"client_id": key, "sample_count": len(value)}
                               for key, value in clients.items()]}
    elif partition in {"iid", "dirichlet"}:
        if partition == "dirichlet" and alpha not in config["federated"]["dirichlet_alphas"]:
            raise ExecutionV2Error("Dirichlet alpha must be 1.0, 0.5, or 0.1")
        clients, summary = _controlled_clients(
            repo_root, config, train, validation, seed, partition, alpha
        )
    else:
        raise ExecutionV2Error(f"Unsupported federated partition: {partition}")
    validation_ids = set(validation["project_group_id"].astype(str))
    if any(set(frame["project_group_id"].astype(str)) & validation_ids for frame in clients.values()):
        raise ExecutionV2Error("Federated training client overlaps human validation")
    return clients, validation, summary


def run_federated_v2(
    repo_root: Path, config: dict[str, Any], *, seed: int, strategy: str,
    partition: str, alpha: float | None, output: Path,
    scenario_a_bundle: Path | None = None,
) -> dict[str, Path]:
    if output.exists():
        raise FileExistsError(f"Refusing to overwrite federated v2 run: {output}")
    policy = config["federated"]
    if strategy not in policy["strategies"]:
        raise ExecutionV2Error(f"Unsupported strategy: {strategy}")
    if partition == "agency" and (scenario_a_bundle is None or not scenario_a_bundle.is_dir()):
        raise ExecutionV2Error("Agency Scenario A requires an existing --scenario-a-bundle")
    clients, validation, partition_summary = build_federated_clients_v2(
        repo_root, config, seed=seed, partition=partition, alpha=alpha
    )
    output.mkdir(parents=True, exist_ok=False)
    preprocessor_path = repo_root / config["preprocessing_root"] / f"seed_{seed}" / "preprocessor.joblib"
    preprocessor = joblib.load(preprocessor_path)
    schema = load_feature_schema(repo_root / config["feature_schema"])
    weight_policy = str(policy.get("training_weight_policy", "none"))
    class_weights = _global_class_weights(clients, weight_policy)
    matrices = {key: _dmatrix(frame, preprocessor, schema, class_weights) for key, frame in clients.items()}
    dvalidation = _dmatrix(validation, preprocessor, schema)
    params = dict(policy["parameters"])
    params["seed"] = seed
    cycles = int(policy["comparison_cycles"])
    local_rounds = int(policy["local_boosting_rounds"])
    fair = validate_fair_strategy_pair(
        local_boosting_rounds=local_rounds, comparison_cycles=cycles
    )
    history: list[dict[str, Any]] = []
    common_history: list[dict[str, Any]] = []
    best_raw: bytes | None = None
    best_score = -1.0
    best_round = 0
    stale = 0
    global_raw: bytes | None = None
    for cycle in range(1, cycles + 1):
        if strategy == "fedxgb_bagging":
            next_raw = global_raw
            for client_id in sorted(matrices):
                if global_raw is None:
                    update = xgb.train(params, matrices[client_id], num_boost_round=local_rounds)
                else:
                    base = xgb.Booster(params=params)
                    base.load_model(bytearray(global_raw))
                    update = local_boost_and_slice(base, local_rounds, matrices[client_id])
                next_raw = _aggregate_multiclass_bagging(
                    next_raw, bytes(update.save_raw("json"))
                )
            global_raw = next_raw
        else:
            for client_id in _client_order(matrices, cycle=cycle, seed=seed,
                                           policy=str(policy.get("cyclic_client_order", "fixed"))):
                if global_raw is None:
                    model = xgb.train(params, matrices[client_id], num_boost_round=local_rounds)
                else:
                    model = xgb.Booster(params=params)
                    model.load_model(bytearray(global_raw))
                    model = local_boost_full_model(model, local_rounds, matrices[client_id])
                global_raw = bytes(model.save_raw("json"))
        booster = xgb.Booster(params=params)
        booster.load_model(bytearray(global_raw))
        common, flat = _validation_metrics(booster, dvalidation)
        row = {"round": cycle, **flat}
        history.append(row)
        common_history.append({"round": cycle, "evaluation": common})
        if flat["val_f1_macro"] > best_score + 1e-12:
            best_score = flat["val_f1_macro"]
            best_round = cycle
            best_raw = bytes(global_raw)
            stale = 0
        else:
            stale += 1
        if cycle >= int(policy["early_stopping_minimum_cycles"]) and stale >= int(policy["early_stopping_patience"]):
            break
    best = xgb.Booster(params=params)
    best.load_model(bytearray(best_raw))
    resolved = {
        "execution_version": config["execution_version"],
        "dataset_version": config["dataset_version"],
        "protocol_version": config["protocol_version"],
        "seed": seed,
        "scenario": "fully_federated_human_only" if partition == "agency" else "controlled_human_only",
        "scenario-a-artifact-root": str(scenario_a_bundle.resolve()) if scenario_a_bundle else "",
        "partition-seed": seed,
        "partition-type": partition,
        "partition-alpha": alpha,
        "federated-strategy": strategy,
        "comparison-cycles": cycles,
        "local-boosting-rounds": local_rounds,
        "budget": fair[strategy],
        "params": params,
        "training-weight-policy": weight_policy,
        "training-class-weights": class_weights,
        "cyclic-client-order": policy.get("cyclic_client_order", "fixed"),
        "preprocessor_path": str(preprocessor_path),
        "development_evaluation_scope": "human_validation_only",
    }
    (output / "partition_summary.json").write_text(
        json.dumps(partition_summary, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    return persist_and_freeze_federated_run(
        run_directory=output,
        best_booster=best,
        history=history,
        resolved_run_config=resolved,
        best_round=best_round,
        scenario=resolved["scenario"],
        repo_root=repo_root,
        common_history=common_history,
    )


def run_scenario_b_v2(
    repo_root: Path, config: dict[str, Any], *, seed: int, strategy: str,
    scenario_b_bundle: Path, output: Path,
) -> dict[str, Path]:
    """Train Scenario B from its audited bundle, using validation only."""
    if output.exists():
        raise FileExistsError(f"Refusing to overwrite Scenario B run: {output}")
    if not scenario_b_bundle.is_dir():
        raise FileNotFoundError(scenario_b_bundle)
    policy = config["federated"]
    if strategy not in policy["strategies"]:
        raise ExecutionV2Error(f"Unsupported strategy: {strategy}")
    matrices = {client_id: load_scenario_b_data(scenario_b_bundle, client_id)[0]
                for client_id in range(3)}
    dvalidation = load_scenario_b_validation(scenario_b_bundle)
    params = dict(policy["parameters"]); params["seed"] = seed
    cycles = int(policy["comparison_cycles"])
    local_rounds = int(policy["local_boosting_rounds"])
    fair = validate_fair_strategy_pair(local_boosting_rounds=local_rounds,
                                       comparison_cycles=cycles)
    history: list[dict[str, Any]] = []
    common_history: list[dict[str, Any]] = []
    best_raw: bytes | None = None
    best_score, best_round, stale = -1.0, 0, 0
    global_raw: bytes | None = None
    for cycle in range(1, cycles + 1):
        if strategy == "fedxgb_bagging":
            next_raw = global_raw
            for client_id in sorted(matrices):
                if global_raw is None:
                    update = xgb.train(params, matrices[client_id], num_boost_round=local_rounds)
                else:
                    base = xgb.Booster(params=params); base.load_model(bytearray(global_raw))
                    update = local_boost_and_slice(base, local_rounds, matrices[client_id])
                next_raw = _aggregate_multiclass_bagging(next_raw, bytes(update.save_raw("json")))
            global_raw = next_raw
        else:
            for client_id in _client_order(matrices, cycle=cycle, seed=seed,
                                           policy=str(policy.get("cyclic_client_order", "fixed"))):
                if global_raw is None:
                    model = xgb.train(params, matrices[client_id], num_boost_round=local_rounds)
                else:
                    model = xgb.Booster(params=params); model.load_model(bytearray(global_raw))
                    model = local_boost_full_model(model, local_rounds, matrices[client_id])
                global_raw = bytes(model.save_raw("json"))
        booster = xgb.Booster(params=params); booster.load_model(bytearray(global_raw))
        common, flat = _validation_metrics(booster, dvalidation)
        history.append({"round": cycle, **flat})
        common_history.append({"round": cycle, "evaluation": common})
        if flat["val_f1_macro"] > best_score + 1e-12:
            best_score, best_round, best_raw, stale = flat["val_f1_macro"], cycle, bytes(global_raw), 0
        else:
            stale += 1
        if cycle >= int(policy["early_stopping_minimum_cycles"]) and stale >= int(policy["early_stopping_patience"]):
            break
    if best_raw is None:
        raise ExecutionV2Error("Scenario B produced no selectable validation model")
    output.mkdir(parents=True, exist_ok=False)
    best = xgb.Booster(params=params); best.load_model(bytearray(best_raw))
    resolved = {
        "execution_version": config["execution_version"], "dataset_version": config["dataset_version"],
        "protocol_version": config["protocol_version"], "seed": seed,
        "scenario": "cadt_augmented_federated", "scenario-b-artifact-root": str(scenario_b_bundle.resolve()),
        "partition-seed": seed, "partition-type": "agency_with_cadt",
        "federated-strategy": strategy, "comparison-cycles": cycles,
        "local-boosting-rounds": local_rounds, "budget": fair[strategy], "params": params,
        "cyclic-client-order": policy.get("cyclic_client_order", "fixed"),
        "development_evaluation_scope": "human_validation_only",
    }
    return persist_and_freeze_federated_run(
        run_directory=output, best_booster=best, history=history,
        resolved_run_config=resolved, best_round=best_round,
        scenario="cadt_augmented_federated", repo_root=repo_root,
        common_history=common_history,
    )
