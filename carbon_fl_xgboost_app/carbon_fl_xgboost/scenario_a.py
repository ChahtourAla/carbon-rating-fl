"""Scenario A: exactly three human-only agency clients and shared evaluation."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
import xgboost as xgb

from .evaluation import evaluate_multiclass
from .feature_schema import REPO_ROOT, load_feature_schema, select_predictive_features
from .leakage_detector import assert_preprocessor_safe
from .local_baselines import build_agency_training_frame, build_shared_validation_frame
from .preprocessing import prepare_project_feature_frame
from .deployment_bundle import assert_isolated_client, verified_preprocessor

DEFAULT_CONFIG = REPO_ROOT / "configs" / "scenario_a_federated_human_only_v1.json"
SCENARIO_NAME = "fully_federated_human_only"
LABEL_MAPPING = {"Tier 1": 0, "Tier 2": 1, "Tier 3": 2}


class ScenarioAError(ValueError):
    pass


def load_scenario_a_config(path: Path = DEFAULT_CONFIG) -> dict[str, Any]:
    config = json.loads(path.read_text(encoding="utf-8"))
    if config.get("schema_version") != "1.0" or config.get("scenario") != SCENARIO_NAME:
        raise ScenarioAError("Unsupported Scenario A configuration")
    clients = config.get("clients", [])
    expected = [(0, "calyx"), (1, "bezero"), (2, "sylvera")]
    observed = [(item.get("partition_id"), item.get("agency")) for item in clients]
    if observed != expected or config.get("client_count") != 3:
        raise ScenarioAError(f"Scenario A requires the fixed client mapping {expected}")
    training = config.get("training_policy", {})
    if training.get("cadt_allowed") is not False or training.get("pseudo_labels_allowed") is not False:
        raise ScenarioAError("Scenario A must prohibit CADT and pseudo-labels")
    if config.get("evaluation_policy", {}).get("development") != "shared_human_only_validation":
        raise ScenarioAError("Scenario A development must use shared human-only validation")
    if config.get("overwrite_allowed") is not False:
        raise ScenarioAError("Scenario A outputs must prohibit overwrites")
    return config


def assert_human_only(frame: pd.DataFrame, *, role: str) -> None:
    if "has_cadt_predicted" in frame and not pd.to_numeric(frame["has_cadt_predicted"], errors="coerce").fillna(0).eq(0).all():
        raise ScenarioAError(f"{role} contains CADT rows")
    if "has_human_rating" in frame and not pd.to_numeric(frame["has_human_rating"], errors="coerce").fillna(0).eq(1).all():
        raise ScenarioAError(f"{role} contains non-human rows")
    for column in ("agency", "agency_name", "source_agency", "source_group", "label_source_type"):
        if column in frame and frame[column].fillna("").astype(str).str.lower().str.contains("cadt|pseudo", regex=True).any():
            raise ScenarioAError(f"{role} contains CADT/pseudo provenance in {column}")
    if role == "validation" and "split" in frame and set(frame["split"].astype(str).str.lower()) != {"validation"}:
        raise ScenarioAError("Scenario A validation must contain only the shared validation split")


def _distribution(frame: pd.DataFrame) -> dict[str, int]:
    values = pd.to_numeric(frame["y_encoded"], errors="raise").astype(int)
    if not set(values.unique()).issubset({0, 1, 2}):
        raise ScenarioAError("Scenario A labels must be encoded as 0/1/2")
    counts = values.value_counts().to_dict()
    return {f"Tier {index + 1}": int(counts.get(index, 0)) for index in range(3)}


def build_scenario_a_frames(
    rating_records: pd.DataFrame,
    human_projects: pd.DataFrame,
    split_registry: pd.DataFrame,
    *, seed: int,
    config: dict[str, Any] | None = None,
) -> tuple[dict[int, pd.DataFrame], pd.DataFrame, pd.DataFrame]:
    policy = config or load_scenario_a_config()
    # The approved project dataset stores auditable source metadata. Derive the
    # exact configured model features here, just as the v2 centralized/local
    # execution loader does, without fitting any preprocessing component.
    schema_required = set(load_feature_schema()["included_numeric"] + load_feature_schema()["included_categorical"])
    if not schema_required.issubset(human_projects.columns):
        human_projects = prepare_project_feature_frame(human_projects)
    clients: dict[int, pd.DataFrame] = {}
    manifest_rows: list[dict[str, Any]] = []
    group_sets: dict[int, set[str]] = {}
    for item in policy["clients"]:
        partition_id, agency = int(item["partition_id"]), str(item["agency"])
        frame, summary = build_agency_training_frame(
            rating_records, human_projects, split_registry, agency=agency, seed=seed)
        assert_human_only(frame, role=f"client:{agency}")
        if set(frame["split"].astype(str).str.lower()) != {"train"}:
            raise ScenarioAError(f"{agency} client contains non-training rows")
        select_predictive_features(frame)  # validates the positive feature contract
        clients[partition_id] = frame
        group_sets[partition_id] = set(frame["project_group_id"].astype(str))
        distribution = _distribution(frame)
        manifest_rows.append({
            "partition_id": partition_id, "agency": agency, "sample_count": int(len(frame)),
            **{f"{tier.lower().replace(' ', '_')}_count": count for tier, count in distribution.items()},
            **{f"{tier.lower().replace(' ', '_')}_proportion": (count / len(frame) if len(frame) else 0.0)
               for tier, count in distribution.items()},
            "source_rating_records": summary["source_rating_records"],
            "same_tier_duplicate_records_collapsed": summary["same_tier_duplicate_records_collapsed"],
        })
    validation = build_shared_validation_frame(human_projects, split_registry, seed=seed)
    assert_human_only(validation, role="validation")
    select_predictive_features(validation)
    validation_groups = set(validation["project_group_id"].astype(str))
    registry_seed = split_registry.loc[pd.to_numeric(split_registry["split_seed"], errors="raise").eq(seed)]
    test_groups = set(registry_seed.loc[registry_seed["split"].eq("test"), "project_group_id"].astype(str))
    for partition_id, train_groups in group_sets.items():
        if overlap := train_groups & (validation_groups | test_groups):
            raise ScenarioAError(f"Client {partition_id} crosses train/evaluation splits: {sorted(overlap)[:10]}")
    manifest = pd.DataFrame(manifest_rows).sort_values("partition_id").reset_index(drop=True)
    return clients, validation, manifest


def write_scenario_a_bundle(
    clients: dict[int, pd.DataFrame], validation: pd.DataFrame, manifest: pd.DataFrame,
    *, split_registry: pd.DataFrame, seed: int, preprocessor_path: Path,
    output_directory: Path, config: dict[str, Any] | None = None,
) -> dict[str, Path]:
    policy = config or load_scenario_a_config()
    if output_directory.exists():
        raise FileExistsError(f"Refusing to overwrite Scenario A bundle: {output_directory}")
    if not preprocessor_path.is_file():
        raise FileNotFoundError(preprocessor_path)
    preprocessor = joblib.load(preprocessor_path)
    assert_preprocessor_safe(preprocessor)
    for partition_id, frame in clients.items():
        assert_human_only(frame, role=f"client:{partition_id}")
        preprocessor.transform(select_predictive_features(frame))
    assert_human_only(validation, role="validation")
    preprocessor.transform(select_predictive_features(validation))
    output_directory.mkdir(parents=True, exist_ok=False)
    client_dir = output_directory / "clients"; client_dir.mkdir()
    paths: dict[str, Path] = {}
    for item in policy["clients"]:
        partition_id, agency = int(item["partition_id"]), str(item["agency"])
        path = client_dir / f"{partition_id}_{agency}_train.csv"
        clients[partition_id].to_csv(path, index=False, lineterminator="\n")
        paths[f"client_{partition_id}"] = path
    paths["validation"] = output_directory / "shared_human_validation.csv"
    validation.to_csv(paths["validation"], index=False, lineterminator="\n")
    paths["manifest"] = output_directory / "client_manifest.csv"
    manifest.to_csv(paths["manifest"], index=False, lineterminator="\n")
    seed_registry = split_registry.loc[pd.to_numeric(split_registry["split_seed"], errors="raise").eq(seed)]
    test_rows = seed_registry.loc[seed_registry["split"].eq("test")]
    locked_test = {
        "loaded_into_scenario_a_development_bundle": False,
        "split_registry_reference": "shared_project_group_split_registry",
        "seed": int(seed), "project_group_count": int(len(test_rows)),
        "access_policy": "final_evaluation_only_after_frozen_configuration"
    }
    paths["locked_test_reference"] = output_directory / "locked_test_reference.json"
    paths["locked_test_reference"].write_text(json.dumps(locked_test, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    snapshot = dict(policy)
    snapshot["resolved_seed"] = int(seed)
    snapshot["preprocessor_path"] = str(preprocessor_path.resolve())
    snapshot["preprocessor_sha256"] = hashlib.sha256(preprocessor_path.read_bytes()).hexdigest()
    paths["config"] = output_directory / "scenario_a_config_snapshot.json"
    paths["config"].write_text(json.dumps(snapshot, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return paths


def _load_bundle(bundle_directory: Path) -> tuple[dict[str, Any], pd.DataFrame]:
    snapshot_path = bundle_directory / "scenario_a_config_snapshot.json"
    manifest_path = bundle_directory / "client_manifest.csv"
    if not snapshot_path.is_file() or not manifest_path.is_file():
        raise FileNotFoundError(f"Incomplete Scenario A bundle: {bundle_directory}")
    snapshot = json.loads(snapshot_path.read_text(encoding="utf-8"))
    load_scenario_a_config_from_dict(snapshot)
    return snapshot, pd.read_csv(manifest_path)


def load_scenario_a_config_from_dict(config: dict[str, Any]) -> dict[str, Any]:
    # Apply the same invariants without requiring a second file read.
    if config.get("scenario") != SCENARIO_NAME or config.get("client_count") != 3:
        raise ScenarioAError("Invalid Scenario A bundle configuration")
    expected = [(0, "calyx"), (1, "bezero"), (2, "sylvera")]
    if [(x.get("partition_id"), x.get("agency")) for x in config.get("clients", [])] != expected:
        raise ScenarioAError("Scenario A bundle client mapping changed")
    training = config.get("training_policy", {})
    if training.get("cadt_allowed") is not False or training.get("pseudo_labels_allowed") is not False:
        raise ScenarioAError("Scenario A bundle permits CADT or pseudo-labels")
    return config


def load_scenario_a_data(bundle_directory: Path, partition_id: int, *, local_preprocessor_path: str | None = None,
                         isolated: bool = False) -> tuple[xgb.DMatrix, xgb.DMatrix, int, int]:
    snapshot, manifest = _load_bundle(bundle_directory)
    row = manifest.loc[pd.to_numeric(manifest["partition_id"]).eq(partition_id)]
    if len(row) != 1:
        raise ScenarioAError(f"Scenario A requires exactly one manifest row for partition {partition_id}")
    agency = str(row.iloc[0]["agency"])
    if isolated:
        assert_isolated_client(bundle_directory, partition_id, agency)
    train = pd.read_csv(bundle_directory / "clients" / f"{partition_id}_{agency}_train.csv", low_memory=False)
    validation = pd.read_csv(bundle_directory / "shared_human_validation.csv", low_memory=False)
    assert_human_only(train, role=f"client:{agency}"); assert_human_only(validation, role="validation")
    preprocessor = joblib.load(verified_preprocessor(snapshot, local_preprocessor_path))
    assert_preprocessor_safe(preprocessor)
    dtrain = _to_dmatrix(train, preprocessor)
    dvalidation = _to_dmatrix(validation, preprocessor)
    return dtrain, dvalidation, len(train), len(validation)


def load_scenario_a_validation(bundle_directory: Path) -> xgb.DMatrix:
    snapshot, _ = _load_bundle(bundle_directory)
    validation = pd.read_csv(bundle_directory / "shared_human_validation.csv", low_memory=False)
    assert_human_only(validation, role="validation")
    return _to_dmatrix(validation, joblib.load(Path(snapshot["preprocessor_path"])))


def _to_dmatrix(frame: pd.DataFrame, preprocessor) -> xgb.DMatrix:
    features = select_predictive_features(frame)
    labels = pd.to_numeric(frame["y_encoded"], errors="raise").astype(int).to_numpy()
    if not set(np.unique(labels)).issubset({0, 1, 2}):
        raise ScenarioAError("Scenario A labels must be 0/1/2")
    return xgb.DMatrix(preprocessor.transform(features), label=labels)


def evaluate_scenario_a_booster(booster: xgb.Booster, validation: xgb.DMatrix) -> dict[str, Any]:
    probabilities = np.asarray(booster.predict(validation))
    predictions = probabilities.argmax(axis=1) if probabilities.ndim == 2 else probabilities.astype(int)
    return evaluate_multiclass(validation.get_label().astype(int), predictions, label_format="encoded")
