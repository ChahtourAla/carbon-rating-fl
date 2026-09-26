"""Approved-v2 data loading and centralized/local validation orchestration."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

import joblib
import pandas as pd

from .centralized_baselines import load_baseline_config, run_validation_model_search
from .feature_schema import load_feature_schema, select_predictive_features
from .leakage_detector import assert_preprocessor_safe
from .local_baselines import ALLOWED_AGENCIES, run_local_xgboost_selection
from .preprocessing import prepare_project_feature_frame


class ExecutionV2Error(ValueError):
    pass


def load_execution_config(path: Path) -> dict[str, Any]:
    config = json.loads(path.read_text(encoding="utf-8"))
    if config.get("execution_version") not in {
        "experiment_execution_v2", "experiment_execution_v3", "experiment_execution_v4",
        "experiment_execution_v5", "experiment_execution_v6_75_10_15",
        "experiment_execution_v7_70_13_17"
    }:
        raise ExecutionV2Error("Unsupported execution configuration")
    if config.get("dataset_version") != "human_only_project_dataset_v2":
        raise ExecutionV2Error("v2 execution must use the approved v2 dataset")
    if config.get("final_test_access_during_selection") is not False:
        raise ExecutionV2Error("v2 selection must prohibit final-test access")
    if config.get("overwrite_allowed") is not False:
        raise ExecutionV2Error("v2 execution must refuse overwrite")
    return config


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def load_development_frames(
    repo_root: Path, config: dict[str, Any], seed: int
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Load only train/validation project rows; test rows are never returned."""
    if seed not in config["seeds"]:
        raise ExecutionV2Error(f"Unapproved seed: {seed}")
    projects = pd.read_csv(repo_root / config["human_projects"], low_memory=False)
    registry = pd.read_csv(
        repo_root / config["split_registry"],
        usecols=["split_seed", "project_group_id", "resolved_target_tier", "split"],
        low_memory=False,
    )
    assignments = registry.loc[
        pd.to_numeric(registry["split_seed"], errors="raise").eq(seed)
        & registry["split"].isin(["train", "validation"])
    ].drop(columns="split_seed")
    if set(assignments["split"]) != {"train", "validation"}:
        raise ExecutionV2Error("Development loader requires train and validation assignments")
    merged = projects.drop(columns="resolved_target_tier").merge(
        assignments, on="project_group_id", how="inner", validate="one_to_one"
    )
    merged = prepare_project_feature_frame(merged)
    merged["y_encoded"] = pd.to_numeric(
        merged["resolved_target_tier"], errors="raise"
    ).astype(int) - 1
    merged["has_human_rating"] = 1
    merged["has_cadt_predicted"] = 0
    merged["source_group"] = "human"
    train = merged.loc[merged["split"].eq("train")].copy()
    validation = merged.loc[merged["split"].eq("validation")].copy()
    if set(train["project_group_id"].astype(str)) & set(validation["project_group_id"].astype(str)):
        raise ExecutionV2Error("Train/validation canonical groups overlap")
    return train, validation


def load_agency_training_frame(
    repo_root: Path, config: dict[str, Any], seed: int, agency: str
) -> tuple[pd.DataFrame, dict[str, Any]]:
    agency = agency.lower()
    if agency not in ALLOWED_AGENCIES:
        raise ExecutionV2Error(f"Unsupported agency: {agency}")
    client_id = ALLOWED_AGENCIES.index(agency)
    path = (
        repo_root / config["agency_partition_root"] / f"seed_{seed}" / "clients"
        / f"{client_id}_{agency}_human_train.csv"
    )
    frame = prepare_project_feature_frame(pd.read_csv(path, low_memory=False))
    if set(frame["split"].astype(str).str.lower()) != {"train"}:
        raise ExecutionV2Error(f"{agency} partition contains non-training rows")
    if frame["has_cadt_predicted"].ne(0).any() or frame["has_human_rating"].ne(1).any():
        raise ExecutionV2Error(f"{agency} partition is not human-only")
    counts = pd.to_numeric(frame["target_tier_num"], errors="raise").value_counts().to_dict()
    summary = {
        "agency": agency,
        "seed": seed,
        "training_examples": len(frame),
        "source_rating_records": int(frame["rating_record_count"].sum()),
        "same_tier_duplicate_records_collapsed": int(frame["rating_record_count"].sum() - len(frame)),
        "tier_distribution": {f"Tier {tier}": int(counts.get(tier, 0)) for tier in (1, 2, 3)},
    }
    return frame, summary


def _counts(
    repo_root: Path, config: dict[str, Any], seed: int,
    train: pd.DataFrame, validation: pd.DataFrame,
) -> tuple[dict[str, int], dict[str, dict[str, int]]]:
    def distribution(frame: pd.DataFrame) -> dict[str, int]:
        counts = frame["y_encoded"].value_counts().to_dict()
        return {f"Tier {tier + 1}": int(counts.get(tier, 0)) for tier in range(3)}
    # Locked-test counts come from the pre-generated summary. No test feature frame is loaded.
    summary = pd.read_csv(repo_root / config["split_summary"])
    test_summary = summary.loc[
        pd.to_numeric(summary["split_seed"]).eq(seed) & summary["split"].eq("test")
    ]
    test_distribution = {
        f"Tier {tier}": int(test_summary.loc[
            pd.to_numeric(test_summary["resolved_target_tier"]).eq(tier), "count"
        ].sum()) for tier in (1, 2, 3)
    }
    return (
        {"train": len(train), "validation": len(validation), "test": sum(test_distribution.values())},
        {"train": distribution(train), "validation": distribution(validation),
         "test": test_distribution},
    )


def _preprocessor(repo_root: Path, config: dict[str, Any], seed: int):
    path = repo_root / config["preprocessing_root"] / f"seed_{seed}" / "preprocessor.joblib"
    fitted = joblib.load(path)
    assert_preprocessor_safe(fitted)
    schema = load_feature_schema(repo_root / config["feature_schema"])
    expected = schema["included_numeric"] + schema["included_categorical"]
    if list(fitted.feature_names_in_) != expected:
        raise ExecutionV2Error("Frozen preprocessor disagrees with the approved feature schema")
    return fitted, path


def run_centralized_v2(
    repo_root: Path, config: dict[str, Any], *, seed: int, model: str, output: Path
) -> dict[str, Path]:
    if model not in config["models"]:
        raise ExecutionV2Error(f"Unsupported centralized model: {model}")
    train, validation = load_development_frames(repo_root, config, seed)
    fitted, preprocessor_path = _preprocessor(repo_root, config, seed)
    select_predictive_features(train)
    selection = load_baseline_config(repo_root / config["centralized_selection"])
    selection = json.loads(json.dumps(selection))
    selection["preprocessing_reference"] = f"{config['preprocessing_root']}/seed_{seed}/preprocessor.joblib"
    counts, distributions = _counts(repo_root, config, seed, train, validation)
    projects_path = repo_root / config["human_projects"]
    return run_validation_model_search(
        model,
        human_training=train,
        human_validation=validation,
        fitted_preprocessor=fitted,
        seed=seed,
        config=selection,
        project_root=repo_root / "carbon_fl_xgboost_app",
        tuning_directory=output,
        dataset_version=config["dataset_version"],
        dataset_sha256=_sha256(projects_path),
        protocol_version=config["protocol_version"],
        configuration_path=config.get("configuration_path", "configs/experiment_execution_v2.json"),
        split_counts=counts,
        class_distributions=distributions,
        preprocessor_path=str(preprocessor_path),
    )


def run_local_v2(
    repo_root: Path, config: dict[str, Any], *, seed: int, agency: str, output: Path
) -> dict[str, Path]:
    _, validation = load_development_frames(repo_root, config, seed)
    train, summary = load_agency_training_frame(repo_root, config, seed, agency)
    fitted, preprocessor_path = _preprocessor(repo_root, config, seed)
    selection = load_baseline_config(repo_root / config["centralized_selection"])
    selection = json.loads(json.dumps(selection))
    selection["preprocessing_reference"] = f"{config['preprocessing_root']}/seed_{seed}/preprocessor.joblib"
    counts, distributions = _counts(repo_root, config, seed, train, validation)
    distributions["train"] = summary["tier_distribution"]
    projects_path = repo_root / config["human_projects"]
    return run_local_xgboost_selection(
        agency=agency,
        human_training=train,
        human_validation=validation,
        training_summary=summary,
        fitted_preprocessor=fitted,
        seed=seed,
        project_root=repo_root / "carbon_fl_xgboost_app",
        tuning_directory=output,
        dataset_version=config["dataset_version"],
        dataset_sha256=_sha256(projects_path),
        protocol_version=config["protocol_version"],
        configuration_path=config.get("configuration_path", "configs/experiment_execution_v2.json"),
        split_counts=counts,
        class_distributions=distributions,
        preprocessor_path=str(preprocessor_path),
        selection_config=selection,
    )
