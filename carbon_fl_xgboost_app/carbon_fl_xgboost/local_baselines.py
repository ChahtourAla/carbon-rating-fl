"""Leakage-safe agency-local XGBoost preparation and validation selection."""
from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any

import joblib
import pandas as pd

from .centralized_baselines import (
    DEFAULT_SELECTION_CONFIG,
    BaselineCandidateResult,
    BaselineFrameworkError,
    load_baseline_config,
    select_validation_only,
    train_validation_candidate,
)
from .development_workflow import sha256_file, validate_frozen_artifact
from .experiment_result import (
    build_experiment_result,
    reserve_result_directory,
    save_experiment_result,
    utc_now,
)
from .feature_schema import REPO_ROOT

DEFAULT_CONFIG = REPO_ROOT / "configs" / "local_xgboost_baselines_v1.json"
ALLOWED_AGENCIES = ("calyx", "bezero", "sylvera")
TIERS = ("Tier 1", "Tier 2", "Tier 3")


class LocalBaselineError(ValueError):
    """Raised when agency-local data violate the scientific contract."""


def load_local_baseline_config(path: Path = DEFAULT_CONFIG) -> dict[str, Any]:
    config = json.loads(path.read_text(encoding="utf-8"))
    if config.get("schema_version") != "1.0" or config.get("model") != "xgboost":
        raise LocalBaselineError("Unsupported local-baseline configuration")
    if tuple(config.get("agencies", ())) != ALLOWED_AGENCIES:
        raise LocalBaselineError(f"Local baselines must define exactly {ALLOWED_AGENCIES}")
    policy = config.get("data_policy", {})
    if policy.get("human_only") is not True:
        raise LocalBaselineError("Local baselines must be human-only")
    if policy.get("final_test_access_during_selection") is not False:
        raise LocalBaselineError("Local selection must not access the final test set")
    if policy.get("preprocessor_refit") is not False:
        raise LocalBaselineError("Local baselines must reuse the common fitted preprocessor")
    assignment = config.get("project_assignment_policy", {})
    if assignment.get("split_unit") != "canonical_project_group":
        raise LocalBaselineError("Local baseline splits must use canonical project groups")
    if assignment.get("repeated_same_agency_conflicting_tier") != "fail_and_require_manual_resolution":
        raise LocalBaselineError("Within-agency conflicting tiers must fail loudly")
    return config


def _tier_number(value: object, *, field: str) -> int:
    if isinstance(value, str) and value.strip().lower().startswith("tier "):
        value = value.strip().split()[-1]
    try:
        number = int(value)
    except (TypeError, ValueError) as exc:
        raise LocalBaselineError(f"Invalid {field} value: {value!r}") from exc
    if number not in (1, 2, 3):
        raise LocalBaselineError(f"{field} must be Tier 1/2/3, received {value!r}")
    return number


def _seed_registry(split_registry: pd.DataFrame, seed: int) -> pd.DataFrame:
    required = {"split_seed", "project_group_id", "split"}
    if missing := required - set(split_registry.columns):
        raise LocalBaselineError(f"Split registry is missing columns: {sorted(missing)}")
    selected = split_registry.loc[pd.to_numeric(split_registry["split_seed"], errors="raise").eq(seed)].copy()
    if selected.empty:
        raise LocalBaselineError(f"Split registry has no assignments for seed {seed}")
    if selected["project_group_id"].isna().any() or selected["project_group_id"].duplicated().any():
        raise LocalBaselineError("Each canonical project group must have exactly one split per seed")
    valid = {"train", "validation", "test"}
    if not set(selected["split"]).issubset(valid):
        raise LocalBaselineError(f"Split registry contains invalid split values: {sorted(set(selected['split']) - valid)}")
    return selected


def build_agency_training_frame(
    rating_records: pd.DataFrame,
    human_projects: pd.DataFrame,
    split_registry: pd.DataFrame,
    *,
    agency: str,
    seed: int,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Build one row per train group rated by an agency; never select a conflicting label."""
    agency = agency.strip().lower()
    if agency not in ALLOWED_AGENCIES:
        raise LocalBaselineError(f"Unsupported rating agency: {agency!r}")
    required_ratings = {"agency", "match_group_id", "target_tier_num"}
    required_projects = {"project_group_id"}
    if missing := required_ratings - set(rating_records.columns):
        raise LocalBaselineError(f"Human rating records are missing columns: {sorted(missing)}")
    if missing := required_projects - set(human_projects.columns):
        raise LocalBaselineError(f"Human projects are missing columns: {sorted(missing)}")
    if human_projects["project_group_id"].isna().any() or human_projects["project_group_id"].duplicated().any():
        raise LocalBaselineError("Canonical human project metadata must contain one row per project group")
    registry = _seed_registry(split_registry, seed)
    approved_groups = set(human_projects["project_group_id"].astype(str))
    registry_groups = set(registry["project_group_id"].astype(str))
    if missing_approved := sorted(approved_groups - registry_groups):
        raise LocalBaselineError(
            f"Approved model-ready projects are absent from the shared split registry: {missing_approved[:10]}"
        )
    local = rating_records.loc[rating_records["agency"].fillna("").str.strip().str.lower().eq(agency)].copy()
    if local.empty:
        raise LocalBaselineError(f"No human ratings found for {agency}")
    # The preserved rating audit contains groups intentionally excluded from the
    # approved model-ready dataset (for example unresolved cross-agency votes).
    # They must remain auditable, but cannot enter a training client.
    local["match_group_id"] = local["match_group_id"].astype(str)
    excluded_audit_rows = int((~local["match_group_id"].isin(approved_groups)).sum())
    local = local.loc[local["match_group_id"].isin(approved_groups)].copy()
    if local.empty:
        raise LocalBaselineError(f"No approved model-ready human ratings found for {agency}")
    local["target_tier_num"] = local["target_tier_num"].map(lambda value: _tier_number(value, field="target_tier_num"))
    local = local.merge(
        registry[["project_group_id", "split"]],
        left_on="match_group_id", right_on="project_group_id", how="left", validate="many_to_one",
    )
    if local["split"].isna().any():
        missing_groups = sorted(local.loc[local["split"].isna(), "match_group_id"].astype(str).unique())
        raise LocalBaselineError(f"Agency ratings are absent from the shared split registry: {missing_groups[:10]}")
    local = local.loc[local["split"].eq("train")].copy()
    if local.empty:
        raise LocalBaselineError(f"No {agency} human ratings are assigned to training for seed {seed}")
    grouped = local.groupby("project_group_id", sort=True, dropna=False)
    conflicts = grouped["target_tier_num"].nunique().loc[lambda values: values.gt(1)]
    if not conflicts.empty:
        raise LocalBaselineError(
            f"{agency} has conflicting tiers for {len(conflicts)} project groups; "
            f"manual resolution is required: {list(conflicts.index[:10])}"
        )
    collapsed = grouped.agg(
        target_tier_num=("target_tier_num", "first"),
        rating_record_count=("target_tier_num", "size"),
        split=("split", "first"),
    ).reset_index()
    frame = human_projects.merge(collapsed, on="project_group_id", how="inner", validate="one_to_one")
    frame["y_encoded"] = frame["target_tier_num"].astype(int) - 1
    frame["agency_name"] = agency
    frame["has_human_rating"] = 1
    frame["has_cadt_predicted"] = 0
    frame["source_group"] = "human"
    frame["split"] = "train"
    counts = frame["target_tier_num"].value_counts().to_dict()
    summary = {
        "agency": agency,
        "seed": int(seed),
        "training_examples": int(len(frame)),
        "source_rating_records": int(len(local)),
        "same_tier_duplicate_records_collapsed": int(frame["rating_record_count"].sum() - len(frame)),
        "audit_rating_records_excluded_with_non_model_ready_projects": excluded_audit_rows,
        "tier_distribution": {f"Tier {tier}": int(counts.get(tier, 0)) for tier in (1, 2, 3)},
    }
    return frame.sort_values("project_group_id", kind="stable").reset_index(drop=True), summary


def build_shared_validation_frame(
    human_projects: pd.DataFrame, split_registry: pd.DataFrame, *, seed: int
) -> pd.DataFrame:
    """Build shared human validation only. This API intentionally cannot request test."""
    if "project_group_id" not in human_projects:
        raise LocalBaselineError("Human projects require project_group_id")
    registry = _seed_registry(split_registry, seed)
    if "resolved_target_tier" not in registry:
        raise LocalBaselineError("Split registry requires resolved_target_tier for shared validation")
    validation = registry.loc[registry["split"].eq("validation"), ["project_group_id", "resolved_target_tier", "split"]].copy()
    validation["resolved_target_tier"] = validation["resolved_target_tier"].map(
        lambda value: _tier_number(value, field="resolved_target_tier")
    )
    # The split registry is authoritative for the target used by this seed.
    # Keep any dataset-level resolved target out of the merge to avoid suffixes
    # and accidental disagreement between audit metadata and split assignment.
    project_metadata = human_projects.drop(columns=["resolved_target_tier"], errors="ignore")
    frame = project_metadata.merge(validation, on="project_group_id", how="inner", validate="one_to_one")
    if len(frame) != len(validation):
        raise LocalBaselineError("Shared validation contains project groups missing canonical metadata")
    frame["y_encoded"] = frame["resolved_target_tier"].astype(int) - 1
    frame["has_human_rating"] = 1
    frame["has_cadt_predicted"] = 0
    frame["source_group"] = "human"
    return frame.sort_values("project_group_id", kind="stable").reset_index(drop=True)


def _write_local_result(
    trained: BaselineCandidateResult, *, trial_dir: Path, project_root: Path, agency: str,
    seed: int, dataset_version: str, dataset_sha256: str, protocol_version: str,
    configuration_path: str, resolved_configuration: dict[str, Any], split_counts: dict[str, int],
    class_distributions: dict[str, dict[str, int]], preprocessor_path: str,
) -> None:
    run_dir = reserve_result_directory(project_root, f"{agency}-local-xgboost-{seed}-{trained.candidate_id}", requested_path=trial_dir)
    model_path = run_dir / "model.joblib"
    joblib.dump(trained.estimator, model_path)
    now = utc_now()
    result = build_experiment_result(
        experiment_id=f"{agency}-local-xgboost-{seed}-{trained.candidate_id}",
        dataset_version=dataset_version, dataset_sha256=dataset_sha256, protocol_version=protocol_version,
        configuration_path=configuration_path, resolved_configuration=resolved_configuration, seed=seed,
        scenario=f"{agency}_local_human_only", model="xgboost", client_count=None, partition="local",
        dirichlet_alpha=None, cadt_policy="none", teacher_type=None,
        hyperparameters=trained.hyperparameters, split_counts=split_counts,
        class_distributions=class_distributions, validation_metrics=trained.validation_metrics,
        final_test_metrics=None,
        final_test_authorization={"authorized": False, "frozen_configuration_path": None, "authorized_at_utc": None},
        model_path=str(model_path), preprocessor_path=preprocessor_path,
        started_at_utc=now, finished_at_utc=now, duration_seconds=trained.runtime_seconds,
        status="completed", error=None, repo_root=project_root.parent,
    )
    save_experiment_result(result, run_dir)
    (run_dir / "trial_config.json").write_text(json.dumps({
        "workflow_stage": "tune", "agency": agency, "model": "xgboost",
        "candidate_id": trained.candidate_id, "hyperparameters": trained.hyperparameters,
        "seed": seed, "configuration_path": configuration_path,
    }, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def run_local_xgboost_selection(
    *, agency: str, human_training: pd.DataFrame, human_validation: pd.DataFrame,
    training_summary: dict[str, Any], fitted_preprocessor, seed: int, project_root: Path,
    tuning_directory: Path, dataset_version: str, dataset_sha256: str, protocol_version: str,
    configuration_path: str, split_counts: dict[str, int],
    class_distributions: dict[str, dict[str, int]], preprocessor_path: str,
    selection_config: dict[str, Any] | None = None,
) -> dict[str, Path]:
    """Tune one agency model on validation only and freeze the selected model."""
    agency = agency.lower()
    if agency not in ALLOWED_AGENCIES:
        raise LocalBaselineError(f"Unsupported agency: {agency}")
    config = selection_config or load_baseline_config(DEFAULT_SELECTION_CONFIG)
    if config.get("data_policy", {}).get("final_test_access") is not False:
        raise LocalBaselineError("Selection configuration permits final-test access")
    if tuning_directory.exists():
        raise FileExistsError(f"Refusing to overwrite local tuning directory: {tuning_directory}")
    candidates: list[tuple[int, BaselineCandidateResult]] = []
    rows: list[dict[str, Any]] = []
    for trial_id, params in enumerate(config["models"]["xgboost"], start=1):
        trained = train_validation_candidate(
            "xgboost", params, human_training=human_training, human_validation=human_validation,
            fitted_preprocessor=fitted_preprocessor, seed=seed, config=config,
        )
        trial_dir = tuning_directory / f"trial_{trial_id:04d}"
        _write_local_result(trained, trial_dir=trial_dir, project_root=project_root, agency=agency,
            seed=seed, dataset_version=dataset_version, dataset_sha256=dataset_sha256,
            protocol_version=protocol_version, configuration_path=configuration_path,
            resolved_configuration=config, split_counts=split_counts,
            class_distributions=class_distributions, preprocessor_path=preprocessor_path)
        metrics = trained.validation_metrics["metrics"]
        rows.append({"trial_id": trial_id, "candidate_id": trained.candidate_id,
            "status": "ok", "best_val_f1_macro": metrics["macro_f1"],
            "best_val_accuracy": metrics["accuracy"], "runtime_seconds": trained.runtime_seconds})
        candidates.append((trial_id, trained))
    pd.DataFrame(rows).to_csv(tuning_directory / "summary.csv", index=False)
    selected = select_validation_only([result for _, result in candidates])
    selected_id = next(trial_id for trial_id, result in candidates if result is selected)
    selected_payload = {"agency": agency, "model": "xgboost", "seed": seed,
        "selected_trial_id": selected_id, "candidate_id": selected.candidate_id,
        "hyperparameters": selected.hyperparameters,
        "validation_metrics": selected.validation_metrics["metrics"], "selection_metric": "macro_f1"}
    selected_path = tuning_directory / "selected_configuration.json"
    selected_path.write_text(json.dumps(selected_payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    (tuning_directory / "agency_training_summary.json").write_text(
        json.dumps(training_summary, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    pd.DataFrame([{**{k: v for k, v in training_summary.items() if k != "tier_distribution"},
        **training_summary["tier_distribution"]}]).to_csv(tuning_directory / "agency_training_summary.csv", index=False)
    source_trial = tuning_directory / f"trial_{selected_id:04d}"
    frozen_dir = tuning_directory / "frozen"
    frozen_dir.mkdir(exist_ok=False)
    model_path = source_trial / "model.joblib"
    stored_model = str(model_path.resolve())
    artifact = {"artifact_schema_version": "1.0", "workflow_version": "development_workflow_v1",
        "model_family": f"{agency}_local_xgboost", "status": "frozen", "frozen_at_utc": utc_now(),
        "selection_metric": "macro_f1", "selection_direction": "maximize",
        "tie_breakers": ["accuracy", "candidate_id"], "selected_trial_id": selected_id,
        "selected_validation_metrics": selected.validation_metrics["metrics"],
        "model_path": stored_model, "model_sha256": sha256_file(model_path),
        "trial_config": json.loads((source_trial / "trial_config.json").read_text(encoding="utf-8")),
        "source_tuning_summary": str((tuning_directory / "summary.csv").resolve()),
        "final_test_evaluated": False}
    frozen_path = frozen_dir / "frozen_configuration.json"
    frozen_path.write_text(json.dumps(artifact, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    validate_frozen_artifact(frozen_path, repo_root=project_root.parent)
    return {"summary": tuning_directory / "summary.csv", "selected_configuration": selected_path,
        "training_summary": tuning_directory / "agency_training_summary.json",
        "frozen_configuration": frozen_path}
