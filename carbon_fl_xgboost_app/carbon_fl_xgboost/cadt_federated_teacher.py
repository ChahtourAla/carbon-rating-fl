"""Generate CADT pseudo-labels from the frozen Scenario A global teacher."""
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

from .cadt_fl_data import MISSING_TOKEN, normalize_country, normalize_methodology, normalize_project_label, normalize_registry, normalize_status
from .development_workflow import sha256_file, validate_frozen_artifact
from .feature_schema import REPO_ROOT, select_predictive_features
from .federated_teacher_calibration import select_calibration
from .leakage_detector import assert_preprocessor_safe
from .scenario_a import SCENARIO_NAME, assert_human_only, load_scenario_a_config_from_dict

DEFAULT_CONFIG = REPO_ROOT / "configs" / "cadt_federated_teacher_v1.json"


class FederatedTeacherError(ValueError):
    pass


def load_teacher_config(path: Path = DEFAULT_CONFIG) -> dict[str, Any]:
    config = json.loads(path.read_text(encoding="utf-8"))
    if config.get("schema_version") != "1.0" or config.get("teacher_type") != "scenario_a_federated_global":
        raise FederatedTeacherError("Unsupported CADT federated-teacher configuration")
    training = config.get("training_policy", {})
    if training.get("allowed_split") != "train" or any(training.get(key) is not False for key in
        ("validation_training_allowed", "test_training_allowed", "cadt_training_allowed")):
        raise FederatedTeacherError("Federated teacher must be human-training-only")
    preprocessing = config.get("preprocessing_policy", {})
    if preprocessing.get("refit_allowed") is not False or preprocessing.get("hash_verification_required") is not True:
        raise FederatedTeacherError("Federated teacher must reuse and verify the Scenario A preprocessor")
    if config.get("outputs", {}).get("overwrite_allowed") is not False:
        raise FederatedTeacherError("Teacher outputs must prohibit overwrites")
    cadt = config.get("cadt_policy", {})
    probability_columns = cadt.get("probability_columns", [])
    if len(probability_columns) != 3 or len(set(probability_columns)) != 3:
        raise FederatedTeacherError("CADT teacher requires three unique probability columns")
    try:
        tolerance = float(cadt.get("probability_sum_tolerance"))
    except (TypeError, ValueError) as exc:
        raise FederatedTeacherError("Invalid probability sum tolerance") from exc
    if not 0 < tolerance <= 0.01:
        raise FederatedTeacherError("Probability sum tolerance must be in (0, 0.01]")
    for field in ("confidence_column", "margin_column", "selected_label_column", "record_id_policy"):
        if not isinstance(cadt.get(field), str) or not cadt[field].strip():
            raise FederatedTeacherError(f"CADT policy requires {field}")
    calibration = config.get("calibration", {"enabled": False})
    if calibration.get("enabled") is True:
        if calibration.get("selection_data") != "scenario_a_human_validation_only":
            raise FederatedTeacherError("Teacher calibration must use Scenario A human validation only")
        if calibration.get("legacy_labels_allowed") is not False or calibration.get("final_test_allowed") is not False:
            raise FederatedTeacherError("Teacher calibration cannot use legacy labels or final test")
        for field in ("validation_tier_quality_gate_mode", "cadt_coverage_gate_mode"):
            if calibration.get(field, "required") not in {"required", "warning"}:
                raise FederatedTeacherError(f"{field} must be required or warning")
    return config


def _scenario_bundle(bundle_directory: Path) -> tuple[dict[str, Any], pd.DataFrame]:
    snapshot_path = bundle_directory / "scenario_a_config_snapshot.json"
    manifest_path = bundle_directory / "client_manifest.csv"
    if not snapshot_path.is_file() or not manifest_path.is_file():
        raise FileNotFoundError(f"Incomplete Scenario A bundle: {bundle_directory}")
    snapshot = json.loads(snapshot_path.read_text(encoding="utf-8"))
    load_scenario_a_config_from_dict(snapshot)
    return snapshot, pd.read_csv(manifest_path)


def collect_teacher_training_ids(bundle_directory: Path) -> pd.DataFrame:
    snapshot, manifest = _scenario_bundle(bundle_directory)
    rows: list[pd.DataFrame] = []
    for client in snapshot["clients"]:
        partition_id, agency = int(client["partition_id"]), str(client["agency"])
        matching = manifest.loc[(pd.to_numeric(manifest["partition_id"]) == partition_id) & (manifest["agency"] == agency)]
        if len(matching) != 1:
            raise FederatedTeacherError(f"Missing or duplicate Scenario A manifest entry for {agency}")
        frame = pd.read_csv(bundle_directory / "clients" / f"{partition_id}_{agency}_train.csv", low_memory=False)
        assert_human_only(frame, role=f"teacher:{agency}")
        required = {"project_group_id", "split"}
        if missing := required - set(frame):
            raise FederatedTeacherError(f"Teacher client {agency} lacks lineage fields: {sorted(missing)}")
        if set(frame["split"].fillna("").astype(str).str.lower()) != {"train"}:
            raise FederatedTeacherError(f"Teacher client {agency} contains validation/test records")
        if frame["project_group_id"].isna().any() or frame["project_group_id"].astype(str).str.strip().eq("").any():
            raise FederatedTeacherError(f"Teacher client {agency} contains missing project group IDs")
        ids = frame[["project_group_id"]].copy()
        ids.insert(0, "agency", agency); ids.insert(0, "partition_id", partition_id)
        if ids.duplicated(["agency", "project_group_id"]).any():
            raise FederatedTeacherError(f"Teacher client {agency} contains duplicate project training IDs")
        rows.append(ids)
    registry = pd.concat(rows, ignore_index=True).sort_values(["partition_id", "project_group_id"], kind="stable").reset_index(drop=True)
    return registry


def build_cadt_feature_frame(raw: pd.DataFrame) -> pd.DataFrame:
    required = {"projectId", "currentRegistry", "originProjectId", "registryOfOrigin", "country_raw",
        "sector", "projectType", "projectStatus", "validationDate", "projectStatusDate",
        "methodology", "credits_amount_hint_raw"}
    if missing := required - set(raw):
        raise FederatedTeacherError(f"CADT input lacks required metadata fields: {sorted(missing)}")
    def first(left: object, right: object) -> str:
        for value in (left, right):
            if pd.notna(value) and str(value).strip(): return str(value).strip()
        return ""
    frame = pd.DataFrame(index=raw.index)
    frame["registry_name"] = [normalize_registry(first(a, b)) for a, b in zip(raw["registryOfOrigin"], raw["currentRegistry"], strict=True)]
    frame["country"] = raw["country_raw"].map(normalize_country)
    frame["project_type"] = raw["sector"].map(normalize_project_label)
    frame["project_subtype"] = raw["projectType"].map(normalize_project_label)
    frame["status"] = raw["projectStatus"].map(normalize_status)
    frame["methodology"] = raw["methodology"].map(normalize_methodology)
    date_values = [first(a, b) for a, b in zip(raw["validationDate"], raw["projectStatusDate"], strict=True)]
    parsed = pd.to_datetime(pd.Series(date_values, index=raw.index), errors="coerce", utc=True)
    frame["credits_amount_hint"] = pd.to_numeric(raw["credits_amount_hint_raw"], errors="coerce")
    frame["methodology_missing"] = frame["methodology"].fillna(MISSING_TOKEN).eq(MISSING_TOKEN).astype(int)
    frame["start_year"] = parsed.dt.year.fillna(0).astype(int)
    frame["start_month"] = parsed.dt.month.fillna(0).astype(int)
    frame["start_quarter"] = np.where(frame["start_month"] > 0, ((frame["start_month"] - 1) // 3) + 1, 0).astype(int)
    frame["start_dayofyear"] = parsed.dt.dayofyear.fillna(0).astype(int)
    frame["start_date_missing"] = parsed.isna().astype(int)
    frame["project_type_equals_subtype"] = ((frame["project_type"] != MISSING_TOKEN) &
        (frame["project_type"] == frame["project_subtype"])).astype(int)
    return select_predictive_features(frame)


def stable_cadt_record_ids(raw: pd.DataFrame) -> pd.Series:
    excluded = {column for column in raw if any(token in column.lower() for token in
        ("predicted_tier", "pseudo_label", "pseudo_probability", "teacher_model", "prediction_timestamp"))}
    metadata_columns = sorted(set(raw.columns) - excluded)
    if not metadata_columns:
        raise FederatedTeacherError("CADT record IDs require non-prediction metadata")
    canonical_hashes: list[str] = []
    for _, row in raw.loc[:, metadata_columns].iterrows():
        values = {column: None if pd.isna(row[column]) else str(row[column]).strip() for column in metadata_columns}
        canonical = json.dumps(values, sort_keys=True, separators=(",", ":"), ensure_ascii=True)
        canonical_hashes.append(hashlib.sha256(canonical.encode()).hexdigest())
    hashes = pd.Series(canonical_hashes, index=raw.index, dtype="object")
    occurrence = hashes.groupby(hashes, sort=False).cumcount().add(1)
    return pd.Series([f"cadt_{digest}_{number:03d}" for digest, number in zip(hashes, occurrence, strict=True)], index=raw.index)


def validate_probabilities(probabilities: np.ndarray, *, row_count: int, tolerance: float) -> np.ndarray:
    values = np.asarray(probabilities, dtype=float)
    if values.shape != (row_count, 3):
        raise FederatedTeacherError(f"Teacher returned invalid probability shape: {values.shape}; expected {(row_count, 3)}")
    if not np.isfinite(values).all():
        raise FederatedTeacherError("Teacher probabilities contain NaN or infinite values")
    if (values < 0.0).any() or (values > 1.0).any():
        raise FederatedTeacherError("Teacher probabilities must all be within [0, 1]")
    if not np.allclose(values.sum(axis=1), 1.0, rtol=0.0, atol=float(tolerance)):
        raise FederatedTeacherError("Teacher multiclass probabilities do not sum to one within tolerance")
    return values


def generate_cadt_predictions(
    *, cadt_raw: pd.DataFrame, scenario_bundle: Path, frozen_teacher_artifact: Path,
    output_directory: Path, repo_root: Path = REPO_ROOT, config: dict[str, Any] | None = None,
) -> dict[str, Path]:
    policy = config or load_teacher_config()
    if output_directory.exists():
        raise FileExistsError(f"Refusing to overwrite federated teacher output: {output_directory}")
    frozen = validate_frozen_artifact(frozen_teacher_artifact, repo_root=repo_root)
    if frozen.get("scenario") != policy["required_scenario"] or frozen.get("model_family") != "federated_xgboost":
        raise FederatedTeacherError("CADT primary teacher must be a frozen Scenario A federated XGBoost model")
    if frozen.get("final_test_evaluated") is not False:
        raise FederatedTeacherError("Teacher artifact must precede final-test evaluation")
    snapshot, _ = _scenario_bundle(scenario_bundle)
    seed = int(snapshot["resolved_seed"])
    run_config = frozen.get("trial_config", {}).get("run_config", {})
    if str(run_config.get("scenario", "")).strip().lower() != SCENARIO_NAME:
        raise FederatedTeacherError("Frozen teacher run configuration is not Scenario A")
    configured_bundle = str(run_config.get("scenario-a-artifact-root", "")).strip()
    if not configured_bundle or Path(configured_bundle).resolve() != scenario_bundle.resolve():
        raise FederatedTeacherError("Frozen teacher was not trained from the supplied Scenario A bundle")
    if int(run_config.get("partition-seed", -1)) != seed:
        raise FederatedTeacherError("Frozen teacher split seed disagrees with the Scenario A bundle")
    preprocessor_path = Path(snapshot["preprocessor_path"])
    if not preprocessor_path.is_file() or sha256_file(preprocessor_path) != snapshot["preprocessor_sha256"]:
        raise FederatedTeacherError("Scenario A preprocessor is missing or its hash changed")
    preprocessor = joblib.load(preprocessor_path); assert_preprocessor_safe(preprocessor)
    training_ids = collect_teacher_training_ids(scenario_bundle)
    features = build_cadt_feature_frame(cadt_raw)
    transformed = preprocessor.transform(features)
    model_path = repo_root / frozen["model_path"]
    booster = xgb.Booster(); booster.load_model(model_path)
    raw_probabilities = validate_probabilities(booster.predict(xgb.DMatrix(transformed)), row_count=len(cadt_raw),
        tolerance=float(policy["cadt_policy"]["probability_sum_tolerance"]))
    probabilities = raw_probabilities
    calibration_report = None
    calibration = policy.get("calibration", {"enabled": False})
    if calibration.get("enabled") is True:
        validation_path = scenario_bundle / "shared_human_validation.csv"
        if not validation_path.is_file():
            raise FederatedTeacherError("Calibration requires Scenario A shared human validation")
        validation = pd.read_csv(validation_path, low_memory=False)
        assert_human_only(validation, role="teacher_calibration_validation")
        if "y_encoded" not in validation:
            raise FederatedTeacherError("Calibration validation lacks y_encoded")
        validation_features = select_predictive_features(validation)
        validation_probabilities = validate_probabilities(
            booster.predict(xgb.DMatrix(preprocessor.transform(validation_features))),
            row_count=len(validation), tolerance=float(policy["cadt_policy"]["probability_sum_tolerance"])
        )
        probabilities, calibration_report = select_calibration(
            validation_probabilities,
            pd.to_numeric(validation["y_encoded"], errors="raise").astype(int).to_numpy(),
            raw_probabilities, calibration,
        )
    predicted = probabilities.argmax(axis=1)
    sorted_probabilities = np.sort(probabilities, axis=1)
    margins = sorted_probabilities[:, -1] - sorted_probabilities[:, -2]
    prediction_timestamp = datetime.now(timezone.utc).isoformat().replace("+00:00", "Z")
    output = cadt_raw.copy()
    if "model_predicted_tier" in output:
        output = output.rename(columns={"model_predicted_tier": "legacy_model_predicted_tier"})
    output.insert(0, "cadt_record_id", stable_cadt_record_ids(cadt_raw))
    output["model_predicted_tier_num"] = predicted + 1
    output["model_predicted_tier"] = pd.Series(predicted, index=output.index).map({0:"Tier 1",1:"Tier 2",2:"Tier 3"})
    for index, name in enumerate(("federated_raw_probability_tier_1", "federated_raw_probability_tier_2",
                                  "federated_raw_probability_tier_3")):
        output[name] = raw_probabilities[:, index]
    for index, name in enumerate(policy["cadt_policy"]["probability_columns"]): output[name] = probabilities[:, index]
    output[policy["cadt_policy"]["confidence_column"]] = probabilities.max(axis=1)
    output[policy["cadt_policy"]["margin_column"]] = margins
    output[policy["cadt_policy"]["selected_label_column"]] = output["model_predicted_tier"]
    output["pseudo_label_source"] = ("scenario_a_federated_global_teacher_validation_calibrated"
        if calibration_report is not None else "scenario_a_federated_global_teacher")
    output["pseudo_label_teacher_model_sha256"] = frozen["model_sha256"]
    output["pseudo_label_preprocessor_sha256"] = snapshot["preprocessor_sha256"]
    output["pseudo_label_prediction_timestamp_utc"] = prediction_timestamp
    output["pseudo_label_split_seed"] = seed
    output["pseudo_label_protocol_version"] = policy["protocol_version"]
    output["label_source_type"] = "federated_teacher_pseudo_label"
    output_directory.mkdir(parents=True, exist_ok=False)
    paths = {name: output_directory / filename for name, filename in policy["outputs"].items() if name != "overwrite_allowed"}
    output.to_csv(paths["predictions"], index=False, lineterminator="\n")
    training_ids.to_csv(paths["training_ids"], index=False, lineterminator="\n")
    training_ids_hash = hashlib.sha256(training_ids.to_csv(index=False, lineterminator="\n").encode()).hexdigest()
    if calibration_report is not None:
        paths["calibration_report"].write_text(
            json.dumps(calibration_report, indent=2, sort_keys=True, allow_nan=False) + "\n", encoding="utf-8"
        )
    lineage = {
        "teacher_type": policy["teacher_type"], "scenario": frozen["scenario"],
        "protocol_version": policy["protocol_version"], "split_seed": seed,
        "training_id_count": int(len(training_ids)), "training_ids_sha256": training_ids_hash,
        "training_ids_file": paths["training_ids"].name,
        "model_configuration": run_config,
        "model_path": frozen["model_path"], "model_sha256": frozen["model_sha256"],
        "frozen_teacher_artifact": str(frozen_teacher_artifact.resolve()),
        "frozen_teacher_artifact_sha256": sha256_file(frozen_teacher_artifact),
        "preprocessor_path": str(preprocessor_path.resolve()), "preprocessor_sha256": snapshot["preprocessor_sha256"],
        "cadt_input_row_count": int(len(cadt_raw)),
        "legacy_model_predicted_tier_policy": "preserved_as_legacy_model_predicted_tier_and_ignored",
        "validation_or_test_records_used_for_fitting": False,
        "preprocessor_refit": False,
        "probability_calibration": calibration_report["selected_candidate"] if calibration_report else None,
    }
    paths["lineage"].write_text(json.dumps(lineage, indent=2, sort_keys=True, allow_nan=False) + "\n", encoding="utf-8")
    counts = pd.Series(predicted + 1).value_counts().to_dict()
    summary = {"rows": int(len(output)), "tier_counts": {f"Tier {tier}": int(counts.get(tier, 0)) for tier in (1,2,3)},
        "mean_confidence": float(probabilities.max(axis=1).mean()), "mean_margin": float(margins.mean()),
        "prediction_timestamp_utc": prediction_timestamp, "lineage_sha256": sha256_file(paths["lineage"]),
        "calibration_enabled": calibration_report is not None,
        "calibration_candidate": calibration_report["selected_candidate"]["candidate_id"] if calibration_report else None,
        "all_tiers_present": all(int(counts.get(tier, 0)) > 0 for tier in (1, 2, 3))}
    paths["summary"].write_text(json.dumps(summary, indent=2, sort_keys=True, allow_nan=False) + "\n", encoding="utf-8")
    return paths
