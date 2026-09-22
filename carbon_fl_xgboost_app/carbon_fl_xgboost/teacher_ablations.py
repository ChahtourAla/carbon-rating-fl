"""Isolated CADT teacher ablations and prediction-comparison reports."""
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

from .cadt_federated_teacher import build_cadt_feature_frame, stable_cadt_record_ids, validate_probabilities
from .development_workflow import sha256_file, validate_frozen_artifact
from .feature_schema import REPO_ROOT
from .leakage_detector import assert_preprocessor_safe
from .scenario_a import assert_human_only

DEFAULT_CONFIG = REPO_ROOT / "configs" / "cadt_teacher_ablations_v1.json"
ALLOWED_TYPES = {"centralized_human_only", "agency_local_human_only", "federated_human_only"}


class TeacherAblationError(ValueError):
    pass


def load_ablation_config(path: Path = DEFAULT_CONFIG) -> dict[str, Any]:
    config = json.loads(path.read_text(encoding="utf-8"))
    if config.get("schema_version") != "1.0" or set(config.get("teacher_types", {})) != ALLOWED_TYPES:
        raise TeacherAblationError("Teacher-ablation configuration must define exactly the three supported teacher types")
    policy = config.get("data_policy", {})
    if policy.get("allowed_split") != "train" or policy.get("human_only") is not True:
        raise TeacherAblationError("Teacher ablations require the human training split")
    if any(policy.get(key) is not False for key in ("validation_allowed", "test_allowed", "cadt_allowed", "preprocessor_refit_allowed")):
        raise TeacherAblationError("Teacher-ablation policy permits prohibited data access or preprocessing refit")
    if config.get("ensemble_policy", {}).get("implicit_mixing_allowed") is not False:
        raise TeacherAblationError("Implicit teacher mixing must be disabled")
    if config.get("outputs", {}).get("overwrite_allowed") is not False:
        raise TeacherAblationError("Teacher-ablation outputs must prohibit overwrites")
    return config


def _training_ids(frame: pd.DataFrame, teacher_type: str, agency: str | None) -> pd.DataFrame:
    assert_human_only(frame, role="teacher_ablation_training")
    if "split" not in frame or set(frame["split"].fillna("").astype(str).str.lower()) != {"train"}:
        raise TeacherAblationError("Teacher lineage may contain only split=train records")
    if "project_group_id" not in frame or frame["project_group_id"].isna().any():
        raise TeacherAblationError("Teacher lineage requires non-missing project_group_id")
    if teacher_type == "agency_local_human_only":
        if agency not in {"calyx", "bezero", "sylvera"}:
            raise TeacherAblationError("An agency-local teacher requires calyx, bezero, or sylvera")
        agency_column = next((name for name in ("agency", "source_agency", "agency_name") if name in frame), None)
        if agency_column is None or set(frame[agency_column].astype(str).str.lower()) != {agency}:
            raise TeacherAblationError(f"Local teacher lineage is not isolated to agency={agency}")
    columns = ["project_group_id"]
    for name in ("agency", "source_agency", "agency_name"):
        if name in frame and name not in columns:
            columns.append(name)
    result = frame[columns].copy().sort_values(columns, kind="stable").reset_index(drop=True)
    if result.duplicated().any():
        raise TeacherAblationError("Teacher lineage contains duplicate training records")
    return result


def _check_artifact_type(frozen: dict[str, Any], teacher_type: str, agency: str | None) -> None:
    family = frozen.get("model_family")
    trial = frozen.get("trial_config", {})
    if frozen.get("final_test_evaluated") is not False:
        raise TeacherAblationError("Teacher must be frozen before final-test evaluation")
    if teacher_type == "centralized_human_only" and (family != "centralized_baseline" or trial.get("model") != "xgboost"):
        raise TeacherAblationError("Centralized teacher must be a frozen centralized XGBoost model")
    if teacher_type == "agency_local_human_only" and family != f"{agency}_local_xgboost":
        raise TeacherAblationError("Local teacher model family does not match its agency")
    if teacher_type == "federated_human_only" and (family != "federated_xgboost" or frozen.get("scenario") != "fully_federated_human_only"):
        raise TeacherAblationError("Federated teacher must be the frozen Scenario A human-only model")


def create_teacher_package(*, teacher_type: str, frozen_artifact: Path, preprocessor_path: Path,
                           human_training: pd.DataFrame, output_directory: Path, seed: int,
                           agency: str | None = None, repo_root: Path = REPO_ROOT,
                           config: dict[str, Any] | None = None) -> Path:
    """Bind an existing frozen model to auditable human-training lineage; does not train a model."""
    policy = config or load_ablation_config()
    if teacher_type not in ALLOWED_TYPES:
        raise TeacherAblationError(f"Unsupported teacher type: {teacher_type}")
    if output_directory.exists():
        raise FileExistsError(f"Refusing to overwrite teacher package: {output_directory}")
    frozen = validate_frozen_artifact(frozen_artifact, repo_root=repo_root)
    _check_artifact_type(frozen, teacher_type, agency)
    if not preprocessor_path.is_file():
        raise FileNotFoundError(f"Missing fitted training preprocessor: {preprocessor_path}")
    ids = _training_ids(human_training, teacher_type, agency)
    configured_seed = frozen.get("trial_config", {}).get("seed", frozen.get("trial_config", {}).get("run_config", {}).get("partition-seed"))
    if configured_seed is None or int(configured_seed) != int(seed):
        raise TeacherAblationError("Teacher seed does not match its frozen selection artifact")
    output_directory.mkdir(parents=True, exist_ok=False)
    ids_path = output_directory / policy["outputs"]["training_ids"]
    ids.to_csv(ids_path, index=False, lineterminator="\n")
    package = {
        "schema_version": "1.0", "teacher_type": teacher_type, "agency": agency,
        "seed": int(seed), "protocol_version": policy["protocol_version"],
        "frozen_artifact": str(frozen_artifact.resolve()), "frozen_artifact_sha256": sha256_file(frozen_artifact),
        "model_path": frozen["model_path"], "model_sha256": frozen["model_sha256"],
        "preprocessor_path": str(preprocessor_path.resolve()), "preprocessor_sha256": sha256_file(preprocessor_path),
        "training_ids_file": ids_path.name, "training_ids_sha256": sha256_file(ids_path),
        "training_record_count": int(len(ids)), "allowed_split": "train",
        "validation_records_used": False, "test_records_used": False, "cadt_records_used": False,
        "model_configuration": frozen.get("trial_config", {})
    }
    path = output_directory / "teacher_package.json"
    path.write_text(json.dumps(package, indent=2, sort_keys=True, allow_nan=False) + "\n", encoding="utf-8")
    return path


def _load_package(path: Path, repo_root: Path) -> tuple[dict[str, Any], Any, Path]:
    package = json.loads(path.read_text(encoding="utf-8"))
    if package.get("teacher_type") not in ALLOWED_TYPES or package.get("allowed_split") != "train":
        raise TeacherAblationError("Malformed or unsupported teacher package")
    if any(package.get(key) is not False for key in ("validation_records_used", "test_records_used", "cadt_records_used")):
        raise TeacherAblationError("Teacher package records prohibited training data")
    ids_path = path.parent / package["training_ids_file"]
    for artifact_path, expected in ((ids_path, package["training_ids_sha256"]),
        (Path(package["preprocessor_path"]), package["preprocessor_sha256"])):
        if not artifact_path.is_file() or sha256_file(artifact_path) != expected:
            raise TeacherAblationError(f"Teacher package dependency changed: {artifact_path}")
    frozen_path = Path(package["frozen_artifact"])
    if sha256_file(frozen_path) != package["frozen_artifact_sha256"]:
        raise TeacherAblationError("Frozen teacher artifact changed after packaging")
    frozen = validate_frozen_artifact(frozen_path, repo_root=repo_root)
    _check_artifact_type(frozen, package["teacher_type"], package.get("agency"))
    preprocessor = joblib.load(package["preprocessor_path"]); assert_preprocessor_safe(preprocessor)
    model_path = repo_root / frozen["model_path"]
    return package, preprocessor, model_path


def generate_ablation_predictions(*, package_path: Path, cadt_raw: pd.DataFrame, output_directory: Path,
                                  repo_root: Path = REPO_ROOT, config: dict[str, Any] | None = None) -> dict[str, Path]:
    policy = config or load_ablation_config()
    if output_directory.exists():
        raise FileExistsError(f"Refusing to overwrite teacher predictions: {output_directory}")
    package, preprocessor, model_path = _load_package(package_path, repo_root)
    transformed = preprocessor.transform(build_cadt_feature_frame(cadt_raw))
    if package["teacher_type"] == "federated_human_only":
        model = xgb.Booster(); model.load_model(model_path); raw_probabilities = model.predict(xgb.DMatrix(transformed))
    else:
        model = joblib.load(model_path)
        if not hasattr(model, "predict_proba"):
            raise TeacherAblationError("Centralized/local teacher lacks predict_proba")
        raw_probabilities = model.predict_proba(transformed)
    probabilities = validate_probabilities(raw_probabilities, row_count=len(cadt_raw),
        tolerance=float(policy["prediction_policy"]["probability_sum_tolerance"]))
    labels = policy["prediction_policy"]["label_order"]
    chosen = probabilities.argmax(axis=1); ordered = np.sort(probabilities, axis=1)
    result = pd.DataFrame({"cadt_record_id": stable_cadt_record_ids(cadt_raw),
        "teacher_type": package["teacher_type"], "teacher_name": package.get("agency") or package["teacher_type"],
        "probability_tier_1": probabilities[:, 0], "probability_tier_2": probabilities[:, 1],
        "probability_tier_3": probabilities[:, 2], "pseudo_label": [labels[index] for index in chosen],
        "confidence": probabilities.max(axis=1), "prediction_margin": ordered[:, -1] - ordered[:, -2],
        "teacher_model_sha256": package["model_sha256"], "preprocessor_sha256": package["preprocessor_sha256"],
        "seed": package["seed"], "protocol_version": package["protocol_version"]})
    output_directory.mkdir(parents=True, exist_ok=False)
    prediction_path = output_directory / policy["outputs"]["predictions"]
    result.to_csv(prediction_path, index=False, lineterminator="\n")
    lineage_path = output_directory / policy["outputs"]["lineage"]
    lineage = {**package, "teacher_package": str(package_path.resolve()),
        "teacher_package_sha256": sha256_file(package_path), "prediction_timestamp_utc": datetime.now(timezone.utc).isoformat()}
    lineage_path.write_text(json.dumps(lineage, indent=2, sort_keys=True, allow_nan=False) + "\n", encoding="utf-8")
    return {"predictions": prediction_path, "lineage": lineage_path}


def compare_teacher_predictions(prediction_paths: list[Path], output_directory: Path,
                                config: dict[str, Any] | None = None) -> dict[str, Path]:
    """Compare separate teacher outputs; never creates a mixed pseudo-label."""
    policy = config or load_ablation_config()
    if output_directory.exists():
        raise FileExistsError(f"Refusing to overwrite teacher comparison: {output_directory}")
    if len(prediction_paths) < 2:
        raise TeacherAblationError("Comparison requires at least two separate teacher prediction files")
    frames: dict[str, pd.DataFrame] = {}
    required = {"cadt_record_id", "teacher_type", "teacher_name", "pseudo_label", "confidence", "prediction_margin"}
    for path in prediction_paths:
        frame = pd.read_csv(path)
        if missing := required - set(frame): raise TeacherAblationError(f"Prediction file lacks fields: {sorted(missing)}")
        identities = frame[["teacher_type", "teacher_name"]].drop_duplicates()
        if len(identities) != 1: raise TeacherAblationError("A prediction file mixes multiple teachers")
        name = f"{identities.iloc[0]['teacher_type']}:{identities.iloc[0]['teacher_name']}"
        if name in frames or frame["cadt_record_id"].duplicated().any(): raise TeacherAblationError("Duplicate teacher or CADT record IDs")
        frames[name] = frame.set_index("cadt_record_id").sort_index()
    reference = next(iter(frames.values())).index
    if any(not frame.index.equals(reference) for frame in frames.values()):
        raise TeacherAblationError("Teacher outputs do not describe the same CADT records")
    summary = [{"teacher": name, "records": len(frame), "mean_confidence": float(frame["confidence"].mean()),
        "std_confidence": float(frame["confidence"].std(ddof=0)), "mean_margin": float(frame["prediction_margin"].mean())}
        for name, frame in frames.items()]
    names = list(frames); agreements = []
    for left_index, left in enumerate(names):
        for right in names[left_index + 1:]:
            count = int((frames[left]["pseudo_label"] == frames[right]["pseudo_label"]).sum())
            agreements.append({"teacher_a": left, "teacher_b": right, "agreement_count": count,
                "record_count": len(reference), "agreement_rate": count / len(reference) if len(reference) else 0.0})
    output_directory.mkdir(parents=True, exist_ok=False)
    summary_path = output_directory / "teacher_confidence_summary.csv"; pd.DataFrame(summary).to_csv(summary_path, index=False)
    agreement_path = output_directory / "teacher_pairwise_agreement.csv"; pd.DataFrame(agreements).to_csv(agreement_path, index=False)
    payload = {"schema_version": "1.0", "mixed_predictions_created": False, "teacher_count": len(frames),
        "record_count": len(reference), "confidence_summary": summary, "pairwise_agreement": agreements}
    json_path = output_directory / "teacher_comparison.json"
    json_path.write_text(json.dumps(payload, indent=2, sort_keys=True, allow_nan=False) + "\n", encoding="utf-8")
    md_path = output_directory / "teacher_comparison.md"
    def markdown_table(rows: list[dict[str, Any]]) -> str:
        if not rows: return "_No rows._"
        columns = list(rows[0]); rendered = ["| " + " | ".join(columns) + " |", "| " + " | ".join("---" for _ in columns) + " |"]
        rendered.extend("| " + " | ".join(str(row[column]) for column in columns) + " |" for row in rows)
        return "\n".join(rendered)
    lines = ["# CADT teacher comparison", "", "No teacher predictions were mixed or ensembled.", "",
        "## Confidence", "", markdown_table(summary), "", "## Pairwise pseudo-label agreement", "",
        markdown_table(agreements), ""]
    md_path.write_text("\n".join(lines), encoding="utf-8")
    return {"json": json_path, "confidence_csv": summary_path, "agreement_csv": agreement_path, "markdown": md_path}
