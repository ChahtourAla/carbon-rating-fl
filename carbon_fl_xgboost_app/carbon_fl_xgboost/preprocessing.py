"""One leakage-safe preprocessing implementation for every model scenario."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from scipy import sparse
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from .feature_schema import DEFAULT_SCHEMA, REPO_ROOT, load_feature_schema, select_predictive_features
from .leakage_detector import assert_no_feature_leakage, assert_preprocessor_safe, detect_forbidden_features

DEFAULT_CONFIG = REPO_ROOT / "configs" / "preprocessing_v1.json"


class PreprocessingScopeError(ValueError):
    """Raised when data outside the human training split are offered for fitting."""


def load_preprocessing_config(path: Path = DEFAULT_CONFIG) -> dict[str, Any]:
    config = json.loads(path.read_text(encoding="utf-8"))
    if config.get("schema_version") != "1.0":
        raise ValueError("Preprocessing configuration schema_version must be 1.0")
    if config.get("fit_scope") != "human_training_only":
        raise ValueError("Preprocessing fit_scope must be human_training_only")
    if config.get("categorical", {}).get("handle_unknown") != "ignore":
        raise ValueError("preprocessing_v1 requires deterministic handle_unknown='ignore'")
    return config


def assert_human_training_fit_scope(frame: pd.DataFrame, split_role: str) -> None:
    if split_role != "human_training":
        raise PreprocessingScopeError(f"Preprocessing cannot be fitted on split role {split_role!r}")
    checks = {
        "has_cadt_predicted": lambda s: pd.to_numeric(s, errors="coerce").fillna(0).eq(0),
        "has_human_rating": lambda s: pd.to_numeric(s, errors="coerce").fillna(0).eq(1),
        "source_group": lambda s: s.fillna("").astype(str).str.lower().eq("human"),
    }
    for column, valid in checks.items():
        if column in frame and not bool(valid(frame[column]).all()):
            raise PreprocessingScopeError(f"Fit input contains non-human/CADT rows according to {column!r}")
    for column in ("label_source_type", "source_agency", "agency_name"):
        if column in frame:
            values = frame[column].fillna("").astype(str).str.lower()
            if bool(values.str.contains("cadt|pseudo", regex=True).any()):
                raise PreprocessingScopeError(f"Fit input contains CADT/pseudo-labeled rows according to {column!r}")
    if "split" in frame:
        allowed = {"train", "training", "human_training"}
        observed = set(frame["split"].dropna().astype(str).str.lower().unique())
        if not observed or not observed <= allowed:
            raise PreprocessingScopeError(f"Fit input contains non-training split values: {sorted(observed)}")


def build_preprocessor_from_config(
    feature_schema: dict[str, Any] | None = None,
    config: dict[str, Any] | None = None,
) -> ColumnTransformer:
    schema = feature_schema or load_feature_schema(DEFAULT_SCHEMA)
    policy = config or load_preprocessing_config()
    numeric = list(schema["included_numeric"])
    categorical = list(schema["included_categorical"])
    numeric_pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy=policy["numeric"]["imputation"])),
        ("scaler", StandardScaler()),
    ])
    categorical_pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy=policy["categorical"]["imputation"])),
        ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=True)),
    ])
    return ColumnTransformer(
        [("num", numeric_pipeline, numeric), ("cat", categorical_pipeline, categorical)],
        remainder=policy["column_transformer"]["remainder"],
        sparse_threshold=float(policy["column_transformer"]["sparse_threshold"]),
        verbose_feature_names_out=True,
    )


def fit_human_training_preprocessor(
    human_training: pd.DataFrame,
    *,
    split_role: str,
    feature_schema: dict[str, Any] | None = None,
    config: dict[str, Any] | None = None,
) -> ColumnTransformer:
    assert_human_training_fit_scope(human_training, split_role)
    schema = feature_schema or load_feature_schema(DEFAULT_SCHEMA)
    inputs = select_predictive_features(human_training, schema)
    preprocessor = build_preprocessor_from_config(schema, config)
    preprocessor.fit(inputs)
    assert_preprocessor_safe(preprocessor)
    return preprocessor


def transform_with_fitted_preprocessor(frame: pd.DataFrame, preprocessor: ColumnTransformer):
    assert_preprocessor_safe(preprocessor)
    return preprocessor.transform(select_predictive_features(frame))


def fitted_preprocessor_metadata(preprocessor: ColumnTransformer, *, seed: int) -> dict[str, Any]:
    assert_preprocessor_safe(preprocessor)
    numeric = preprocessor.named_transformers_["num"]
    categorical = preprocessor.named_transformers_["cat"]
    categories = categorical.named_steps["onehot"].categories_
    cat_inputs = list(preprocessor.transformers_[1][2])
    return {
        "preprocessing_version": load_preprocessing_config()["preprocessing_version"],
        "split_seed": int(seed),
        "fit_scope": "human_training_only",
        "input_feature_names": [str(x) for x in preprocessor.feature_names_in_],
        "output_feature_names": [str(x) for x in preprocessor.get_feature_names_out()],
        "numeric_imputer_statistics": {
            str(name): float(value) for name, value in zip(preprocessor.transformers_[0][2], numeric.named_steps["imputer"].statistics_, strict=True)
        },
        "numeric_scaler_mean": {
            str(name): float(value) for name, value in zip(preprocessor.transformers_[0][2], numeric.named_steps["scaler"].mean_, strict=True)
        },
        "categorical_vocabularies": {
            str(name): [None if pd.isna(value) else str(value) for value in values]
            for name, values in zip(cat_inputs, categories, strict=True)
        },
        "unknown_category_policy": "ignore_as_all_zero_one_hot_block",
    }


def prepare_project_feature_frame(frame: pd.DataFrame) -> pd.DataFrame:
    """Derive only the explicitly configured project-metadata features."""
    required = {"start_date_like", "methodology", "project_type", "project_subtype", "credits_amount_hint"}
    if missing := required - set(frame):
        raise PreprocessingScopeError(f"Project metadata lacks feature-engineering columns: {sorted(missing)}")
    result = frame.copy()
    parsed = pd.to_datetime(result["start_date_like"], errors="coerce", utc=True, format="mixed")
    methodology = result["methodology"].astype("string").str.strip()
    methodology_missing = result["methodology"].isna() | methodology.str.casefold().isin(
        {"", "missing", "nan", "none", "null", "unknown", "n/a", "na"}
    )
    result["credits_amount_hint"] = pd.to_numeric(result["credits_amount_hint"], errors="coerce")
    result["methodology_missing"] = methodology_missing.astype(int)
    result["start_year"] = parsed.dt.year.fillna(0).astype(int)
    result["start_month"] = parsed.dt.month.fillna(0).astype(int)
    result["start_quarter"] = result["start_month"].map(lambda value: ((value - 1) // 3) + 1 if value > 0 else 0).astype(int)
    result["start_dayofyear"] = parsed.dt.dayofyear.fillna(0).astype(int)
    result["start_date_missing"] = parsed.isna().astype(int)
    project_type = result["project_type"].astype("string").str.strip()
    subtype = result["project_subtype"].astype("string").str.strip()
    result["project_type_equals_subtype"] = (
        project_type.notna() & subtype.notna() & project_type.ne("") & project_type.eq(subtype)
    ).astype(int)
    return result


def _matrix_sha256(matrix: Any) -> str:
    digest = hashlib.sha256()
    if sparse.issparse(matrix):
        canonical = matrix.tocsr()
        for value in (canonical.data, canonical.indices, canonical.indptr, np.asarray(canonical.shape)):
            digest.update(np.ascontiguousarray(value).tobytes())
    else:
        dense = np.ascontiguousarray(matrix)
        digest.update(dense.tobytes()); digest.update(str(dense.shape).encode())
    return digest.hexdigest()


def fit_approved_seed_preprocessor(
    projects: pd.DataFrame, assignments: pd.DataFrame, *, seed: int,
    feature_schema: dict[str, Any] | None = None, config: dict[str, Any] | None = None,
) -> tuple[ColumnTransformer, dict[str, Any], dict[str, Any]]:
    schema = feature_schema or load_feature_schema(DEFAULT_SCHEMA)
    policy = config or load_preprocessing_config()
    selected = assignments.loc[pd.to_numeric(assignments["split_seed"], errors="coerce").eq(seed)].copy()
    if selected.empty or selected["project_group_id"].duplicated().any():
        raise PreprocessingScopeError(f"Seed {seed} lacks one unique assignment per project group")
    assignment_targets = selected[["project_group_id", "resolved_target_tier"]].copy()
    selected = selected.drop(columns="resolved_target_tier")
    joined = selected.merge(projects, on="project_group_id", how="left", validate="one_to_one")
    target_check = assignment_targets.merge(
        projects[["project_group_id", "resolved_target_tier"]],
        on="project_group_id",
        how="left",
        validate="one_to_one",
        suffixes=("_assignment", "_dataset"),
    )
    if not target_check["resolved_target_tier_assignment"].equals(
        target_check["resolved_target_tier_dataset"]
    ):
        raise PreprocessingScopeError(
            f"Seed {seed} split registry targets disagree with the approved dataset"
        )
    if joined["dataset_kind"].ne("human_only").any() or joined["resolved_target_tier"].isna().any():
        raise PreprocessingScopeError("Approved preprocessing source must be labeled human-only projects")
    joined = prepare_project_feature_frame(joined)
    frames = {name: joined.loc[joined["split"].eq(name)].copy() for name in ("train", "validation", "test")}
    if any(frame.empty for frame in frames.values()):
        raise PreprocessingScopeError("Training, validation, and test must all be present")
    train = frames["train"].copy()
    train["has_human_rating"] = 1; train["has_cadt_predicted"] = 0; train["source_group"] = "human"
    configured = schema["included_numeric"] + schema["included_categorical"]
    assert_no_feature_leakage(configured, stage="configured_features")
    raw_predictive = select_predictive_features(train, schema)
    assert_no_feature_leakage(raw_predictive.columns, stage="raw_predictive_inputs")
    preprocessor = fit_human_training_preprocessor(
        train, split_role="human_training", feature_schema=schema, config=policy
    )
    before = fitted_preprocessor_metadata(preprocessor, seed=seed)
    transformed = {
        name: transform_with_fitted_preprocessor(frame, preprocessor)
        for name, frame in frames.items()
    }
    after = fitted_preprocessor_metadata(preprocessor, seed=seed)
    if before != after:
        raise PreprocessingScopeError("Validation/test transformation changed fitted preprocessing state")
    assert_preprocessor_safe(preprocessor)
    leakage = {
        "raw_source_findings": detect_forbidden_features(joined.columns, stage="raw_source_columns"),
        "configured_feature_findings": detect_forbidden_features(configured, stage="configured_features"),
        "raw_predictive_findings": detect_forbidden_features(raw_predictive.columns, stage="raw_predictive_inputs"),
        "preprocessor_input_findings": detect_forbidden_features(preprocessor.feature_names_in_, stage="fitted_preprocessor_inputs"),
        "encoded_feature_findings": detect_forbidden_features(preprocessor.get_feature_names_out(), stage="final_encoded_features"),
        "status": "pass",
    }
    if any(leakage[key] for key in leakage if key != "raw_source_findings" and key != "status"):
        raise PreprocessingScopeError("Forbidden field entered a predictive preprocessing stage")
    transform_audit = {
        "seed": int(seed), "fit_split": "train", "fit_row_count": len(frames["train"]),
        "validation_row_count": len(frames["validation"]), "test_row_count": len(frames["test"]),
        "fit_called_on_validation": False, "fit_called_on_test": False, "fit_called_on_cadt": False,
        "fitted_state_unchanged_after_evaluation_transforms": True,
        "output_feature_count": len(preprocessor.get_feature_names_out()),
        "transformed_shapes": {name: list(matrix.shape) for name, matrix in transformed.items()},
        "transformed_sha256": {name: _matrix_sha256(matrix) for name, matrix in transformed.items()},
        "group_ids_sha256": {
            name: hashlib.sha256(("\n".join(sorted(frame["project_group_id"].astype(str))) + "\n").encode()).hexdigest()
            for name, frame in frames.items()
        },
    }
    return preprocessor, leakage, transform_audit


def save_preprocessor_bundle(
    preprocessor: ColumnTransformer,
    *,
    seed: int,
    output_root: Path,
    artifact_version: str,
    config: dict[str, Any] | None = None,
    leakage_audit: dict[str, Any] | None = None,
    transformation_audit: dict[str, Any] | None = None,
) -> Path:
    output_dir = output_root / artifact_version / f"seed_{int(seed)}"
    if output_dir.exists():
        raise FileExistsError(f"Refusing to overwrite preprocessing artifact directory: {output_dir}")
    output_dir.mkdir(parents=True, exist_ok=False)
    artifact_path = output_dir / "preprocessor.joblib"
    joblib.dump(preprocessor, artifact_path)
    metadata = fitted_preprocessor_metadata(preprocessor, seed=seed)
    if config is not None:
        metadata["preprocessing_version"] = config["preprocessing_version"]
    metadata["artifact_sha256"] = hashlib.sha256(artifact_path.read_bytes()).hexdigest()
    (output_dir / "preprocessor_metadata.json").write_text(
        json.dumps(metadata, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    (output_dir / "input_features.json").write_text(
        json.dumps(metadata["input_feature_names"], indent=2) + "\n", encoding="utf-8"
    )
    (output_dir / "output_features.json").write_text(
        json.dumps(metadata["output_feature_names"], indent=2) + "\n", encoding="utf-8"
    )
    if leakage_audit is not None:
        (output_dir / "leakage_audit.json").write_text(json.dumps(leakage_audit, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    if transformation_audit is not None:
        (output_dir / "transformation_audit.json").write_text(json.dumps(transformation_audit, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    files = sorted(path for path in output_dir.iterdir() if path.is_file())
    (output_dir / "artifact_hashes.json").write_text(json.dumps({
        "algorithm": "sha256", "files": {
            path.name: hashlib.sha256(path.read_bytes()).hexdigest() for path in files
        }
    }, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return output_dir
