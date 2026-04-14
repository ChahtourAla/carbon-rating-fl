"""Prepare agency-mode train/test artifacts for Flower FL runs.

This script keeps IID/non-IID artifacts untouched and creates a separate
artifact set for the agency partition mode. Multi-agency projects are expanded
into one agency-local row per listed agency after a leakage-safe project-level
train/test split.
"""

from __future__ import annotations

import argparse
import json
import warnings
from pathlib import Path

import joblib
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

TARGET_COL = "final_rating"
LABEL_COL = "label"
PROJECT_KEY_COL = "project_key_primary"
SOURCE_AGENCIES_COL = "final_source_agencies"
AGENCY_NAME_COL = "agency_name"
AGENCY_RECORD_ID_COL = "agency_record_id"
DEFAULT_SOURCE_CSV = Path("data") / "step3_features_tree.csv"
METADATA_DROP_COLS = {
    TARGET_COL,
    LABEL_COL,
    PROJECT_KEY_COL,
    SOURCE_AGENCIES_COL,
    AGENCY_NAME_COL,
    AGENCY_RECORD_ID_COL,
}


def build_preprocessor(frame: pd.DataFrame) -> ColumnTransformer:
    """Build a preprocessing pipeline for numeric and categorical columns."""
    frame = frame.copy()
    for col in frame.select_dtypes(include=["bool"]).columns:
        frame[col] = frame[col].astype("int64")

    num_cols = frame.select_dtypes(include=["int64", "float64"]).columns.tolist()
    cat_cols = frame.select_dtypes(exclude=["int64", "float64"]).columns.tolist()

    numeric_transformer = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]
    )

    categorical_transformer = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            (
                "onehot",
                OneHotEncoder(
                    handle_unknown="infrequent_if_exist",
                    min_frequency=0.01,
                    sparse_output=True,
                ),
            ),
        ]
    )

    return ColumnTransformer(
        transformers=[
            ("num", numeric_transformer, num_cols),
            ("cat", categorical_transformer, cat_cols),
        ],
        remainder="drop",
        sparse_threshold=0.3,
    )


def safe_train_test_split(df: pd.DataFrame, target_col: str, test_size: float, seed: int):
    """Stratified split with fallback to unstratified on small/imbalanced data."""
    try:
        return train_test_split(
            df,
            test_size=test_size,
            random_state=seed,
            stratify=df[target_col],
        )
    except ValueError as exc:
        warnings.warn(
            "Stratified project split failed; falling back to unstratified split. "
            f"Reason: {exc}"
        )
        return train_test_split(
            df,
            test_size=test_size,
            random_state=seed,
            stratify=None,
        )


def _split_agencies(raw_value: object) -> list[str]:
    """Split a semicolon-separated agency list into normalized agency names."""
    if pd.isna(raw_value):
        return []
    agencies: list[str] = []
    seen: set[str] = set()
    for part in str(raw_value).split(";"):
        name = part.strip().lower()
        if not name or name in seen:
            continue
        seen.add(name)
        agencies.append(name)
    return agencies


def explode_agencies(frame: pd.DataFrame) -> pd.DataFrame:
    """Explode `final_source_agencies` into one row per agency-local record."""
    exploded = frame.copy()
    exploded[AGENCY_NAME_COL] = exploded[SOURCE_AGENCIES_COL].apply(_split_agencies)
    exploded = exploded.explode(AGENCY_NAME_COL, ignore_index=True)
    exploded = exploded.dropna(subset=[AGENCY_NAME_COL]).copy()
    exploded[AGENCY_NAME_COL] = exploded[AGENCY_NAME_COL].astype(str)
    return exploded


def assign_labels(
    train_df: pd.DataFrame,
    test_df: pd.DataFrame,
    target_col: str,
) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, int]]:
    """Create a train-derived label mapping and apply it to train/test."""
    classes = sorted(train_df[target_col].dropna().astype(str).unique().tolist())
    mapping = {label: idx for idx, label in enumerate(classes)}

    train_df = train_df.copy()
    train_df[LABEL_COL] = train_df[target_col].map(mapping).astype("int64")

    test_df = test_df.copy()
    unknown = set(test_df[target_col].dropna().astype(str).unique()) - set(mapping)
    if unknown:
        warnings.warn(
            "Dropping test rows with labels not present in the training split: "
            f"{sorted(unknown)}"
        )
        test_df = test_df[~test_df[target_col].isin(unknown)].copy()
    if test_df.empty:
        raise ValueError(
            "Agency test split is empty after removing unseen labels. "
            "Adjust the split or input data."
        )
    test_df[LABEL_COL] = test_df[target_col].map(mapping).astype("int64")
    return train_df, test_df, mapping


def create_manifest(train_df: pd.DataFrame) -> pd.DataFrame:
    """Create a stable manifest for agency-mode training rows."""
    manifest = train_df[[AGENCY_RECORD_ID_COL, PROJECT_KEY_COL, AGENCY_NAME_COL, LABEL_COL]].copy()
    manifest["split"] = "train"
    return manifest.sort_values([AGENCY_NAME_COL, PROJECT_KEY_COL, AGENCY_RECORD_ID_COL]).reset_index(
        drop=True
    )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--csv",
        default=str(DEFAULT_SOURCE_CSV),
        help="Path to the modeling-ready tree dataset with project_key_primary and final_source_agencies.",
    )
    parser.add_argument("--test-size", type=float, default=0.2)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    root = Path(__file__).resolve().parents[1]
    data_dir = root / "data"
    data_dir.mkdir(exist_ok=True)

    src = Path(args.csv)
    if not src.is_absolute():
        src = root / src
    if not src.exists():
        raise FileNotFoundError(f"Source CSV not found: {src}")

    df = pd.read_csv(src, low_memory=False)

    required_cols = {TARGET_COL, PROJECT_KEY_COL, SOURCE_AGENCIES_COL}
    missing = sorted(required_cols - set(df.columns))
    if missing:
        raise ValueError(f"Missing required columns in {src.name}: {missing}")

    df = df.dropna(subset=[TARGET_COL, PROJECT_KEY_COL, SOURCE_AGENCIES_COL]).copy()
    df[PROJECT_KEY_COL] = df[PROJECT_KEY_COL].astype(str)

    project_frame = df[[PROJECT_KEY_COL, TARGET_COL]].drop_duplicates(subset=[PROJECT_KEY_COL]).copy()
    train_projects, test_projects = safe_train_test_split(
        project_frame,
        target_col=TARGET_COL,
        test_size=args.test_size,
        seed=args.seed,
    )

    train_project_keys = set(train_projects[PROJECT_KEY_COL].tolist())
    test_project_keys = set(test_projects[PROJECT_KEY_COL].tolist())

    train_base = df[df[PROJECT_KEY_COL].isin(train_project_keys)].copy()
    test_base = df[df[PROJECT_KEY_COL].isin(test_project_keys)].copy()

    agency_train = explode_agencies(train_base)
    agency_test = explode_agencies(test_base)

    agency_train, agency_test, mapping = assign_labels(agency_train, agency_test, TARGET_COL)

    agency_train.insert(0, AGENCY_RECORD_ID_COL, range(len(agency_train)))
    agency_test.insert(0, AGENCY_RECORD_ID_COL, range(len(agency_test)))

    feature_frame = agency_train.drop(columns=list(METADATA_DROP_COLS), errors="ignore")
    preproc = build_preprocessor(feature_frame)
    preproc.fit(feature_frame)

    manifest = create_manifest(agency_train)

    (data_dir / "agency_label_mapping.json").write_text(
        json.dumps(mapping, indent=2),
        encoding="utf-8",
    )
    joblib.dump(preproc, data_dir / "agency_preprocess.joblib")
    agency_train.to_csv(data_dir / "agency_global_train.csv", index=False)
    agency_test.to_csv(data_dir / "agency_global_test.csv", index=False)
    manifest.to_csv(data_dir / "agency_client_manifest.csv", index=False)

    print("Saved:")
    print("- data/agency_global_train.csv")
    print("- data/agency_global_test.csv")
    print("- data/agency_preprocess.joblib")
    print("- data/agency_label_mapping.json")
    print("- data/agency_client_manifest.csv")


if __name__ == "__main__":
    main()
