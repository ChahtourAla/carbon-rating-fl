"""Prepare train/test partitions and preprocessing artifacts for FL training."""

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

DROP_COLS_MANUAL = [
    "project_name_canonical",
    "calyx_project_name",
    "bezero_description",
    "bezero_summary_analysis",
]


def detect_text_like_cols(frame, cols, max_unique_ratio=0.6, min_avg_len=60):
    """Heuristic to drop high-cardinality or long-text object columns."""
    text_like = []
    n_rows = len(frame)
    for c in cols:
        if frame[c].dtype != "object":
            continue
        s = frame[c].astype(str)
        nunique = s.nunique(dropna=False)
        avg_len = s.str.len().replace([float("inf"), float("-inf")], pd.NA).mean()
        if (nunique / max(n_rows, 1) > max_unique_ratio) or (avg_len >= min_avg_len):
            text_like.append(c)
    return text_like


def build_preprocessor(X):
    """Build a preprocessing pipeline for numeric and categorical columns."""
    # Normalize bool columns to int for stable downstream type handling.
    X = X.copy()
    for col in X.select_dtypes(include=["bool"]).columns:
        X[col] = X[col].astype("int64")

    # Infer column groups from dtypes to avoid hard-coding feature lists.
    num_cols = X.select_dtypes(include=["int64", "float64"]).columns.tolist()
    cat_cols = X.select_dtypes(exclude=["int64", "float64"]).columns.tolist()

    # Numeric: impute missing values, then scale.
    numeric_transformer = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]
    )

    # Categorical: impute missing values, then one-hot encode.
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

    # Combine numeric and categorical pipelines into a single transformer.
    preprocessor = ColumnTransformer(
        transformers=[
            ("num", numeric_transformer, num_cols),
            ("cat", categorical_transformer, cat_cols),
        ],
        remainder="drop",
        sparse_threshold=0.3,
    )
    return preprocessor

def safe_train_test_split(df, target_col, test_size, seed):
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
            "Stratified split failed; falling back to unstratified split. "
            f"Reason: {exc}"
        )
        return train_test_split(
            df,
            test_size=test_size,
            random_state=seed,
            stratify=None,
        )

def main():
    p = argparse.ArgumentParser()
    p.add_argument("--csv", required=True, help="Path to original dataset CSV")
    p.add_argument("--test-size", type=float, default=0.2)
    p.add_argument("--seed", type=int, default=42)
    args = p.parse_args()

    root = Path(__file__).resolve().parents[1]
    data_dir = root / "data"
    data_dir.mkdir(exist_ok=True)

    target_col = "final_rating"

    df = pd.read_csv(args.csv, low_memory=False)

    # Keep only rows with a target to prevent stratify errors.
    df = df.dropna(subset=[target_col]).copy()

    # Drop high-cardinality / long-text columns (matches notebook logic).
    feature_cols = [c for c in df.columns if c != target_col]
    drop_cols = sorted(
        {c for c in DROP_COLS_MANUAL if c in feature_cols}
        | set(detect_text_like_cols(df, feature_cols))
    )
    if drop_cols:
        print("Dropping text-like/high-cardinality columns:", drop_cols)
        df = df.drop(columns=drop_cols)

    train_df, test_df = safe_train_test_split(
        df,
        target_col=target_col,
        test_size=args.test_size,
        seed=args.seed,
    )

    # Create a stable mapping from TRAIN only (avoid label leakage).
    classes = sorted(train_df[target_col].dropna().unique().tolist())
    mapping = {c: i for i, c in enumerate(classes)}

    # Add numeric label columns using the training mapping.
    train_df["label"] = train_df[target_col].map(mapping).astype("int64")

    test_df = test_df.copy()
    unknown = set(test_df[target_col].dropna().unique()) - set(mapping)
    if unknown:
        warnings.warn(
            "Dropping test rows with labels not present in the training split: "
            f"{sorted(unknown)}"
        )
        test_df = test_df[~test_df[target_col].isin(unknown)].copy()
    if test_df.empty:
        raise ValueError(
            "Test split is empty after removing unseen labels. "
            "Increase dataset size or adjust split."
        )
    test_df["label"] = test_df[target_col].map(mapping).astype("int64")

    # Fit preprocessing ONLY on train to avoid test leakage.
    X_train = train_df.drop(columns=[target_col, "label"], errors="ignore")
    preproc = build_preprocessor(X_train)
    preproc.fit(X_train)

    # Save artifacts for later inference/training.
    (data_dir / "label_mapping.json").write_text(json.dumps(mapping, indent=2), encoding="utf-8")
    joblib.dump(preproc, data_dir / "preprocess.joblib")

    # Save the two CSVs used by FL.
    train_df.to_csv(data_dir / "global_train.csv", index=False)
    test_df.to_csv(data_dir / "global_test.csv", index=False)

    print("Saved:")
    print("- data/global_train.csv")
    print("- data/global_test.csv")
    print("- data/preprocess.joblib")
    print("- data/label_mapping.json")


if __name__ == "__main__":
    main()
