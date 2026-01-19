"""Prepare train/test partitions and preprocessing artifacts for FL training."""

import argparse
import json
from pathlib import Path

import joblib
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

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
            ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=True)),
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

    # Create a stable mapping (e.g., Tier 1/2/3 -> 0/1/2).
    classes = sorted(df[target_col].dropna().unique().tolist())
    mapping = {c: i for i, c in enumerate(classes)}

    # Add numeric label column to enable stratified splitting.
    df["label"] = df[target_col].map(mapping).astype("int64")

    train_df, test_df = train_test_split(
        df,
        test_size=args.test_size,
        random_state=args.seed,
        stratify=df["label"],
    )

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
