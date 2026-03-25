"""Shared data loading and evaluation utilities for FL XGBoost runs."""

from __future__ import annotations

import json
from functools import lru_cache
from pathlib import Path
from typing import Any
import warnings
import os

import joblib
import numpy as np
import pandas as pd
import xgboost as xgb
from datasets import load_dataset
from flwr_datasets.partitioner import DirichletPartitioner, IidPartitioner, Partitioner
from sklearn.metrics import accuracy_score, f1_score
from sklearn.model_selection import train_test_split

DATA_DIR = Path(__file__).resolve().parents[1] / "data"
GLOBAL_TRAIN = DATA_DIR / "global_train.csv"
GLOBAL_TEST = DATA_DIR / "global_test.csv"
TARGET_COL = "final_rating"
LABEL_COL = "label"
ENABLE_CLASS_WEIGHTING = os.getenv("CARBON_FL_CLASS_WEIGHTING", "1").lower() not in {"0", "false", "off"}


@lru_cache(maxsize=1)
def _load_artifacts() -> tuple[Any, dict[str, int]]:
    """Load preprocessing pipeline and class mapping from disk."""
    preproc = joblib.load(DATA_DIR / "preprocess.joblib")
    mapping = json.loads((DATA_DIR / "label_mapping.json").read_text(encoding="utf-8"))
    return preproc, mapping


@lru_cache(maxsize=1)
def _load_class_weights() -> dict[int, float]:
    """Compute inverse-frequency class weights from the global training split."""
    if not ENABLE_CLASS_WEIGHTING:
        return {}

    _, mapping = _load_artifacts()
    train_df = pd.read_csv(GLOBAL_TRAIN, low_memory=False)
    y = train_df[TARGET_COL].map(mapping).dropna().astype("int64")
    if len(y) == 0:
        return {}

    total = y.shape[0]
    class_counts = y.value_counts().sort_index()
    n_classes = max(len(mapping), 1)
    base = float(total) / n_classes

    weights: dict[int, float] = {
        int(label): float(base / count) if count else 1.0
        for label, count in class_counts.items()
    }
    for cls in mapping.values():
        weights.setdefault(int(cls), 1.0)
    return weights


@lru_cache(maxsize=8)
def _get_partitioner(
    num_partitions: int,
    seed: int,
    partition_type: str,
    partition_label_column: str,
    partition_alpha: float,
    partition_min_size: int,
) -> Partitioner:
    """Create or reuse the configured partitioner for the global training dataset."""
    ds = load_dataset("csv", data_files=str(GLOBAL_TRAIN))
    hf_ds = ds["train"] if isinstance(ds, dict) and "train" in ds else ds

    # Shuffle once so partitions are stable across runs.
    hf_ds = hf_ds.shuffle(seed=seed)

    normalized_type = str(partition_type).strip().lower().replace("_", "-")

    if normalized_type == "iid":
        partitioner = IidPartitioner(num_partitions=num_partitions)
    elif normalized_type in {"dirichlet", "non-iid", "noniid"}:
        if partition_label_column not in hf_ds.column_names:
            raise ValueError(
                f"partition-label-column '{partition_label_column}' not found in dataset columns "
                f"{hf_ds.column_names}"
            )
        partitioner = DirichletPartitioner(
            num_partitions=num_partitions,
            partition_by=partition_label_column,
            alpha=partition_alpha,
            min_partition_size=partition_min_size,
            seed=seed,
        )
    else:
        raise ValueError(
            "Unsupported partition-type. Use 'iid' or 'dirichlet' "
            "(alias 'non-iid' is also accepted)."
        )

    partitioner.dataset = hf_ds
    return partitioner


def load_client_dataframe(
    partition_id: int,
    num_partitions: int,
    seed: int,
    partition_type: str = "iid",
    partition_label_column: str = LABEL_COL,
    partition_alpha: float = 0.5,
    partition_min_size: int = 10,
) -> pd.DataFrame:
    """Load a single client partition as a pandas DataFrame."""
    if not GLOBAL_TRAIN.exists():
        raise FileNotFoundError(f"Missing {GLOBAL_TRAIN}. Run scripts/make_partitions.py first.")

    partitioner = _get_partitioner(
        num_partitions=num_partitions,
        seed=seed,
        partition_type=partition_type,
        partition_label_column=partition_label_column,
        partition_alpha=partition_alpha,
        partition_min_size=partition_min_size,
    )
    part = partitioner.load_partition(partition_id=partition_id)

    # Convert to pandas to keep preprocessing logic consistent.
    return part.to_pandas()


def transform_to_dmatrix(
    df: pd.DataFrame,
    preproc,
    mapping: dict[str, int],
    use_class_weights: bool = False,
) -> xgb.DMatrix:
    """Apply preprocessing and convert a dataframe into an XGBoost DMatrix."""
    df = df.dropna(subset=[TARGET_COL]).copy()
    y = df[TARGET_COL].map(mapping)
    if y.isna().any():
        missing = sorted(set(df.loc[y.isna(), TARGET_COL].astype(str).tolist()))
        raise ValueError(
            "Found labels in data that are missing from label_mapping.json: "
            f"{missing}. Recreate artifacts with scripts/make_partitions.py."
        )
    y = y.astype("int64").to_numpy()
    X = df.drop(columns=[TARGET_COL, LABEL_COL], errors="ignore")

    # Cast bool to int for stable numeric handling.
    for col in X.select_dtypes(include=["bool"]).columns:
        X[col] = X[col].astype("int64")

    X_trans = preproc.transform(X)

    sample_weight = None
    if use_class_weights:
        class_weights = _load_class_weights()
        if class_weights:
            sample_weight = pd.Series(y).map(class_weights).fillna(1.0).astype("float32").to_numpy()

    return xgb.DMatrix(X_trans, label=y, weight=sample_weight)


@lru_cache(maxsize=16)
def load_data(
    partition_id: int,
    num_partitions: int,
    valid_fraction: float = 0.2,
    seed: int = 42,
    partition_type: str = "iid",
    partition_label_column: str = LABEL_COL,
    partition_alpha: float = 0.5,
    partition_min_size: int = 10,
) -> tuple[xgb.DMatrix, xgb.DMatrix, int, int]:
    """Load a client partition and split it into train/validation DMatrices."""
    preproc, mapping = _load_artifacts()

    df = load_client_dataframe(
        partition_id=partition_id,
        num_partitions=num_partitions,
        seed=seed,
        partition_type=partition_type,
        partition_label_column=partition_label_column,
        partition_alpha=partition_alpha,
        partition_min_size=partition_min_size,
    )

    # Ensure label exists for stratified splitting.
    if LABEL_COL not in df.columns:
        df = df.dropna(subset=[TARGET_COL]).copy()
        df[LABEL_COL] = df[TARGET_COL].map(mapping).astype("int64")

    try:
        df_train, df_valid = train_test_split(
            df,
            test_size=valid_fraction,
            random_state=seed,
            stratify=df[LABEL_COL],
        )
    except ValueError as exc:
        warnings.warn(
            "Stratified split failed for this client partition "
            f"(partition_id={partition_id}). Falling back to an unstratified "
            f"split. Reason: {exc}"
        )
        df_train, df_valid = train_test_split(
            df,
            test_size=valid_fraction,
            random_state=seed,
            stratify=None,
        )

    dtrain = transform_to_dmatrix(df_train, preproc, mapping, use_class_weights=True)
    dvalid = transform_to_dmatrix(df_valid, preproc, mapping)
    return dtrain, dvalid, df_train.shape[0], df_valid.shape[0]


def load_global_test() -> xgb.DMatrix:
    """Load the shared global test set as a DMatrix for server evaluation."""
    preproc, mapping = _load_artifacts()
    df = pd.read_csv(GLOBAL_TEST, low_memory=False)
    return transform_to_dmatrix(df, preproc, mapping)


def _pred_to_labels(pred: np.ndarray, num_class: int) -> np.ndarray:
    """Convert raw prediction scores into class indices."""
    if pred.ndim == 1:
        if num_class > 1 and pred.size % num_class == 0:
            reshaped = pred.reshape(-1, num_class)
            # Softprob outputs sum to ~1; detect and use argmax.
            if np.allclose(reshaped.sum(axis=1), 1.0, atol=1e-3):
                return reshaped.argmax(axis=1)
        if num_class <= 2:
            # Binary: treat as probability/logit output (or labels if already int).
            if np.issubdtype(pred.dtype, np.integer):
                return pred.astype(int)
            return (pred >= 0.5).astype(int)
        # Multi-class softmax can return class labels as a 1D vector.
        return pred.astype(int)
    return pred.argmax(axis=1)


def evaluate_booster(bst: xgb.Booster, dmat: xgb.DMatrix, num_class: int) -> dict[str, float]:
    """Compute accuracy and F1 metrics for a booster on a DMatrix."""
    pred = bst.predict(dmat)
    y_true = dmat.get_label().astype(int)
    y_pred = _pred_to_labels(pred, num_class=num_class)

    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "f1_macro": float(f1_score(y_true, y_pred, average="macro")),
        "f1_weighted": float(f1_score(y_true, y_pred, average="weighted")),
    }


def unflatten_dict(flat: dict[str, Any], sep: str = ".") -> dict[str, Any]:
    """Expand dotted keys into nested dictionaries."""
    out: dict[str, Any] = {}
    for k, v in flat.items():
        if sep not in k:
            out[k] = v
            continue
        head, tail = k.split(sep, 1)
        out.setdefault(head, {})
        out[head][tail] = v
    for k, v in list(out.items()):
        if isinstance(v, dict):
            out[k] = unflatten_dict(v, sep=sep)
    return out


def replace_keys(obj: Any) -> Any:
    """Normalize config keys by replacing '-' with '_' recursively."""
    if isinstance(obj, dict):
        return {str(k).replace("-", "_"): replace_keys(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [replace_keys(x) for x in obj]
    return obj


def ensure_num_class(params: dict[str, Any]) -> int:
    """Validate or set num_class based on the label mapping."""
    _, mapping = _load_artifacts()
    expected = len(mapping)
    current = params.get("num_class")
    if current is None:
        params["num_class"] = expected
        return expected
    try:
        current_int = int(current)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"num_class must be an int-like value, got {current!r}") from exc
    if current_int != expected:
        raise ValueError(
            f"num_class ({current_int}) does not match label_mapping.json ({expected}). "
            "Update pyproject.toml or regenerate artifacts."
        )
    params["num_class"] = current_int
    return current_int


def local_boost_and_slice(
    bst_input: xgb.Booster,
    num_local_round: int,
    dtrain: xgb.DMatrix,
) -> xgb.Booster:
    """Update a global booster locally and return only the new trees."""
    # Update trees based on local training data.
    for _ in range(num_local_round):
        bst_input.update(dtrain, bst_input.num_boosted_rounds())

    # Extract only the last N boosting rounds (the local update).
    start = bst_input.num_boosted_rounds() - num_local_round
    end = bst_input.num_boosted_rounds()
    return bst_input[start:end]
