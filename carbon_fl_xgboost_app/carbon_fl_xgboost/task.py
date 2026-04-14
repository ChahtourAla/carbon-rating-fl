"""Shared data loading and evaluation utilities for FL XGBoost runs."""

from __future__ import annotations

import json
import os
import warnings
from collections.abc import Iterable
from functools import lru_cache
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
import xgboost as xgb
from datasets import load_dataset
from flwr_datasets.partitioner import DirichletPartitioner, IidPartitioner, Partitioner
from sklearn.metrics import accuracy_score, f1_score
from sklearn.model_selection import train_test_split

DATA_DIR = Path(__file__).resolve().parents[1] / "data"

STANDARD_TRAIN = DATA_DIR / "global_train.csv"
STANDARD_TEST = DATA_DIR / "global_test.csv"
STANDARD_PREPROC = DATA_DIR / "preprocess.joblib"
STANDARD_MAPPING = DATA_DIR / "label_mapping.json"

AGENCY_TRAIN = DATA_DIR / "agency_global_train.csv"
AGENCY_TEST = DATA_DIR / "agency_global_test.csv"
AGENCY_PREPROC = DATA_DIR / "agency_preprocess.joblib"
AGENCY_MAPPING = DATA_DIR / "agency_label_mapping.json"
AGENCY_MANIFEST = DATA_DIR / "agency_client_manifest.csv"

TARGET_COL = "final_rating"
LABEL_COL = "label"
AGENCY_NAME_COL = "agency_name"
PROJECT_KEY_COL = "project_key_primary"
SOURCE_AGENCIES_COL = "final_source_agencies"
AGENCY_RECORD_ID_COL = "agency_record_id"

ENABLE_CLASS_WEIGHTING = os.getenv("CARBON_FL_CLASS_WEIGHTING", "1").lower() not in {"0", "false", "off"}
METADATA_DROP_COLS = {
    TARGET_COL,
    LABEL_COL,
    AGENCY_NAME_COL,
    PROJECT_KEY_COL,
    SOURCE_AGENCIES_COL,
    AGENCY_RECORD_ID_COL,
}


def _normalize_partition_type(partition_type: str) -> str:
    """Normalize supported partition mode names."""
    normalized = str(partition_type).strip().lower().replace("_", "-")
    if normalized in {"non-iid", "noniid"}:
        return "dirichlet"
    return normalized


def _dataset_mode(partition_type: str) -> str:
    """Map partition mode to artifact family."""
    return "agency" if _normalize_partition_type(partition_type) == "agency" else "standard"


def _paths_for_mode(mode: str) -> tuple[Path, Path, Path, Path]:
    """Return train/test/artifact paths for the selected dataset mode."""
    if mode == "agency":
        return AGENCY_TRAIN, AGENCY_TEST, AGENCY_PREPROC, AGENCY_MAPPING
    return STANDARD_TRAIN, STANDARD_TEST, STANDARD_PREPROC, STANDARD_MAPPING


@lru_cache(maxsize=2)
def _load_artifacts(mode: str) -> tuple[Any, dict[str, int]]:
    """Load preprocessing pipeline and class mapping from disk."""
    _train_path, _test_path, preproc_path, mapping_path = _paths_for_mode(mode)
    preproc = joblib.load(preproc_path)
    mapping = json.loads(mapping_path.read_text(encoding="utf-8"))
    return preproc, mapping


@lru_cache(maxsize=2)
def _load_class_weights(mode: str) -> dict[int, float]:
    """Compute inverse-frequency class weights from the selected training split."""
    if not ENABLE_CLASS_WEIGHTING:
        return {}

    train_path, _test_path, _preproc_path, _mapping_path = _paths_for_mode(mode)
    _, mapping = _load_artifacts(mode)
    train_df = pd.read_csv(train_path, low_memory=False)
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


@lru_cache(maxsize=1)
def _load_agency_train_frame() -> pd.DataFrame:
    """Load the agency-mode training dataframe once."""
    if not AGENCY_TRAIN.exists():
        raise FileNotFoundError(
            f"Missing {AGENCY_TRAIN}. Run scripts/make_agency_partitions.py first."
        )
    return pd.read_csv(AGENCY_TRAIN, low_memory=False)


@lru_cache(maxsize=1)
def _load_agency_test_frame() -> pd.DataFrame:
    """Load the agency-mode test dataframe once."""
    if not AGENCY_TEST.exists():
        raise FileNotFoundError(
            f"Missing {AGENCY_TEST}. Run scripts/make_agency_partitions.py first."
        )
    return pd.read_csv(AGENCY_TEST, low_memory=False)


@lru_cache(maxsize=1)
def _load_agency_manifest() -> pd.DataFrame:
    """Load the manifest describing agency training rows."""
    if not AGENCY_MANIFEST.exists():
        raise FileNotFoundError(
            f"Missing {AGENCY_MANIFEST}. Run scripts/make_agency_partitions.py first."
        )
    return pd.read_csv(AGENCY_MANIFEST, low_memory=False)


@lru_cache(maxsize=8)
def _get_partitioner(
    num_partitions: int,
    seed: int,
    partition_type: str,
    partition_label_column: str,
    partition_alpha: float,
    partition_min_size: int,
) -> Partitioner:
    """Create or reuse the configured IID/Dirichlet partitioner."""
    ds = load_dataset("csv", data_files=str(STANDARD_TRAIN))
    hf_ds = ds["train"] if isinstance(ds, dict) and "train" in ds else ds
    hf_ds = hf_ds.shuffle(seed=seed)

    normalized_type = _normalize_partition_type(partition_type)

    if normalized_type == "iid":
        partitioner = IidPartitioner(num_partitions=num_partitions)
    elif normalized_type == "dirichlet":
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
            "Unsupported partition-type. Use 'iid', 'dirichlet', or 'agency'."
        )

    partitioner.dataset = hf_ds
    return partitioner


def _parse_active_agencies(active_agencies: str, available_agencies: Iterable[str]) -> list[str]:
    """Resolve and validate the selected agency subset."""
    available = sorted({str(value).strip().lower() for value in available_agencies if str(value).strip()})
    text = str(active_agencies).strip().lower()
    if not text or text == "all":
        return available

    tokens = [token.strip().lower() for token in text.replace(";", ",").split(",") if token.strip()]
    if not tokens:
        return available

    invalid = sorted(set(tokens) - set(available))
    if invalid:
        raise ValueError(
            f"Unknown active-agencies values: {invalid}. Available agencies: {available}"
    )
    return sorted(dict.fromkeys(tokens))


def resolve_active_agencies(active_agencies: str) -> list[str]:
    """Return the normalized active-agency selection for agency mode."""
    manifest = _load_agency_manifest()
    return _parse_active_agencies(active_agencies, manifest[AGENCY_NAME_COL].tolist())


def _normalize_agency_test_scope(value: str) -> str:
    """Validate the agency evaluation scope."""
    scope = str(value).strip().lower()
    if scope not in {"selected", "all"}:
        raise ValueError(
            f"Unsupported agency-test-scope={value!r}. Use 'selected' or 'all'."
        )
    return scope


def _allocate_clients_per_agency(
    counts: pd.Series,
    num_partitions: int,
) -> dict[str, int]:
    """Allocate client slots proportionally, with at least one per active agency."""
    positive = counts[counts > 0].sort_index()
    if positive.empty:
        raise ValueError("No rows available for the selected agencies.")

    agencies = positive.index.tolist()
    if num_partitions < len(agencies):
        raise ValueError(
            f"num-partitions={num_partitions} is smaller than the number of active agencies "
            f"({len(agencies)}). Increase the client count or reduce active-agencies."
        )

    allocation = {agency: 1 for agency in agencies}
    remaining = num_partitions - len(agencies)
    if remaining <= 0:
        return allocation

    total = float(positive.sum())
    quotas = (positive / total) * remaining
    floor_add = np.floor(quotas).astype(int)
    for agency, extra in floor_add.items():
        allocation[agency] += int(extra)

    leftover = remaining - int(floor_add.sum())
    if leftover > 0:
        remainders = (quotas - floor_add).sort_values(ascending=False)
        for agency in remainders.index[:leftover]:
            allocation[str(agency)] += 1

    return allocation


def _build_agency_partition_ids(
    num_partitions: int,
    seed: int,
    active_agencies: str,
) -> dict[int, np.ndarray]:
    """Create deterministic partition-to-record-id mapping for agency mode."""
    manifest = _load_agency_manifest()
    selected_agencies = _parse_active_agencies(active_agencies, manifest[AGENCY_NAME_COL].tolist())
    filtered = manifest[manifest[AGENCY_NAME_COL].isin(selected_agencies)].copy()
    counts = filtered[AGENCY_NAME_COL].value_counts().sort_index()
    allocation = _allocate_clients_per_agency(counts, num_partitions)

    partition_map: dict[int, np.ndarray] = {}
    next_partition_id = 0

    for agency in sorted(selected_agencies):
        agency_rows = filtered[filtered[AGENCY_NAME_COL] == agency].copy()
        agency_rows = agency_rows.sample(frac=1.0, random_state=seed).reset_index(drop=True)
        record_ids = agency_rows[AGENCY_RECORD_ID_COL].to_numpy(dtype=int)
        chunks = np.array_split(record_ids, allocation[agency])
        for chunk in chunks:
            partition_map[next_partition_id] = np.asarray(chunk, dtype=int)
            next_partition_id += 1

    if next_partition_id != num_partitions:
        raise RuntimeError(
            f"Agency partition builder created {next_partition_id} partitions, expected {num_partitions}."
        )

    return partition_map


def _load_agency_client_dataframe(
    partition_id: int,
    num_partitions: int,
    seed: int,
    active_agencies: str,
) -> pd.DataFrame:
    """Load a single agency-mode client partition as a pandas DataFrame."""
    partition_map = _build_agency_partition_ids(num_partitions, seed, active_agencies)
    if partition_id not in partition_map:
        raise KeyError(f"Unknown agency partition-id={partition_id} for num_partitions={num_partitions}")

    selected_ids = partition_map[partition_id]
    train_df = _load_agency_train_frame()
    selected = train_df[train_df[AGENCY_RECORD_ID_COL].isin(selected_ids)].copy()
    if selected.empty:
        raise ValueError(
            f"Agency partition {partition_id} is empty. Reduce num-partitions or adjust active-agencies."
        )
    return selected


def load_client_dataframe(
    partition_id: int,
    num_partitions: int,
    seed: int,
    partition_type: str = "iid",
    partition_label_column: str = LABEL_COL,
    partition_alpha: float = 0.5,
    partition_min_size: int = 10,
    active_agencies: str = "all",
) -> pd.DataFrame:
    """Load a single client partition as a pandas DataFrame."""
    normalized_type = _normalize_partition_type(partition_type)

    if normalized_type == "agency":
        return _load_agency_client_dataframe(
            partition_id=partition_id,
            num_partitions=num_partitions,
            seed=seed,
            active_agencies=active_agencies,
        )

    if not STANDARD_TRAIN.exists():
        raise FileNotFoundError(f"Missing {STANDARD_TRAIN}. Run scripts/make_partitions.py first.")

    partitioner = _get_partitioner(
        num_partitions=num_partitions,
        seed=seed,
        partition_type=normalized_type,
        partition_label_column=partition_label_column,
        partition_alpha=partition_alpha,
        partition_min_size=partition_min_size,
    )
    part = partitioner.load_partition(partition_id=partition_id)
    return part.to_pandas()


def transform_to_dmatrix(
    df: pd.DataFrame,
    preproc,
    mapping: dict[str, int],
    use_class_weights: bool = False,
    mode: str = "standard",
) -> xgb.DMatrix:
    """Apply preprocessing and convert a dataframe into an XGBoost DMatrix."""
    df = df.dropna(subset=[TARGET_COL]).copy()
    y = df[TARGET_COL].map(mapping)
    if y.isna().any():
        missing = sorted(set(df.loc[y.isna(), TARGET_COL].astype(str).tolist()))
        raise ValueError(
            "Found labels in data that are missing from the active label mapping: "
            f"{missing}."
        )
    y = y.astype("int64").to_numpy()
    X = df.drop(columns=list(METADATA_DROP_COLS), errors="ignore")

    for col in X.select_dtypes(include=["bool"]).columns:
        X[col] = X[col].astype("int64")

    X_trans = preproc.transform(X)

    sample_weight = None
    if use_class_weights:
        class_weights = _load_class_weights(mode)
        if class_weights:
            sample_weight = (
                pd.Series(y).map(class_weights).fillna(1.0).astype("float32").to_numpy()
            )

    return xgb.DMatrix(X_trans, label=y, weight=sample_weight)


@lru_cache(maxsize=32)
def load_data(
    partition_id: int,
    num_partitions: int,
    valid_fraction: float = 0.2,
    seed: int = 42,
    partition_type: str = "iid",
    partition_label_column: str = LABEL_COL,
    partition_alpha: float = 0.5,
    partition_min_size: int = 10,
    active_agencies: str = "all",
) -> tuple[xgb.DMatrix, xgb.DMatrix, int, int]:
    """Load a client partition and split it into train/validation DMatrices."""
    mode = _dataset_mode(partition_type)
    preproc, mapping = _load_artifacts(mode)

    df = load_client_dataframe(
        partition_id=partition_id,
        num_partitions=num_partitions,
        seed=seed,
        partition_type=partition_type,
        partition_label_column=partition_label_column,
        partition_alpha=partition_alpha,
        partition_min_size=partition_min_size,
        active_agencies=active_agencies,
    )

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
            f"(partition_id={partition_id}). Falling back to an unstratified split. "
            f"Reason: {exc}"
        )
        df_train, df_valid = train_test_split(
            df,
            test_size=valid_fraction,
            random_state=seed,
            stratify=None,
        )

    dtrain = transform_to_dmatrix(df_train, preproc, mapping, use_class_weights=True, mode=mode)
    dvalid = transform_to_dmatrix(df_valid, preproc, mapping, mode=mode)
    return dtrain, dvalid, df_train.shape[0], df_valid.shape[0]


def load_global_test(
    partition_type: str = "iid",
    active_agencies: str = "all",
    agency_test_scope: str = "selected",
) -> xgb.DMatrix:
    """Load the shared global test set as a DMatrix for server evaluation."""
    mode = _dataset_mode(partition_type)
    preproc, mapping = _load_artifacts(mode)

    if mode == "agency":
        df = _load_agency_test_frame().copy()
        scope = _normalize_agency_test_scope(agency_test_scope)
        if scope == "selected":
            selected_agencies = _parse_active_agencies(active_agencies, df[AGENCY_NAME_COL].tolist())
            df = df[df[AGENCY_NAME_COL].isin(selected_agencies)].copy()
        if df.empty:
            raise ValueError(
                "Agency global test split is empty after applying active-agencies filter."
            )
        return transform_to_dmatrix(df, preproc, mapping, mode=mode)

    df = pd.read_csv(STANDARD_TEST, low_memory=False)
    return transform_to_dmatrix(df, preproc, mapping, mode=mode)


def _pred_to_labels(pred: np.ndarray, num_class: int) -> np.ndarray:
    """Convert raw prediction scores into class indices."""
    if pred.ndim == 1:
        if num_class > 1 and pred.size % num_class == 0:
            reshaped = pred.reshape(-1, num_class)
            if np.allclose(reshaped.sum(axis=1), 1.0, atol=1e-3):
                return reshaped.argmax(axis=1)
        if num_class <= 2:
            if np.issubdtype(pred.dtype, np.integer):
                return pred.astype(int)
            return (pred >= 0.5).astype(int)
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
    for key, value in flat.items():
        if sep not in key:
            out[key] = value
            continue
        head, tail = key.split(sep, 1)
        out.setdefault(head, {})
        out[head][tail] = value
    for key, value in list(out.items()):
        if isinstance(value, dict):
            out[key] = unflatten_dict(value, sep=sep)
    return out


def replace_keys(obj: Any) -> Any:
    """Normalize config keys by replacing '-' with '_' recursively."""
    if isinstance(obj, dict):
        return {str(key).replace("-", "_"): replace_keys(value) for key, value in obj.items()}
    if isinstance(obj, list):
        return [replace_keys(item) for item in obj]
    return obj


def ensure_num_class(params: dict[str, Any], partition_type: str = "iid") -> int:
    """Validate or set num_class based on the active label mapping."""
    mode = _dataset_mode(partition_type)
    _, mapping = _load_artifacts(mode)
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
            f"num_class ({current_int}) does not match the active label mapping ({expected}). "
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
    for _ in range(num_local_round):
        bst_input.update(dtrain, bst_input.num_boosted_rounds())

    start = bst_input.num_boosted_rounds() - num_local_round
    end = bst_input.num_boosted_rounds()
    return bst_input[start:end]
