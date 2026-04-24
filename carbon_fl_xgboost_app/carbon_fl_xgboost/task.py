"""Shared data loading and evaluation utilities for CADT-aware FL XGBoost runs."""

from __future__ import annotations

import json
import warnings
from collections.abc import Iterable
from functools import lru_cache
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
import xgboost as xgb
from sklearn.metrics import accuracy_score, f1_score
from sklearn.model_selection import train_test_split

DATA_DIR = Path(__file__).resolve().parents[1] / "data"

STANDARD_TRAIN = DATA_DIR / "global_train.csv"
STANDARD_VAL = DATA_DIR / "global_val.csv"
STANDARD_TEST = DATA_DIR / "global_test.csv"
STANDARD_PREPROC = DATA_DIR / "preprocess.joblib"
STANDARD_MAPPING = DATA_DIR / "label_mapping.json"

AGENCY_TRAIN = DATA_DIR / "agency_global_train.csv"
AGENCY_VAL = DATA_DIR / "agency_global_val.csv"
AGENCY_TEST = DATA_DIR / "agency_global_test.csv"
AGENCY_PREPROC = DATA_DIR / "agency_preprocess.joblib"
AGENCY_MAPPING = DATA_DIR / "agency_label_mapping.json"
AGENCY_MANIFEST = DATA_DIR / "agency_client_manifest.csv"

TARGET_COL = "y_encoded"
DISPLAY_TARGET = "final_tier"
LABEL_COL = "label"
AGENCY_NAME_COL = "agency_name"
PROJECT_KEY_COL = "project_key_primary"
PROJECT_GROUP_COL = "project_group_id"
HUMAN_AGENCIES_COL = "human_agencies"
AGENCY_RECORD_ID_COL = "agency_record_id"
SAMPLE_WEIGHT_COL = "sample_weight"

STANDARD_DROP_COLS = {
    TARGET_COL,
    DISPLAY_TARGET,
    "final_rating",
    LABEL_COL,
    PROJECT_GROUP_COL,
    PROJECT_KEY_COL,
    "label_source_type",
    "has_human_rating",
    "has_cadt_predicted",
    "source_group",
    SAMPLE_WEIGHT_COL,
    "domain_score",
    "cadt_reliability_score",
    HUMAN_AGENCIES_COL,
    AGENCY_NAME_COL,
    AGENCY_RECORD_ID_COL,
}
AGENCY_DROP_COLS = set(STANDARD_DROP_COLS)


def _normalize_partition_type(partition_type: str) -> str:
    normalized = str(partition_type).strip().lower().replace("_", "-")
    if normalized in {"non-iid", "noniid"}:
        return "dirichlet"
    return normalized


def _dataset_mode(partition_type: str) -> str:
    return "agency" if _normalize_partition_type(partition_type) == "agency" else "standard"


def _paths_for_mode(mode: str) -> tuple[Path, Path, Path, Path, Path]:
    if mode == "agency":
        return AGENCY_TRAIN, AGENCY_VAL, AGENCY_TEST, AGENCY_PREPROC, AGENCY_MAPPING
    return STANDARD_TRAIN, STANDARD_VAL, STANDARD_TEST, STANDARD_PREPROC, STANDARD_MAPPING


def _feature_drop_cols(mode: str) -> set[str]:
    return AGENCY_DROP_COLS if mode == "agency" else STANDARD_DROP_COLS


@lru_cache(maxsize=2)
def _load_artifacts(mode: str) -> tuple[Any, dict[str, int]]:
    _train_path, _val_path, _test_path, preproc_path, mapping_path = _paths_for_mode(mode)
    preproc = joblib.load(preproc_path)
    raw_mapping = json.loads(mapping_path.read_text(encoding="utf-8"))
    mapping = {str(key): int(value) for key, value in raw_mapping.items()}
    return preproc, mapping


@lru_cache(maxsize=1)
def _load_standard_train_frame() -> pd.DataFrame:
    if not STANDARD_TRAIN.exists():
        raise FileNotFoundError(f"Missing {STANDARD_TRAIN}. Run scripts/make_partitions.py first.")
    return pd.read_csv(STANDARD_TRAIN, low_memory=False)


@lru_cache(maxsize=1)
def _load_agency_train_frame() -> pd.DataFrame:
    if not AGENCY_TRAIN.exists():
        raise FileNotFoundError(f"Missing {AGENCY_TRAIN}. Run scripts/make_agency_partitions.py first.")
    return pd.read_csv(AGENCY_TRAIN, low_memory=False)


@lru_cache(maxsize=1)
def _load_standard_val_frame() -> pd.DataFrame:
    if not STANDARD_VAL.exists():
        raise FileNotFoundError(f"Missing {STANDARD_VAL}. Run scripts/make_partitions.py first.")
    return pd.read_csv(STANDARD_VAL, low_memory=False)


@lru_cache(maxsize=1)
def _load_standard_test_frame() -> pd.DataFrame:
    if not STANDARD_TEST.exists():
        raise FileNotFoundError(f"Missing {STANDARD_TEST}. Run scripts/make_partitions.py first.")
    return pd.read_csv(STANDARD_TEST, low_memory=False)


@lru_cache(maxsize=1)
def _load_agency_val_frame() -> pd.DataFrame:
    if not AGENCY_VAL.exists():
        raise FileNotFoundError(f"Missing {AGENCY_VAL}. Run scripts/make_agency_partitions.py first.")
    return pd.read_csv(AGENCY_VAL, low_memory=False)


@lru_cache(maxsize=1)
def _load_agency_test_frame() -> pd.DataFrame:
    if not AGENCY_TEST.exists():
        raise FileNotFoundError(f"Missing {AGENCY_TEST}. Run scripts/make_agency_partitions.py first.")
    return pd.read_csv(AGENCY_TEST, low_memory=False)


@lru_cache(maxsize=1)
def _load_agency_manifest() -> pd.DataFrame:
    if not AGENCY_MANIFEST.exists():
        raise FileNotFoundError(f"Missing {AGENCY_MANIFEST}. Run scripts/make_agency_partitions.py first.")
    return pd.read_csv(AGENCY_MANIFEST, low_memory=False)


def _parse_active_agencies(active_agencies: str, available_agencies: Iterable[str]) -> list[str]:
    available = sorted({str(value).strip().lower() for value in available_agencies if str(value).strip()})
    text = str(active_agencies).strip().lower()
    if not text or text == "all":
        return available
    tokens = [token.strip().lower() for token in text.replace(";", ",").split(",") if token.strip()]
    invalid = sorted(set(tokens) - set(available))
    if invalid:
        raise ValueError(f"Unknown active-agencies values: {invalid}. Available agencies: {available}")
    return sorted(dict.fromkeys(tokens))


def resolve_active_agencies(active_agencies: str) -> list[str]:
    manifest = _load_agency_manifest()
    return _parse_active_agencies(active_agencies, manifest[AGENCY_NAME_COL].tolist())


def _normalize_agency_test_scope(value: str) -> str:
    scope = str(value).strip().lower()
    if scope not in {"selected", "all"}:
        raise ValueError(f"Unsupported agency-test-scope={value!r}. Use 'selected' or 'all'.")
    return scope


def _split_tags(value: object) -> list[str]:
    if pd.isna(value):
        return []
    return [token.strip().lower() for token in str(value).split(";") if token.strip()]


def _filter_human_eval_rows(df: pd.DataFrame, active_agencies: str, scope: str) -> pd.DataFrame:
    scope = _normalize_agency_test_scope(scope)
    if scope == "all":
        return df.copy()
    selected_human = [agency for agency in resolve_active_agencies(active_agencies) if agency != "cadt"]
    if not selected_human:
        raise ValueError(
            "Selected agency evaluation requires at least one human agency. "
            "Include calyx/bezero/sylvera or use agency-test-scope=all."
        )
    selected_set = set(selected_human)
    mask = df[HUMAN_AGENCIES_COL].apply(lambda value: bool(set(_split_tags(value)) & selected_set))
    filtered = df[mask].copy()
    if filtered.empty:
        raise ValueError("Human-only evaluation split is empty after applying active-agencies filter.")
    return filtered


def _encode_labels(values: pd.Series, mapping: dict[str, int]) -> pd.Series:
    numeric = pd.to_numeric(values, errors="coerce")
    if numeric.notna().all():
        return numeric.astype(int)
    return values.astype(str).map(mapping)


def transform_to_dmatrix(
    df: pd.DataFrame,
    preproc,
    mapping: dict[str, int],
    use_row_weights: bool = False,
    mode: str = "standard",
) -> xgb.DMatrix:
    checked = df.dropna(subset=[TARGET_COL]).copy()
    y = _encode_labels(checked[TARGET_COL], mapping)
    if y.isna().any():
        missing = sorted(set(checked.loc[y.isna(), TARGET_COL].astype(str).tolist()))
        raise ValueError(f"Found labels in data that are missing from the active label mapping: {missing}.")
    y = y.astype("int64").to_numpy()
    X = checked.drop(columns=list(_feature_drop_cols(mode)), errors="ignore")
    for col in X.select_dtypes(include=["bool"]).columns:
        X[col] = X[col].astype("int64")
    X_trans = preproc.transform(X)
    sample_weight = None
    if use_row_weights and SAMPLE_WEIGHT_COL in checked.columns:
        sample_weight = pd.to_numeric(checked[SAMPLE_WEIGHT_COL], errors="coerce").fillna(1.0).astype("float32").to_numpy()
    return xgb.DMatrix(X_trans, label=y, weight=sample_weight)


@lru_cache(maxsize=32)
def _build_iid_partition_ids(num_partitions: int, seed: int) -> dict[int, np.ndarray]:
    train_df = _load_standard_train_frame()
    row_ids = np.arange(len(train_df), dtype=int)
    rng = np.random.default_rng(seed)
    shuffled = rng.permutation(row_ids)
    chunks = np.array_split(shuffled, num_partitions)
    return {partition_id: np.asarray(chunk, dtype=int) for partition_id, chunk in enumerate(chunks)}


@lru_cache(maxsize=64)
def _build_dirichlet_partition_ids(
    num_partitions: int,
    seed: int,
    partition_label_column: str,
    partition_alpha: float,
    partition_min_size: int,
) -> dict[int, np.ndarray]:
    train_df = _load_standard_train_frame()
    if partition_label_column not in train_df.columns:
        raise ValueError(
            f"partition-label-column '{partition_label_column}' not found in dataset columns {train_df.columns.tolist()}"
        )
    labels = train_df[partition_label_column]
    row_ids = np.arange(len(train_df), dtype=int)
    label_values = labels.to_numpy()
    unique_labels = pd.Series(label_values).drop_duplicates().tolist()
    rng = np.random.default_rng(seed)

    for _ in range(128):
        partition_rows: list[list[int]] = [[] for _ in range(num_partitions)]
        for label in unique_labels:
            label_rows = row_ids[label_values == label]
            shuffled_rows = rng.permutation(label_rows)
            proportions = rng.dirichlet(np.full(num_partitions, float(partition_alpha)))
            cut_points = (np.cumsum(proportions)[:-1] * len(shuffled_rows)).astype(int)
            for partition_id, chunk in enumerate(np.split(shuffled_rows, cut_points)):
                if len(chunk):
                    partition_rows[partition_id].extend(int(idx) for idx in chunk.tolist())
        sizes = np.array([len(rows) for rows in partition_rows], dtype=int)
        if np.all(sizes >= partition_min_size):
            return {
                partition_id: rng.permutation(np.asarray(rows, dtype=int))
                for partition_id, rows in enumerate(partition_rows)
            }
    raise ValueError("Unable to build Dirichlet partitions satisfying partition_min_size.")


def _allocate_clients_per_agency(counts: pd.Series, num_partitions: int) -> dict[str, int]:
    positive = counts[counts > 0].sort_index()
    agencies = positive.index.tolist()
    if num_partitions < len(agencies):
        raise ValueError(
            f"num-partitions={num_partitions} is smaller than the number of active agencies ({len(agencies)})."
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


def _build_agency_partition_ids(num_partitions: int, seed: int, active_agencies: str) -> dict[int, np.ndarray]:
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
    return partition_map


def _load_agency_client_dataframe(partition_id: int, num_partitions: int, seed: int, active_agencies: str) -> pd.DataFrame:
    partition_map = _build_agency_partition_ids(num_partitions, seed, active_agencies)
    selected_ids = partition_map[partition_id]
    train_df = _load_agency_train_frame()
    selected = train_df[train_df[AGENCY_RECORD_ID_COL].isin(selected_ids)].copy()
    if selected.empty:
        raise ValueError(f"Agency partition {partition_id} is empty.")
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
    normalized_type = _normalize_partition_type(partition_type)
    if normalized_type == "agency":
        return _load_agency_client_dataframe(
            partition_id=partition_id,
            num_partitions=num_partitions,
            seed=seed,
            active_agencies=active_agencies,
        )
    if normalized_type == "iid":
        partition_map = _build_iid_partition_ids(num_partitions=num_partitions, seed=seed)
        train_df = _load_standard_train_frame()
        return train_df.iloc[partition_map[partition_id]].copy()
    if normalized_type == "dirichlet":
        partition_map = _build_dirichlet_partition_ids(
            num_partitions=num_partitions,
            seed=seed,
            partition_label_column=partition_label_column,
            partition_alpha=partition_alpha,
            partition_min_size=partition_min_size,
        )
        train_df = _load_standard_train_frame()
        return train_df.iloc[partition_map[partition_id]].copy()
    raise ValueError("Unsupported partition-type. Use 'iid', 'dirichlet', or 'agency'.")


def _split_client_train_valid(df: pd.DataFrame, valid_fraction: float, seed: int) -> tuple[pd.DataFrame, pd.DataFrame]:
    checked = df.dropna(subset=[TARGET_COL]).copy()
    if valid_fraction <= 0:
        human_subset = checked[checked.get("has_human_rating", 0) == 1].copy()
        valid_df = human_subset if not human_subset.empty else checked.copy()
        return checked, valid_df

    human_subset = checked[checked.get("has_human_rating", 0) == 1].copy()
    cadt_subset = checked[checked.get("has_human_rating", 0) != 1].copy()

    if len(human_subset) >= 10 and human_subset[LABEL_COL].nunique() > 1:
        try:
            human_train, human_valid = train_test_split(
                human_subset,
                test_size=valid_fraction,
                random_state=seed,
                stratify=human_subset[LABEL_COL],
            )
        except ValueError:
            human_train, human_valid = train_test_split(
                human_subset,
                test_size=valid_fraction,
                random_state=seed,
                stratify=None,
            )
        train_df = pd.concat([human_train, cadt_subset], ignore_index=True)
        valid_df = human_valid.copy()
        return train_df, valid_df

    try:
        return train_test_split(
            checked,
            test_size=valid_fraction,
            random_state=seed,
            stratify=checked[LABEL_COL],
        )
    except ValueError as exc:
        warnings.warn(
            "Stratified client split failed; falling back to unstratified split. "
            f"Reason: {exc}"
        )
        return train_test_split(
            checked,
            test_size=valid_fraction,
            random_state=seed,
            stratify=None,
        )


def load_data(
    partition_id: int,
    num_partitions: int,
    valid_fraction: float = 0.0,
    seed: int = 42,
    partition_type: str = "iid",
    partition_label_column: str = LABEL_COL,
    partition_alpha: float = 0.5,
    partition_min_size: int = 10,
    active_agencies: str = "all",
) -> tuple[xgb.DMatrix, xgb.DMatrix, int, int]:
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
    train_df, valid_df = _split_client_train_valid(df, valid_fraction=valid_fraction, seed=seed)
    dtrain = transform_to_dmatrix(train_df, preproc, mapping, use_row_weights=True, mode=mode)
    dvalid = transform_to_dmatrix(valid_df, preproc, mapping, use_row_weights=False, mode=mode)
    return dtrain, dvalid, train_df.shape[0], valid_df.shape[0]


def load_global_validation(
    partition_type: str = "iid",
    active_agencies: str = "all",
    agency_test_scope: str = "selected",
) -> xgb.DMatrix:
    mode = _dataset_mode(partition_type)
    preproc, mapping = _load_artifacts(mode)
    if mode == "agency":
        df = _filter_human_eval_rows(_load_agency_val_frame(), active_agencies, agency_test_scope)
        return transform_to_dmatrix(df, preproc, mapping, mode=mode)
    return transform_to_dmatrix(_load_standard_val_frame(), preproc, mapping, mode=mode)


def load_global_test(
    partition_type: str = "iid",
    active_agencies: str = "all",
    agency_test_scope: str = "selected",
) -> xgb.DMatrix:
    mode = _dataset_mode(partition_type)
    preproc, mapping = _load_artifacts(mode)
    if mode == "agency":
        df = _filter_human_eval_rows(_load_agency_test_frame(), active_agencies, agency_test_scope)
        return transform_to_dmatrix(df, preproc, mapping, mode=mode)
    return transform_to_dmatrix(_load_standard_test_frame(), preproc, mapping, mode=mode)


def _pred_to_labels(pred: np.ndarray, num_class: int) -> np.ndarray:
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
    pred = bst.predict(dmat)
    y_true = dmat.get_label().astype(int)
    y_pred = _pred_to_labels(pred, num_class=num_class)
    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "f1_macro": float(f1_score(y_true, y_pred, average="macro")),
        "f1_weighted": float(f1_score(y_true, y_pred, average="weighted")),
    }


def unflatten_dict(flat: dict[str, Any], sep: str = ".") -> dict[str, Any]:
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
    if isinstance(obj, dict):
        return {str(key).replace("-", "_"): replace_keys(value) for key, value in obj.items()}
    if isinstance(obj, list):
        return [replace_keys(item) for item in obj]
    return obj


def ensure_num_class(params: dict[str, Any], partition_type: str = "iid") -> int:
    mode = _dataset_mode(partition_type)
    _, mapping = _load_artifacts(mode)
    expected = len(mapping)
    current = params.get("num_class")
    if current is None:
        params["num_class"] = expected
        return expected
    current_int = int(current)
    if current_int != expected:
        raise ValueError(f"num_class ({current_int}) does not match the active label mapping ({expected}).")
    params["num_class"] = current_int
    return current_int


def local_boost_and_slice(bst_input: xgb.Booster, num_local_round: int, dtrain: xgb.DMatrix) -> xgb.Booster:
    for _ in range(num_local_round):
        bst_input.update(dtrain, bst_input.num_boosted_rounds())
    start = bst_input.num_boosted_rounds() - num_local_round
    end = bst_input.num_boosted_rounds()
    return bst_input[start:end]
