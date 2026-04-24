from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Callable
import warnings

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.metrics import accuracy_score, balanced_accuracy_score, f1_score
from sklearn.model_selection import StratifiedKFold, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder
from sklearn.utils.class_weight import compute_class_weight

from lightgbm import LGBMClassifier
from xgboost import XGBClassifier
from sklearn.ensemble import RandomForestClassifier

from step3_preprocess_supervisor_v1 import (
    build_methodology_mapping,
    build_tree_features,
    encode_methodology,
    normalize_agencies,
    normalize_country,
    normalize_methodology,
    normalize_project_label,
    normalize_project_name,
    normalize_registry,
    normalize_status,
)


RANDOM_STATE = 42
TEST_SIZE = 0.2
CV_SPLITS = 3
TRAIN_TARGET = "y_encoded"
DISPLAY_TARGET = "final_tier"
BASE_PROJECT_FILE = Path("step2_project_level_final.csv")
AUGMENTED_PROJECT_FILE = Path("step2_project_level_final_with_cadt_v1.csv")
TREE_MODELS = ["RandomForest", "XGBoost", "LightGBM"]
GAP_PENALTY_WEIGHT = 0.30

warnings.filterwarnings(
    "ignore",
    message="X does not have valid feature names, but LGBMClassifier was fitted with feature names",
)


@dataclass
class HoldoutDataBundle:
    base_project: pd.DataFrame
    augmented_project: pd.DataFrame
    human_train_project: pd.DataFrame
    human_test_project: pd.DataFrame
    augmented_train_project: pd.DataFrame
    baseline_train_tree: pd.DataFrame
    baseline_test_tree: pd.DataFrame
    augmented_train_tree: pd.DataFrame
    augmented_test_tree: pd.DataFrame


def calc_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, float]:
    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "f1_macro": float(f1_score(y_true, y_pred, average="macro")),
        "balanced_accuracy": float(balanced_accuracy_score(y_true, y_pred)),
    }


def compute_selection_score(
    f1_value: float,
    f1_gap: float,
    gap_penalty_weight: float = GAP_PENALTY_WEIGHT,
) -> float:
    return float(f1_value - gap_penalty_weight * f1_gap)


def build_weight_map(y: pd.Series) -> dict[int, float]:
    classes = np.sort(y.unique())
    weights = compute_class_weight(class_weight="balanced", classes=classes, y=y)
    return {int(cls): float(weight) for cls, weight in zip(classes, weights)}


def build_sample_weight_vector(y: pd.Series) -> np.ndarray:
    y_series = pd.Series(pd.to_numeric(y, errors="coerce").astype(int))
    weight_map = build_weight_map(y_series)
    return y_series.map(weight_map).to_numpy(dtype=float)


def ensure_y_encoded_column(df: pd.DataFrame) -> pd.DataFrame:
    checked = df.copy()
    if TRAIN_TARGET not in checked.columns:
        checked[TRAIN_TARGET] = pd.to_numeric(checked[DISPLAY_TARGET], errors="coerce").astype(int) - 1
    checked[TRAIN_TARGET] = pd.to_numeric(checked[TRAIN_TARGET], errors="coerce").astype(int)
    return checked


def normalize_project_frame(
    df: pd.DataFrame,
    methodology_mapping: dict[str, int] | None = None,
) -> tuple[pd.DataFrame, dict[str, int]]:
    df = df.reset_index(drop=True).copy()
    model_ready = pd.DataFrame()
    model_ready["project_name_norm"] = [
        normalize_project_name(raw, fallback)
        for raw, fallback in zip(df["project_name"], df["project_name_norm"], strict=False)
    ]
    model_ready["registry_name"] = df["registry_name"].map(normalize_registry)
    model_ready["country"] = df["country"].map(normalize_country)
    model_ready["project_type"] = df["project_type"].map(normalize_project_label)
    model_ready["project_subtype"] = df["project_subtype"].map(normalize_project_label)
    model_ready["status"] = df["status"].map(normalize_status)
    parsed_dates = pd.to_datetime(df["start_date_like"], errors="coerce", utc=True)
    model_ready["start_date_like"] = parsed_dates.dt.tz_convert(None).dt.strftime("%Y-%m-%d").fillna("")
    model_ready["methodology"] = df["methodology"].map(normalize_methodology)
    model_ready["final_source_agencies"] = df["final_source_agencies"].map(normalize_agencies)
    model_ready["num_agencies"] = pd.to_numeric(df["num_agencies"], errors="coerce")
    model_ready["num_ratings"] = pd.to_numeric(df["num_ratings"], errors="coerce")
    model_ready["final_tier"] = pd.to_numeric(df["final_tier"], errors="coerce").astype(int)
    model_ready["y_encoded"] = model_ready["final_tier"] - 1

    if methodology_mapping is None:
        methodology_mapping = build_methodology_mapping(model_ready["methodology"])
    model_ready["methodology_ordinal"] = encode_methodology(model_ready["methodology"], methodology_mapping)
    return model_ready, methodology_mapping


def build_tree_dataset(
    df: pd.DataFrame,
    methodology_mapping: dict[str, int] | None = None,
) -> tuple[pd.DataFrame, dict[str, int]]:
    model_ready, methodology_mapping = normalize_project_frame(df, methodology_mapping=methodology_mapping)
    tree_features = build_tree_features(model_ready)
    return ensure_y_encoded_column(tree_features), methodology_mapping


def describe_distribution(y: pd.Series) -> dict[str, dict[str, float]]:
    counts = y.value_counts().sort_index().reindex([0, 1, 2], fill_value=0)
    proportions = y.value_counts(normalize=True).sort_index().reindex([0, 1, 2], fill_value=0.0)
    return {
        "count": {str(idx): int(value) for idx, value in counts.items()},
        "proportion": {str(idx): float(round(value, 6)) for idx, value in proportions.items()},
    }


def build_split_summary(bundle: HoldoutDataBundle) -> dict[str, object]:
    human_train_augmented = bundle.augmented_project[
        bundle.augmented_project["project_group_id"].isin(bundle.human_train_project["project_group_id"])
    ].copy()
    cadt_only_train = bundle.augmented_project[
        (bundle.augmented_project["has_human_rating"] == 0)
        & (bundle.augmented_project["has_cadt_predicted"] == 1)
    ].copy()
    return {
        "random_state": RANDOM_STATE,
        "test_size": TEST_SIZE,
        "policy": {
            "agency_test_only": True,
            "cadt_used_in_test": False,
            "cadt_used_in_train": True,
            "matched_cadt_allowed_only_for_human_train_projects": True,
        },
        "counts": {
            "human_total_projects": int(len(bundle.base_project)),
            "human_train_projects": int(len(bundle.human_train_project)),
            "human_test_projects": int(len(bundle.human_test_project)),
            "human_train_projects_with_cadt_match": int(human_train_augmented["has_cadt_predicted"].sum()),
            "cadt_only_train_projects": int(len(cadt_only_train)),
            "augmented_train_projects_total": int(len(bundle.augmented_train_project)),
        },
        "distributions": {
            "human_train": describe_distribution(bundle.baseline_train_tree[TRAIN_TARGET]),
            "human_test": describe_distribution(bundle.baseline_test_tree[TRAIN_TARGET]),
            "augmented_train": describe_distribution(bundle.augmented_train_tree[TRAIN_TARGET]),
        },
    }


def load_holdout_data() -> HoldoutDataBundle:
    if not BASE_PROJECT_FILE.exists():
        raise FileNotFoundError(f"Missing base human project file: {BASE_PROJECT_FILE}")
    if not AUGMENTED_PROJECT_FILE.exists():
        raise FileNotFoundError(f"Missing CADT-augmented project file: {AUGMENTED_PROJECT_FILE}")

    base_project = pd.read_csv(BASE_PROJECT_FILE, low_memory=False)
    augmented_project = pd.read_csv(AUGMENTED_PROJECT_FILE, low_memory=False)

    human_train_ids, human_test_ids = train_test_split(
        base_project["project_group_id"],
        test_size=TEST_SIZE,
        random_state=RANDOM_STATE,
        stratify=base_project["final_tier"],
    )

    human_train_ids = set(human_train_ids.tolist())
    human_test_ids = set(human_test_ids.tolist())

    human_train_project = base_project[base_project["project_group_id"].isin(human_train_ids)].copy()
    human_test_project = base_project[base_project["project_group_id"].isin(human_test_ids)].copy()

    human_train_augmented = augmented_project[augmented_project["project_group_id"].isin(human_train_ids)].copy()
    cadt_only_train = augmented_project[
        (augmented_project["has_human_rating"] == 0) & (augmented_project["has_cadt_predicted"] == 1)
    ].copy()
    augmented_train_project = pd.concat([human_train_augmented, cadt_only_train], ignore_index=True)

    baseline_train_tree, baseline_mapping = build_tree_dataset(human_train_project, methodology_mapping=None)
    baseline_test_tree, _ = build_tree_dataset(human_test_project, methodology_mapping=baseline_mapping)

    augmented_train_tree, augmented_mapping = build_tree_dataset(augmented_train_project, methodology_mapping=None)
    augmented_test_tree, _ = build_tree_dataset(human_test_project, methodology_mapping=augmented_mapping)

    return HoldoutDataBundle(
        base_project=base_project,
        augmented_project=augmented_project,
        human_train_project=human_train_project,
        human_test_project=human_test_project,
        augmented_train_project=augmented_train_project,
        baseline_train_tree=baseline_train_tree,
        baseline_test_tree=baseline_test_tree,
        augmented_train_tree=augmented_train_tree,
        augmented_test_tree=augmented_test_tree,
    )


def build_default_tree_model(model_name: str, random_state: int = RANDOM_STATE):
    if model_name == "RandomForest":
        return RandomForestClassifier(
            n_estimators=500,
            max_depth=12,
            min_samples_split=8,
            min_samples_leaf=4,
            max_features="sqrt",
            random_state=random_state,
            n_jobs=1,
        )
    if model_name == "XGBoost":
        return XGBClassifier(
            n_estimators=300,
            max_depth=7,
            learning_rate=0.03,
            subsample=0.85,
            colsample_bytree=0.85,
            objective="multi:softprob",
            num_class=3,
            reg_alpha=0.4,
            reg_lambda=2.0,
            min_child_weight=3.0,
            max_delta_step=0,
            random_state=random_state,
            n_jobs=1,
            verbosity=0,
            eval_metric="mlogloss",
        )
    if model_name == "LightGBM":
        return LGBMClassifier(
            n_estimators=500,
            learning_rate=0.04,
            num_leaves=31,
            max_depth=-1,
            min_child_samples=35,
            subsample=0.85,
            colsample_bytree=0.85,
            objective="multiclass",
            num_class=3,
            reg_alpha=0.05,
            reg_lambda=1.0,
            random_state=random_state,
            n_jobs=1,
            verbosity=-1,
        )
    raise ValueError(f"Unknown model: {model_name}")


def fit_holdout_tree_model(
    model_name: str,
    train_df: pd.DataFrame,
    test_df: pd.DataFrame,
    strategy: str = "sample_weight",
    model_factory: Callable[[], object] | None = None,
) -> tuple[dict[str, float], Pipeline]:
    if strategy not in {"no_balance", "sample_weight"}:
        raise ValueError(f"Unsupported strategy: {strategy}")

    X_train = train_df.drop(columns=[DISPLAY_TARGET, TRAIN_TARGET], errors="ignore")
    y_train = train_df[TRAIN_TARGET].astype(int)
    X_test = test_df.drop(columns=[DISPLAY_TARGET, TRAIN_TARGET], errors="ignore")
    y_test = test_df[TRAIN_TARGET].astype(int)

    cat_cols = X_train.select_dtypes(include=["object"]).columns.tolist()
    preprocessor = ColumnTransformer(
        transformers=[
            ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), cat_cols),
        ],
        remainder="passthrough",
    )

    model = model_factory() if model_factory is not None else build_default_tree_model(model_name)
    pipe = Pipeline(
        steps=[
            ("preprocessor", preprocessor),
            ("model", model),
        ]
    )

    fit_kwargs: dict[str, np.ndarray] = {}
    if strategy == "sample_weight":
        fit_kwargs["model__sample_weight"] = build_sample_weight_vector(y_train)

    pipe.fit(X_train, y_train, **fit_kwargs)

    train_pred = pipe.predict(X_train)
    test_pred = pipe.predict(X_test)
    train_metrics = calc_metrics(y_train.to_numpy(), train_pred)
    test_metrics = calc_metrics(y_test.to_numpy(), test_pred)

    result = {
        "train_rows": int(len(train_df)),
        "test_rows": int(len(test_df)),
        "accuracy_train": train_metrics["accuracy"],
        "f1_macro_train": train_metrics["f1_macro"],
        "bal_acc_train": train_metrics["balanced_accuracy"],
        "accuracy_test": test_metrics["accuracy"],
        "f1_macro_test": test_metrics["f1_macro"],
        "bal_acc_test": test_metrics["balanced_accuracy"],
        "accuracy_gap": train_metrics["accuracy"] - test_metrics["accuracy"],
        "f1_macro_gap": train_metrics["f1_macro"] - test_metrics["f1_macro"],
        "bal_acc_gap": train_metrics["balanced_accuracy"] - test_metrics["balanced_accuracy"],
    }
    result["selection_score_test"] = compute_selection_score(result["f1_macro_test"], result["f1_macro_gap"])
    return result, pipe


def evaluate_tree_cv(
    train_df: pd.DataFrame,
    model_factory: Callable[[], object],
    strategy: str,
    cv_splits: int = CV_SPLITS,
) -> dict[str, float]:
    if strategy not in {"no_balance", "sample_weight"}:
        raise ValueError(f"Unsupported strategy: {strategy}")

    X = train_df.drop(columns=[DISPLAY_TARGET, TRAIN_TARGET], errors="ignore").reset_index(drop=True)
    y = train_df[TRAIN_TARGET].astype(int).reset_index(drop=True)

    cat_cols = X.select_dtypes(include=["object"]).columns.tolist()
    preprocessor = ColumnTransformer(
        transformers=[
            ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), cat_cols),
        ],
        remainder="passthrough",
    )

    skf = StratifiedKFold(n_splits=cv_splits, shuffle=True, random_state=RANDOM_STATE)
    train_scores: list[dict[str, float]] = []
    val_scores: list[dict[str, float]] = []

    for train_idx, val_idx in skf.split(X, y):
        X_train, X_val = X.iloc[train_idx], X.iloc[val_idx]
        y_train, y_val = y.iloc[train_idx], y.iloc[val_idx]

        pipe = Pipeline(
            steps=[
                ("preprocessor", preprocessor),
                ("model", model_factory()),
            ]
        )

        fit_kwargs: dict[str, np.ndarray] = {}
        if strategy == "sample_weight":
            fit_kwargs["model__sample_weight"] = build_sample_weight_vector(y_train)

        pipe.fit(X_train, y_train, **fit_kwargs)
        train_pred = pipe.predict(X_train)
        val_pred = pipe.predict(X_val)
        train_scores.append(calc_metrics(y_train.to_numpy(), train_pred))
        val_scores.append(calc_metrics(y_val.to_numpy(), val_pred))

    train_df_metrics = pd.DataFrame(train_scores)
    val_df_metrics = pd.DataFrame(val_scores)

    result = {
        "accuracy_train_cv": float(train_df_metrics["accuracy"].mean()),
        "f1_macro_train_cv": float(train_df_metrics["f1_macro"].mean()),
        "bal_acc_train_cv": float(train_df_metrics["balanced_accuracy"].mean()),
        "accuracy_val_cv": float(val_df_metrics["accuracy"].mean()),
        "f1_macro_val_cv": float(val_df_metrics["f1_macro"].mean()),
        "bal_acc_val_cv": float(val_df_metrics["balanced_accuracy"].mean()),
    }
    result["accuracy_gap_cv"] = result["accuracy_train_cv"] - result["accuracy_val_cv"]
    result["f1_macro_gap_cv"] = result["f1_macro_train_cv"] - result["f1_macro_val_cv"]
    result["bal_acc_gap_cv"] = result["bal_acc_train_cv"] - result["bal_acc_val_cv"]
    result["selection_score_cv"] = compute_selection_score(result["f1_macro_val_cv"], result["f1_macro_gap_cv"])
    return result
