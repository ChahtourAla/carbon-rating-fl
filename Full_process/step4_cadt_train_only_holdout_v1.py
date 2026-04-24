from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import pandas as pd
from lightgbm import LGBMClassifier
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, balanced_accuracy_score, f1_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder
from sklearn.utils.class_weight import compute_class_weight
from xgboost import XGBClassifier

from step3_preprocess_supervisor_v1 import (
    MISSING_TOKEN,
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

BASE_PROJECT_FILE = Path("step2_project_level_final.csv")
AUGMENTED_PROJECT_FILE = Path("step2_project_level_final_with_cadt_v1.csv")

OUTPUT_RESULTS = Path("step4_cadt_train_only_holdout_results_v1.csv")
OUTPUT_SPLIT_SUMMARY = Path("step4_cadt_train_only_holdout_split_summary_v1.json")
OUTPUT_HUMAN_TRAIN = Path("step3_features_tree_human_train_holdout_v1.csv")
OUTPUT_HUMAN_TEST = Path("step3_features_tree_human_test_holdout_v1.csv")
OUTPUT_AUGMENTED_TRAIN = Path("step3_features_tree_augmented_train_with_cadt_holdout_v1.csv")

TRAIN_TARGET = "y_encoded"
DISPLAY_TARGET = "final_tier"


@dataclass
class HoldoutResult:
    experiment: str
    train_variant: str
    test_variant: str
    model: str
    split_type: str
    train_rows: int
    test_rows: int
    accuracy_train: float
    f1_macro_train: float
    bal_acc_train: float
    accuracy_test: float
    f1_macro_test: float
    bal_acc_test: float
    accuracy_gap: float
    f1_macro_gap: float
    bal_acc_gap: float


def calc_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, float]:
    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "f1_macro": float(f1_score(y_true, y_pred, average="macro")),
        "balanced_accuracy": float(balanced_accuracy_score(y_true, y_pred)),
    }


def build_weight_map(y: pd.Series) -> dict[int, float]:
    classes = np.sort(y.unique())
    weights = compute_class_weight(class_weight="balanced", classes=classes, y=y)
    return {int(cls): float(weight) for cls, weight in zip(classes, weights)}


def build_sample_weight_vector(y: pd.Series) -> np.ndarray:
    y_series = pd.Series(pd.to_numeric(y, errors="coerce").astype(int))
    weight_map = build_weight_map(y_series)
    return y_series.map(weight_map).to_numpy(dtype=float)


def build_tree_model(model_name: str):
    if model_name == "RandomForest":
        return RandomForestClassifier(
            n_estimators=500,
            max_depth=12,
            min_samples_split=8,
            min_samples_leaf=4,
            max_features="sqrt",
            random_state=RANDOM_STATE,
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
            random_state=RANDOM_STATE,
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
            random_state=RANDOM_STATE,
            n_jobs=1,
            verbosity=-1,
        )
    raise ValueError(f"Unknown model: {model_name}")


def ensure_y_encoded_column(df: pd.DataFrame) -> pd.DataFrame:
    checked = df.copy()
    if TRAIN_TARGET not in checked.columns:
        checked[TRAIN_TARGET] = pd.to_numeric(checked[DISPLAY_TARGET], errors="coerce").astype(int) - 1
    checked[TRAIN_TARGET] = pd.to_numeric(checked[TRAIN_TARGET], errors="coerce").astype(int)
    return checked


def normalize_project_frame(df: pd.DataFrame, methodology_mapping: dict[str, int] | None = None) -> tuple[pd.DataFrame, dict[str, int]]:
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


def build_tree_dataset(df: pd.DataFrame, methodology_mapping: dict[str, int] | None = None) -> tuple[pd.DataFrame, dict[str, int]]:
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


def fit_and_evaluate(model_name: str, train_df: pd.DataFrame, test_df: pd.DataFrame, experiment: str, train_variant: str, test_variant: str) -> HoldoutResult:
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

    model = build_tree_model(model_name)
    pipe = Pipeline(
        steps=[
            ("preprocessor", preprocessor),
            ("model", model),
        ]
    )

    sample_weight = build_sample_weight_vector(y_train)
    pipe.fit(X_train, y_train, model__sample_weight=sample_weight)

    train_pred = pipe.predict(X_train)
    test_pred = pipe.predict(X_test)

    train_metrics = calc_metrics(y_train.to_numpy(), train_pred)
    test_metrics = calc_metrics(y_test.to_numpy(), test_pred)

    return HoldoutResult(
        experiment=experiment,
        train_variant=train_variant,
        test_variant=test_variant,
        model=model_name,
        split_type=f"single stratified holdout ({int(TEST_SIZE * 100)}% agency test)",
        train_rows=len(train_df),
        test_rows=len(test_df),
        accuracy_train=train_metrics["accuracy"],
        f1_macro_train=train_metrics["f1_macro"],
        bal_acc_train=train_metrics["balanced_accuracy"],
        accuracy_test=test_metrics["accuracy"],
        f1_macro_test=test_metrics["f1_macro"],
        bal_acc_test=test_metrics["balanced_accuracy"],
        accuracy_gap=train_metrics["accuracy"] - test_metrics["accuracy"],
        f1_macro_gap=train_metrics["f1_macro"] - test_metrics["f1_macro"],
        bal_acc_gap=train_metrics["balanced_accuracy"] - test_metrics["balanced_accuracy"],
    )


def main() -> int:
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

    human_train_base = base_project[base_project["project_group_id"].isin(human_train_ids)].copy()
    human_test_base = base_project[base_project["project_group_id"].isin(human_test_ids)].copy()

    human_train_augmented = augmented_project[augmented_project["project_group_id"].isin(human_train_ids)].copy()
    cadt_only_train = augmented_project[
        (augmented_project["has_human_rating"] == 0) & (augmented_project["has_cadt_predicted"] == 1)
    ].copy()
    augmented_train_project = pd.concat([human_train_augmented, cadt_only_train], ignore_index=True)

    baseline_train_tree, baseline_mapping = build_tree_dataset(human_train_base, methodology_mapping=None)
    baseline_test_tree, _ = build_tree_dataset(human_test_base, methodology_mapping=baseline_mapping)

    augmented_train_tree, augmented_mapping = build_tree_dataset(augmented_train_project, methodology_mapping=None)
    augmented_test_tree, _ = build_tree_dataset(human_test_base, methodology_mapping=augmented_mapping)

    baseline_train_tree.to_csv(OUTPUT_HUMAN_TRAIN, index=False)
    baseline_test_tree.to_csv(OUTPUT_HUMAN_TEST, index=False)
    augmented_train_tree.to_csv(OUTPUT_AUGMENTED_TRAIN, index=False)

    results: list[HoldoutResult] = []
    for model_name in ["RandomForest", "XGBoost", "LightGBM"]:
        results.append(
            fit_and_evaluate(
                model_name=model_name,
                train_df=baseline_train_tree,
                test_df=baseline_test_tree,
                experiment="baseline_human_only",
                train_variant="agency_only_train",
                test_variant="agency_only_test",
            )
        )
        results.append(
            fit_and_evaluate(
                model_name=model_name,
                train_df=augmented_train_tree,
                test_df=augmented_test_tree,
                experiment="augmented_with_cadt_train_only",
                train_variant="agency_plus_cadt_train",
                test_variant="agency_only_test",
            )
        )

    result_df = pd.DataFrame([asdict(result) for result in results])
    result_df.to_csv(OUTPUT_RESULTS, index=False)

    split_summary = {
        "random_state": RANDOM_STATE,
        "test_size": TEST_SIZE,
        "policy": {
            "agency_test_only": True,
            "cadt_used_in_test": False,
            "cadt_used_in_train": True,
            "matched_cadt_allowed_only_for_human_train_projects": True,
        },
        "counts": {
            "human_total_projects": int(len(base_project)),
            "human_train_projects": int(len(human_train_base)),
            "human_test_projects": int(len(human_test_base)),
            "human_train_projects_with_cadt_match": int(human_train_augmented["has_cadt_predicted"].sum()),
            "cadt_only_train_projects": int(len(cadt_only_train)),
            "augmented_train_projects_total": int(len(augmented_train_project)),
        },
        "distributions": {
            "human_train": describe_distribution(baseline_train_tree[TRAIN_TARGET]),
            "human_test": describe_distribution(baseline_test_tree[TRAIN_TARGET]),
            "augmented_train": describe_distribution(augmented_train_tree[TRAIN_TARGET]),
        },
        "outputs": {
            "results_csv": str(OUTPUT_RESULTS),
            "human_train_tree_csv": str(OUTPUT_HUMAN_TRAIN),
            "human_test_tree_csv": str(OUTPUT_HUMAN_TEST),
            "augmented_train_tree_csv": str(OUTPUT_AUGMENTED_TRAIN),
        },
    }
    OUTPUT_SPLIT_SUMMARY.write_text(json.dumps(split_summary, indent=2), encoding="utf-8")

    print(f"Saved results: {OUTPUT_RESULTS}")
    print(f"Saved split summary: {OUTPUT_SPLIT_SUMMARY}")
    print(f"Saved baseline train/test trees: {OUTPUT_HUMAN_TRAIN}, {OUTPUT_HUMAN_TEST}")
    print(f"Saved augmented train tree: {OUTPUT_AUGMENTED_TRAIN}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
