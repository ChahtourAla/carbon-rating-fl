from __future__ import annotations

import json
import warnings
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np
import optuna
import pandas as pd
import xgboost as xgb
from optuna.pruners import MedianPruner
from optuna.samplers import TPESampler
from sklearn.compose import ColumnTransformer
from sklearn.metrics import accuracy_score, balanced_accuracy_score, f1_score
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import OneHotEncoder
from sklearn.utils.class_weight import compute_class_weight

from cadt_holdout_utils import (
    BASE_PROJECT_FILE,
    AUGMENTED_PROJECT_FILE,
    GAP_PENALTY_WEIGHT,
    RANDOM_STATE,
    TEST_SIZE,
    build_tree_dataset,
    normalize_project_frame,
)


warnings.filterwarnings(
    "ignore",
    message="X does not have valid feature names",
)


OUTPUT_RESULTS = Path("step6_cadt_xgboost_robust_results_v1.csv")
OUTPUT_SUMMARY = Path("step6_cadt_xgboost_robust_summary_v1.csv")
OUTPUT_TRIALS = Path("step6_cadt_xgboost_robust_trials_v1.csv")
OUTPUT_BEST_PARAMS = Path("step6_cadt_xgboost_robust_best_params_v1.json")
OUTPUT_SPLIT_SUMMARY = Path("step6_cadt_xgboost_robust_split_summary_v1.json")
OUTPUT_OPTUNA_DB = Path("step6_cadt_xgboost_robust_optuna.db")

TRAIN_TARGET = "y_encoded"
DISPLAY_TARGET = "final_tier"
NUM_CLASS = 3
EARLY_STOPPING_ROUNDS = 50
MAX_BOOST_ROUNDS = 600
VAL_SIZE_WITHIN_TRAIN_POOL = 0.2
N_TRIALS = {
    "baseline_human_only": 16,
    "weighted_joint_cadt": 30,
    "two_stage_cadt_then_human": 30,
}


@dataclass
class RobustResult:
    variant: str
    description: str
    human_train_rows: int
    cadt_train_rows: int
    total_train_rows: int
    human_val_rows: int
    human_test_rows: int
    min_domain_score: float
    cadt_weight: float
    domain_weight_floor: float
    pretrain_rounds: int
    best_iteration: int
    selection_score_val: float
    accuracy_train_human: float
    f1_macro_train_human: float
    bal_acc_train_human: float
    accuracy_val: float
    f1_macro_val: float
    bal_acc_val: float
    accuracy_test: float
    f1_macro_test: float
    bal_acc_test: float
    accuracy_gap_val: float
    f1_macro_gap_val: float
    bal_acc_gap_val: float
    params_json: str


@dataclass
class SplitBundle:
    human_train_base: pd.DataFrame
    human_train_augmented: pd.DataFrame
    human_val_base: pd.DataFrame
    human_test_base: pd.DataFrame
    cadt_only: pd.DataFrame


@dataclass
class PreparedVariantData:
    train_tree: pd.DataFrame
    human_train_eval_tree: pd.DataFrame
    val_tree: pd.DataFrame
    test_tree: pd.DataFrame
    cadt_tree: pd.DataFrame
    cadt_domain_scores: np.ndarray
    human_train_rows: int
    cadt_train_rows: int


def calc_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, float]:
    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "f1_macro": float(f1_score(y_true, y_pred, average="macro")),
        "balanced_accuracy": float(balanced_accuracy_score(y_true, y_pred)),
    }


def compute_selection_score(f1_value: float, f1_gap: float) -> float:
    return float(f1_value - GAP_PENALTY_WEIGHT * f1_gap)


def load_split_bundle() -> SplitBundle:
    if not BASE_PROJECT_FILE.exists():
        raise FileNotFoundError(f"Missing file: {BASE_PROJECT_FILE}")
    if not AUGMENTED_PROJECT_FILE.exists():
        raise FileNotFoundError(f"Missing file: {AUGMENTED_PROJECT_FILE}")

    base_project = pd.read_csv(BASE_PROJECT_FILE, low_memory=False)
    augmented_project = pd.read_csv(AUGMENTED_PROJECT_FILE, low_memory=False)

    train_pool_ids, test_ids = train_test_split(
        base_project["project_group_id"],
        test_size=TEST_SIZE,
        random_state=RANDOM_STATE,
        stratify=base_project["final_tier"],
    )
    train_pool = base_project[base_project["project_group_id"].isin(set(train_pool_ids.tolist()))].copy()

    train_ids, val_ids = train_test_split(
        train_pool["project_group_id"],
        test_size=VAL_SIZE_WITHIN_TRAIN_POOL,
        random_state=RANDOM_STATE,
        stratify=train_pool["final_tier"],
    )

    train_ids = set(train_ids.tolist())
    val_ids = set(val_ids.tolist())
    test_ids = set(test_ids.tolist())

    human_train_base = base_project[base_project["project_group_id"].isin(train_ids)].copy()
    human_val_base = base_project[base_project["project_group_id"].isin(val_ids)].copy()
    human_test_base = base_project[base_project["project_group_id"].isin(test_ids)].copy()
    human_train_augmented = augmented_project[augmented_project["project_group_id"].isin(train_ids)].copy()
    cadt_only = augmented_project[
        (augmented_project["has_human_rating"] == 0) & (augmented_project["has_cadt_predicted"] == 1)
    ].copy()

    return SplitBundle(
        human_train_base=human_train_base,
        human_train_augmented=human_train_augmented,
        human_val_base=human_val_base,
        human_test_base=human_test_base,
        cadt_only=cadt_only,
    )


def build_class_weight_map(y: pd.Series) -> dict[int, float]:
    classes = np.sort(y.unique())
    weights = compute_class_weight(class_weight="balanced", classes=classes, y=y)
    return {int(cls): float(weight) for cls, weight in zip(classes, weights)}


def get_human_class_proportions(y: pd.Series) -> dict[int, float]:
    props = y.value_counts(normalize=True).sort_index().to_dict()
    return {int(cls): float(props.get(cls, 0.0)) for cls in range(NUM_CLASS)}


def build_domain_overlap_scores(human_train_project: pd.DataFrame, cadt_only_project: pd.DataFrame) -> np.ndarray:
    human_norm, _ = normalize_project_frame(human_train_project, methodology_mapping=None)
    cadt_norm, _ = normalize_project_frame(cadt_only_project, methodology_mapping=None)

    overlap_cols = ["registry_name", "country", "project_type", "project_subtype", "status"]
    human_sets = {
        col: set(human_norm[col].astype(str).tolist())
        for col in overlap_cols
    }

    score_parts = []
    for col in overlap_cols:
        score_parts.append(cadt_norm[col].astype(str).isin(human_sets[col]).astype(float).to_numpy())
    return np.mean(np.vstack(score_parts), axis=0)


def prepare_variant_data(
    split_bundle: SplitBundle,
    variant: str,
    min_domain_score: float,
) -> PreparedVariantData:
    human_train_project = (
        split_bundle.human_train_base
        if variant == "baseline_human_only"
        else split_bundle.human_train_augmented
    ).copy()

    if variant == "baseline_human_only":
        train_project = human_train_project.copy()
        cadt_project = split_bundle.cadt_only.iloc[0:0].copy()
        cadt_domain_scores = np.array([], dtype=float)
    else:
        cadt_domain_scores_full = build_domain_overlap_scores(human_train_project, split_bundle.cadt_only)
        keep_mask = cadt_domain_scores_full >= min_domain_score
        cadt_project = split_bundle.cadt_only.loc[keep_mask].copy().reset_index(drop=True)
        cadt_domain_scores = cadt_domain_scores_full[keep_mask]
        train_project = pd.concat([human_train_project, cadt_project], ignore_index=True)

    train_tree, mapping = build_tree_dataset(train_project, methodology_mapping=None)
    human_train_eval_tree, _ = build_tree_dataset(human_train_project, methodology_mapping=mapping)
    val_tree, _ = build_tree_dataset(split_bundle.human_val_base, methodology_mapping=mapping)
    test_tree, _ = build_tree_dataset(split_bundle.human_test_base, methodology_mapping=mapping)

    cadt_rows = len(cadt_project)
    cadt_tree = train_tree.iloc[len(human_train_project):].copy() if cadt_rows > 0 else train_tree.iloc[0:0].copy()

    return PreparedVariantData(
        train_tree=train_tree,
        human_train_eval_tree=human_train_eval_tree,
        val_tree=val_tree,
        test_tree=test_tree,
        cadt_tree=cadt_tree,
        cadt_domain_scores=np.asarray(cadt_domain_scores, dtype=float),
        human_train_rows=len(human_train_project),
        cadt_train_rows=cadt_rows,
    )


def fit_preprocessor(train_X: pd.DataFrame) -> ColumnTransformer:
    cat_cols = train_X.select_dtypes(include=["object"]).columns.tolist()
    return ColumnTransformer(
        transformers=[
            ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=True), cat_cols),
        ],
        remainder="passthrough",
    )


def transform_variant_matrices(
    prepared: PreparedVariantData,
) -> dict[str, Any]:
    X_train = prepared.train_tree.drop(columns=[DISPLAY_TARGET, TRAIN_TARGET], errors="ignore")
    X_human_train = prepared.human_train_eval_tree.drop(columns=[DISPLAY_TARGET, TRAIN_TARGET], errors="ignore")
    X_val = prepared.val_tree.drop(columns=[DISPLAY_TARGET, TRAIN_TARGET], errors="ignore")
    X_test = prepared.test_tree.drop(columns=[DISPLAY_TARGET, TRAIN_TARGET], errors="ignore")
    X_cadt = prepared.cadt_tree.drop(columns=[DISPLAY_TARGET, TRAIN_TARGET], errors="ignore")

    preprocessor = fit_preprocessor(X_train)
    X_train_enc = preprocessor.fit_transform(X_train)
    X_human_train_enc = preprocessor.transform(X_human_train)
    X_val_enc = preprocessor.transform(X_val)
    X_test_enc = preprocessor.transform(X_test)
    X_cadt_enc = preprocessor.transform(X_cadt) if len(prepared.cadt_tree) > 0 else None

    return {
        "preprocessor": preprocessor,
        "X_train": X_train_enc,
        "X_human_train": X_human_train_enc,
        "X_val": X_val_enc,
        "X_test": X_test_enc,
        "X_cadt": X_cadt_enc,
        "y_train": prepared.train_tree[TRAIN_TARGET].astype(int).to_numpy(),
        "y_human_train": prepared.human_train_eval_tree[TRAIN_TARGET].astype(int).to_numpy(),
        "y_val": prepared.val_tree[TRAIN_TARGET].astype(int).to_numpy(),
        "y_test": prepared.test_tree[TRAIN_TARGET].astype(int).to_numpy(),
        "y_cadt": prepared.cadt_tree[TRAIN_TARGET].astype(int).to_numpy() if len(prepared.cadt_tree) > 0 else np.array([], dtype=int),
    }


def build_training_weights(
    prepared: PreparedVariantData,
    matrices: dict[str, Any],
    cadt_weight: float,
    domain_weight_floor: float,
) -> tuple[np.ndarray, np.ndarray]:
    human_y = pd.Series(matrices["y_human_train"])
    class_weight_map = build_class_weight_map(human_y)
    human_props = get_human_class_proportions(human_y)

    human_weights = human_y.map(class_weight_map).to_numpy(dtype=float)
    cadt_y = pd.Series(matrices["y_cadt"])
    if len(cadt_y) == 0:
        return human_weights, np.array([], dtype=float)

    cadt_props = get_human_class_proportions(cadt_y)
    class_adjust = {}
    for cls in range(NUM_CLASS):
        if cadt_props[cls] <= 0:
            class_adjust[cls] = 1.0
        else:
            ratio = human_props[cls] / cadt_props[cls]
            class_adjust[cls] = float(np.clip(ratio, 0.6, 1.5))

    domain_scores = prepared.cadt_domain_scores
    domain_weights = domain_weight_floor + (1.0 - domain_weight_floor) * domain_scores
    cadt_weights = (
        cadt_y.map(class_weight_map).to_numpy(dtype=float)
        * cadt_y.map(class_adjust).to_numpy(dtype=float)
        * domain_weights
        * cadt_weight
    )
    return human_weights, cadt_weights


def make_base_params(trial: optuna.Trial) -> dict[str, Any]:
    return {
        "objective": "multi:softprob",
        "num_class": NUM_CLASS,
        "eval_metric": "mlogloss",
        "tree_method": "hist",
        "seed": RANDOM_STATE,
        "verbosity": 0,
        "eta": trial.suggest_float("eta", 0.005, 0.10, log=True),
        "max_depth": trial.suggest_int("max_depth", 3, 8),
        "subsample": trial.suggest_float("subsample", 0.60, 1.0),
        "colsample_bytree": trial.suggest_float("colsample_bytree", 0.60, 1.0),
        "min_child_weight": trial.suggest_int("min_child_weight", 1, 12),
        "gamma": trial.suggest_float("gamma", 0.0, 3.0),
        "alpha": trial.suggest_float("alpha", 1e-5, 5.0, log=True),
        "lambda": trial.suggest_float("lambda", 1e-3, 10.0, log=True),
        "max_delta_step": trial.suggest_int("max_delta_step", 0, 5),
    }


def predict_classes(booster: xgb.Booster, dmatrix: xgb.DMatrix) -> np.ndarray:
    preds = booster.predict(dmatrix)
    if preds.ndim == 1:
        return preds.astype(int)
    return np.argmax(preds, axis=1)


def train_baseline_variant(
    prepared: PreparedVariantData,
    trial: optuna.Trial,
) -> tuple[dict[str, float], xgb.Booster, dict[str, Any]]:
    matrices = transform_variant_matrices(prepared)
    params = make_base_params(trial)

    dtrain = xgb.DMatrix(matrices["X_train"], label=matrices["y_train"])
    dval = xgb.DMatrix(matrices["X_val"], label=matrices["y_val"])
    dhuman_train = xgb.DMatrix(matrices["X_human_train"], label=matrices["y_human_train"])
    dtest = xgb.DMatrix(matrices["X_test"], label=matrices["y_test"])

    booster = xgb.train(
        params=params,
        dtrain=dtrain,
        num_boost_round=MAX_BOOST_ROUNDS,
        evals=[(dtrain, "train"), (dval, "human_val")],
        early_stopping_rounds=EARLY_STOPPING_ROUNDS,
        verbose_eval=False,
    )

    train_pred = predict_classes(booster, dhuman_train)
    val_pred = predict_classes(booster, dval)
    test_pred = predict_classes(booster, dtest)

    train_metrics = calc_metrics(matrices["y_human_train"], train_pred)
    val_metrics = calc_metrics(matrices["y_val"], val_pred)
    test_metrics = calc_metrics(matrices["y_test"], test_pred)

    metrics = {
        "selection_score_val": compute_selection_score(
            val_metrics["f1_macro"],
            train_metrics["f1_macro"] - val_metrics["f1_macro"],
        ),
        "best_iteration": int(booster.best_iteration),
        "accuracy_train_human": train_metrics["accuracy"],
        "f1_macro_train_human": train_metrics["f1_macro"],
        "bal_acc_train_human": train_metrics["balanced_accuracy"],
        "accuracy_val": val_metrics["accuracy"],
        "f1_macro_val": val_metrics["f1_macro"],
        "bal_acc_val": val_metrics["balanced_accuracy"],
        "accuracy_test": test_metrics["accuracy"],
        "f1_macro_test": test_metrics["f1_macro"],
        "bal_acc_test": test_metrics["balanced_accuracy"],
    }
    metrics["accuracy_gap_val"] = metrics["accuracy_train_human"] - metrics["accuracy_val"]
    metrics["f1_macro_gap_val"] = metrics["f1_macro_train_human"] - metrics["f1_macro_val"]
    metrics["bal_acc_gap_val"] = metrics["bal_acc_train_human"] - metrics["bal_acc_val"]
    return metrics, booster, params


def train_weighted_joint_variant(
    prepared: PreparedVariantData,
    trial: optuna.Trial,
) -> tuple[dict[str, float], xgb.Booster, dict[str, Any]]:
    matrices = transform_variant_matrices(prepared)
    params = make_base_params(trial)
    cadt_weight = trial.suggest_float("cadt_weight", 0.05, 0.50)
    domain_weight_floor = trial.suggest_float("domain_weight_floor", 0.10, 0.80)

    human_weights, cadt_weights = build_training_weights(
        prepared=prepared,
        matrices=matrices,
        cadt_weight=cadt_weight,
        domain_weight_floor=domain_weight_floor,
    )
    train_weights = np.concatenate([human_weights, cadt_weights], axis=0)

    dtrain = xgb.DMatrix(matrices["X_train"], label=matrices["y_train"], weight=train_weights)
    dval = xgb.DMatrix(matrices["X_val"], label=matrices["y_val"])
    dhuman_train = xgb.DMatrix(matrices["X_human_train"], label=matrices["y_human_train"])
    dtest = xgb.DMatrix(matrices["X_test"], label=matrices["y_test"])

    booster = xgb.train(
        params=params,
        dtrain=dtrain,
        num_boost_round=MAX_BOOST_ROUNDS,
        evals=[(dhuman_train, "human_train"), (dval, "human_val")],
        early_stopping_rounds=EARLY_STOPPING_ROUNDS,
        verbose_eval=False,
    )

    train_pred = predict_classes(booster, dhuman_train)
    val_pred = predict_classes(booster, dval)
    test_pred = predict_classes(booster, dtest)

    train_metrics = calc_metrics(matrices["y_human_train"], train_pred)
    val_metrics = calc_metrics(matrices["y_val"], val_pred)
    test_metrics = calc_metrics(matrices["y_test"], test_pred)

    metrics = {
        "selection_score_val": compute_selection_score(
            val_metrics["f1_macro"],
            train_metrics["f1_macro"] - val_metrics["f1_macro"],
        ),
        "best_iteration": int(booster.best_iteration),
        "accuracy_train_human": train_metrics["accuracy"],
        "f1_macro_train_human": train_metrics["f1_macro"],
        "bal_acc_train_human": train_metrics["balanced_accuracy"],
        "accuracy_val": val_metrics["accuracy"],
        "f1_macro_val": val_metrics["f1_macro"],
        "bal_acc_val": val_metrics["balanced_accuracy"],
        "accuracy_test": test_metrics["accuracy"],
        "f1_macro_test": test_metrics["f1_macro"],
        "bal_acc_test": test_metrics["balanced_accuracy"],
        "cadt_weight": float(cadt_weight),
        "domain_weight_floor": float(domain_weight_floor),
    }
    metrics["accuracy_gap_val"] = metrics["accuracy_train_human"] - metrics["accuracy_val"]
    metrics["f1_macro_gap_val"] = metrics["f1_macro_train_human"] - metrics["f1_macro_val"]
    metrics["bal_acc_gap_val"] = metrics["bal_acc_train_human"] - metrics["bal_acc_val"]
    return metrics, booster, params


def train_two_stage_variant(
    prepared: PreparedVariantData,
    trial: optuna.Trial,
) -> tuple[dict[str, float], xgb.Booster, dict[str, Any]]:
    matrices = transform_variant_matrices(prepared)
    params = make_base_params(trial)
    cadt_weight = trial.suggest_float("cadt_weight", 0.05, 0.40)
    domain_weight_floor = trial.suggest_float("domain_weight_floor", 0.10, 0.80)
    pretrain_rounds = trial.suggest_int("pretrain_rounds", 20, 250)

    human_weights, cadt_weights = build_training_weights(
        prepared=prepared,
        matrices=matrices,
        cadt_weight=cadt_weight,
        domain_weight_floor=domain_weight_floor,
    )

    if len(prepared.cadt_tree) == 0:
        raise ValueError("Two-stage variant requires CADT rows.")

    dcadt = xgb.DMatrix(matrices["X_cadt"], label=matrices["y_cadt"], weight=cadt_weights)
    dhuman = xgb.DMatrix(matrices["X_human_train"], label=matrices["y_human_train"], weight=human_weights)
    dval = xgb.DMatrix(matrices["X_val"], label=matrices["y_val"])
    dtest = xgb.DMatrix(matrices["X_test"], label=matrices["y_test"])

    pretrain_booster = xgb.train(
        params=params,
        dtrain=dcadt,
        num_boost_round=pretrain_rounds,
        verbose_eval=False,
    )

    booster = xgb.train(
        params=params,
        dtrain=dhuman,
        num_boost_round=MAX_BOOST_ROUNDS,
        evals=[(dhuman, "human_train"), (dval, "human_val")],
        early_stopping_rounds=EARLY_STOPPING_ROUNDS,
        xgb_model=pretrain_booster,
        verbose_eval=False,
    )

    train_pred = predict_classes(booster, dhuman)
    val_pred = predict_classes(booster, dval)
    test_pred = predict_classes(booster, dtest)

    train_metrics = calc_metrics(matrices["y_human_train"], train_pred)
    val_metrics = calc_metrics(matrices["y_val"], val_pred)
    test_metrics = calc_metrics(matrices["y_test"], test_pred)

    metrics = {
        "selection_score_val": compute_selection_score(
            val_metrics["f1_macro"],
            train_metrics["f1_macro"] - val_metrics["f1_macro"],
        ),
        "best_iteration": int(booster.best_iteration),
        "accuracy_train_human": train_metrics["accuracy"],
        "f1_macro_train_human": train_metrics["f1_macro"],
        "bal_acc_train_human": train_metrics["balanced_accuracy"],
        "accuracy_val": val_metrics["accuracy"],
        "f1_macro_val": val_metrics["f1_macro"],
        "bal_acc_val": val_metrics["balanced_accuracy"],
        "accuracy_test": test_metrics["accuracy"],
        "f1_macro_test": test_metrics["f1_macro"],
        "bal_acc_test": test_metrics["balanced_accuracy"],
        "cadt_weight": float(cadt_weight),
        "domain_weight_floor": float(domain_weight_floor),
        "pretrain_rounds": int(pretrain_rounds),
    }
    metrics["accuracy_gap_val"] = metrics["accuracy_train_human"] - metrics["accuracy_val"]
    metrics["f1_macro_gap_val"] = metrics["f1_macro_train_human"] - metrics["f1_macro_val"]
    metrics["bal_acc_gap_val"] = metrics["bal_acc_train_human"] - metrics["bal_acc_val"]
    return metrics, booster, params


def sanitize(value: Any) -> Any:
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.floating,)):
        return float(value)
    if isinstance(value, dict):
        return {str(k): sanitize(v) for k, v in value.items()}
    if isinstance(value, list):
        return [sanitize(v) for v in value]
    return value


def make_objective(
    split_bundle: SplitBundle,
    variant: str,
    trial_records: list[dict[str, Any]],
):
    trainer_map = {
        "baseline_human_only": train_baseline_variant,
        "weighted_joint_cadt": train_weighted_joint_variant,
        "two_stage_cadt_then_human": train_two_stage_variant,
    }

    def objective(trial: optuna.Trial) -> float:
        min_domain_score = 0.0 if variant == "baseline_human_only" else trial.suggest_categorical(
            "min_domain_score", [0.0, 0.25, 0.50, 0.75]
        )
        prepared = prepare_variant_data(split_bundle, variant=variant, min_domain_score=min_domain_score)
        metrics, _, params = trainer_map[variant](prepared, trial)

        trial.set_user_attr("min_domain_score", float(min_domain_score))
        trial.set_user_attr("human_train_rows", int(prepared.human_train_rows))
        trial.set_user_attr("cadt_train_rows", int(prepared.cadt_train_rows))
        for key, value in metrics.items():
            if isinstance(value, (int, float, np.integer, np.floating)):
                trial.set_user_attr(key, sanitize(value))

        record = {
            "variant": variant,
            "trial_number": trial.number,
            "selection_score_val": float(metrics["selection_score_val"]),
            "min_domain_score": float(min_domain_score),
            "human_train_rows": int(prepared.human_train_rows),
            "cadt_train_rows": int(prepared.cadt_train_rows),
        }
        record.update({f"param_{k}": sanitize(v) for k, v in trial.params.items()})
        record.update({f"metric_{k}": sanitize(v) for k, v in metrics.items()})
        trial_records.append(record)

        return float(metrics["selection_score_val"])

    return objective


def run_best_variant(
    split_bundle: SplitBundle,
    variant: str,
    best_params: dict[str, Any],
) -> tuple[RobustResult, dict[str, Any]]:
    best_params = dict(best_params)
    min_domain_score = float(best_params.pop("min_domain_score", 0.0))
    prepared = prepare_variant_data(split_bundle, variant=variant, min_domain_score=min_domain_score)

    fixed = optuna.trial.FixedTrial(best_params)
    if variant == "baseline_human_only":
        metrics, _, params = train_baseline_variant(prepared, fixed)
        description = "Human-only XGBoost with human-only validation and test"
        cadt_weight = 0.0
        domain_weight_floor = 0.0
        pretrain_rounds = 0
    elif variant == "weighted_joint_cadt":
        metrics, _, params = train_weighted_joint_variant(prepared, fixed)
        description = "Joint human + CADT training with reduced CADT trust and human-only validation"
        cadt_weight = float(best_params["cadt_weight"])
        domain_weight_floor = float(best_params["domain_weight_floor"])
        pretrain_rounds = 0
    else:
        metrics, _, params = train_two_stage_variant(prepared, fixed)
        description = "CADT pretraining followed by human fine-tuning with human-only validation"
        cadt_weight = float(best_params["cadt_weight"])
        domain_weight_floor = float(best_params["domain_weight_floor"])
        pretrain_rounds = int(best_params["pretrain_rounds"])

    params_json = json.dumps(
        sanitize(
            {
                "variant_params": best_params,
                "xgboost_params": params,
            }
        ),
        sort_keys=True,
    )
    result = RobustResult(
        variant=variant,
        description=description,
        human_train_rows=int(prepared.human_train_rows),
        cadt_train_rows=int(prepared.cadt_train_rows),
        total_train_rows=int(prepared.human_train_rows + prepared.cadt_train_rows),
        human_val_rows=int(len(split_bundle.human_val_base)),
        human_test_rows=int(len(split_bundle.human_test_base)),
        min_domain_score=float(min_domain_score),
        cadt_weight=float(cadt_weight),
        domain_weight_floor=float(domain_weight_floor),
        pretrain_rounds=int(pretrain_rounds),
        best_iteration=int(metrics["best_iteration"]),
        selection_score_val=float(metrics["selection_score_val"]),
        accuracy_train_human=float(metrics["accuracy_train_human"]),
        f1_macro_train_human=float(metrics["f1_macro_train_human"]),
        bal_acc_train_human=float(metrics["bal_acc_train_human"]),
        accuracy_val=float(metrics["accuracy_val"]),
        f1_macro_val=float(metrics["f1_macro_val"]),
        bal_acc_val=float(metrics["bal_acc_val"]),
        accuracy_test=float(metrics["accuracy_test"]),
        f1_macro_test=float(metrics["f1_macro_test"]),
        bal_acc_test=float(metrics["bal_acc_test"]),
        accuracy_gap_val=float(metrics["accuracy_gap_val"]),
        f1_macro_gap_val=float(metrics["f1_macro_gap_val"]),
        bal_acc_gap_val=float(metrics["bal_acc_gap_val"]),
        params_json=params_json,
    )
    return result, sanitize({"variant_params": best_params, "xgboost_params": params})


def build_split_summary(split_bundle: SplitBundle) -> dict[str, Any]:
    def dist(df: pd.DataFrame) -> dict[str, Any]:
        y = pd.Series(pd.to_numeric(df["final_tier"], errors="coerce").astype(int))
        counts = y.value_counts().sort_index().reindex([1, 2, 3], fill_value=0)
        proportions = y.value_counts(normalize=True).sort_index().reindex([1, 2, 3], fill_value=0.0)
        return {
            "count": {str(k): int(v) for k, v in counts.items()},
            "proportion": {str(k): float(round(v, 6)) for k, v in proportions.items()},
        }

    return {
        "policy": {
            "human_only_validation": True,
            "human_only_test": True,
            "cadt_in_validation": False,
            "cadt_in_test": False,
            "cadt_train_only": True,
        },
        "counts": {
            "human_train_rows": int(len(split_bundle.human_train_base)),
            "human_val_rows": int(len(split_bundle.human_val_base)),
            "human_test_rows": int(len(split_bundle.human_test_base)),
            "cadt_only_rows": int(len(split_bundle.cadt_only)),
        },
        "distributions": {
            "human_train": dist(split_bundle.human_train_base),
            "human_val": dist(split_bundle.human_val_base),
            "human_test": dist(split_bundle.human_test_base),
            "cadt_only": dist(split_bundle.cadt_only),
        },
    }


def main() -> int:
    optuna.logging.set_verbosity(optuna.logging.WARNING)
    split_bundle = load_split_bundle()
    OUTPUT_SPLIT_SUMMARY.write_text(json.dumps(build_split_summary(split_bundle), indent=2), encoding="utf-8")

    trial_records: list[dict[str, Any]] = []
    studies: dict[str, optuna.Study] = {}
    best_results: list[RobustResult] = []
    best_param_payload: dict[str, Any] = {"variants": {}}
    storage_uri = f"sqlite:///{OUTPUT_OPTUNA_DB.as_posix()}"

    for variant in ["baseline_human_only", "weighted_joint_cadt", "two_stage_cadt_then_human"]:
        print(f"\nTuning variant: {variant}")
        study = optuna.create_study(
            direction="maximize",
            sampler=TPESampler(seed=RANDOM_STATE),
            pruner=MedianPruner(n_warmup_steps=3),
            study_name=f"step6_{variant}_study",
            storage=storage_uri,
            load_if_exists=True,
        )
        study.optimize(
            make_objective(split_bundle, variant, trial_records),
            n_trials=N_TRIALS[variant],
            gc_after_trial=True,
        )
        studies[variant] = study

        best_params = dict(study.best_trial.params)
        if "min_domain_score" not in best_params:
            best_params["min_domain_score"] = float(study.best_trial.user_attrs.get("min_domain_score", 0.0))

        result, payload = run_best_variant(split_bundle, variant, best_params)
        best_results.append(result)
        best_param_payload["variants"][variant] = {
            "selection_score_val": float(study.best_value),
            "n_completed_trials": int(len(study.trials)),
            "best_params": payload,
        }
        print(
            f"  best val score={result.selection_score_val:.4f} | "
            f"test F1={result.f1_macro_test:.4f} | "
            f"test BA={result.bal_acc_test:.4f} | "
            f"cadt rows={result.cadt_train_rows}"
        )

    result_df = pd.DataFrame([asdict(row) for row in best_results]).sort_values(
        ["selection_score_val", "f1_macro_test"], ascending=[False, False]
    )
    summary_df = result_df[
        [
            "variant",
            "description",
            "human_train_rows",
            "cadt_train_rows",
            "total_train_rows",
            "human_val_rows",
            "human_test_rows",
            "min_domain_score",
            "cadt_weight",
            "domain_weight_floor",
            "pretrain_rounds",
            "best_iteration",
            "selection_score_val",
            "accuracy_val",
            "f1_macro_val",
            "bal_acc_val",
            "accuracy_test",
            "f1_macro_test",
            "bal_acc_test",
            "accuracy_gap_val",
            "f1_macro_gap_val",
            "bal_acc_gap_val",
        ]
    ].copy()

    trials_df = pd.DataFrame(trial_records).sort_values(["variant", "selection_score_val"], ascending=[True, False])

    result_df.to_csv(OUTPUT_RESULTS, index=False)
    summary_df.to_csv(OUTPUT_SUMMARY, index=False)
    trials_df.to_csv(OUTPUT_TRIALS, index=False)

    best_overall = summary_df.sort_values(["selection_score_val", "f1_macro_test"], ascending=[False, False]).iloc[0].to_dict()
    best_param_payload["best_overall"] = sanitize(best_overall)
    best_param_payload["optuna"] = {
        "storage": str(OUTPUT_OPTUNA_DB),
        "trial_budget_per_run": N_TRIALS,
        "note": "Rerunning the pipeline continues the same Optuna studies and adds more trials.",
    }
    OUTPUT_BEST_PARAMS.write_text(json.dumps(sanitize(best_param_payload), indent=2), encoding="utf-8")

    print(f"\nSaved detailed results: {OUTPUT_RESULTS}")
    print(f"Saved summary: {OUTPUT_SUMMARY}")
    print(f"Saved trials: {OUTPUT_TRIALS}")
    print(f"Saved best params: {OUTPUT_BEST_PARAMS}")
    print(f"Saved split summary: {OUTPUT_SPLIT_SUMMARY}")
    print(f"Saved Optuna storage: {OUTPUT_OPTUNA_DB}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
