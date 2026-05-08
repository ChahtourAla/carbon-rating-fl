from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder
from sklearn.utils.class_weight import compute_class_weight
from xgboost import XGBClassifier

from cadt_holdout_utils import GAP_PENALTY_WEIGHT, build_tree_dataset, calc_metrics
from step2_merge_agency_specific_cadt_v1 import DEFAULT_RUNS as STEP2_AGENCY_RUNS, load_single_agency_base
from step2_merge_with_cadt_v1 import (
    augment_base_project_level,
    build_unmatched_cadt_projects,
    match_cadt_rows,
    normalize_cadt_rows,
)
from step3_build_agency_specific_cadt_holdouts_v1 import DEFAULT_RUNS as HOLDOUT_RUNS
from step6_cadt_xgboost_robust_v1 import build_domain_overlap_scores


BEST_PARAMS_FILE = Path("step6_cadt_xgboost_robust_best_params_v1.json")
GLOBAL_CADT_STEP1 = Path("cadt_step1_schema_predicted_v1.csv")

OUTPUT_RESULTS = Path("centralized_agency_specific_cadt_results_v1.csv")
OUTPUT_SUMMARY = Path("centralized_agency_specific_cadt_summary_v1.csv")
OUTPUT_NOTES = Path("centralized_agency_specific_cadt_notes_v1.md")

EARLY_STOPPING_ROUNDS = 50
MAX_ESTIMATORS = 600
NUM_CLASS = 3
COMPARISON_GROUPS = [
    "human_only_baseline",
    "old_global_cadt_augmentation",
    "new_agency_specific_cadt_augmentation",
]


@dataclass
class ComparisonResult:
    agency: str
    comparison_group: str
    model: str
    train_variant: str
    validation_variant: str
    test_variant: str
    human_train_rows: int
    cadt_train_rows: int
    total_train_rows: int
    human_validation_rows: int
    human_test_rows: int
    min_domain_score: float
    cadt_weight: float
    domain_weight_floor: float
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
    accuracy_gap_train_val: float
    f1_macro_gap_train_val: float
    bal_acc_gap_train_val: float
    accuracy_gap_val_test: float
    f1_macro_gap_val_test: float
    bal_acc_gap_val_test: float


def compute_selection_score(val_f1: float, train_val_f1_gap: float) -> float:
    return float(val_f1 - GAP_PENALTY_WEIGHT * train_val_f1_gap)


def load_best_params() -> tuple[dict[str, object], dict[str, object], dict[str, object]]:
    if not BEST_PARAMS_FILE.exists():
        raise FileNotFoundError(f"Missing best params file: {BEST_PARAMS_FILE}")
    payload = json.loads(BEST_PARAMS_FILE.read_text(encoding="utf-8"))
    baseline = payload["variants"]["baseline_human_only"]["best_params"]
    weighted = payload["variants"]["weighted_joint_cadt"]["best_params"]
    best_overall = payload["best_overall"]
    return baseline, weighted, best_overall


def make_xgb_classifier(params: dict[str, object]) -> XGBClassifier:
    return XGBClassifier(
        n_estimators=MAX_ESTIMATORS,
        early_stopping_rounds=EARLY_STOPPING_ROUNDS,
        objective="multi:softprob",
        num_class=NUM_CLASS,
        eval_metric="mlogloss",
        tree_method="hist",
        random_state=int(params.get("seed", 42)),
        verbosity=int(params.get("verbosity", 0)),
        learning_rate=float(params["eta"]),
        max_depth=int(params["max_depth"]),
        subsample=float(params["subsample"]),
        colsample_bytree=float(params["colsample_bytree"]),
        min_child_weight=float(params["min_child_weight"]),
        gamma=float(params["gamma"]),
        reg_alpha=float(params["alpha"]),
        reg_lambda=float(params["lambda"]),
        max_delta_step=float(params["max_delta_step"]),
        n_jobs=1,
    )


def fit_preprocessor(train_X: pd.DataFrame) -> ColumnTransformer:
    cat_cols = train_X.select_dtypes(include=["object"]).columns.tolist()
    return ColumnTransformer(
        transformers=[
            ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=True), cat_cols),
        ],
        remainder="passthrough",
    )


def build_class_weight_map(y: pd.Series) -> dict[int, float]:
    classes = np.sort(y.unique())
    weights = compute_class_weight(class_weight="balanced", classes=classes, y=y)
    return {int(cls): float(weight) for cls, weight in zip(classes, weights)}


def get_class_proportions(y: pd.Series) -> dict[int, float]:
    proportions = y.value_counts(normalize=True).sort_index().to_dict()
    return {int(cls): float(proportions.get(cls, 0.0)) for cls in range(NUM_CLASS)}


def build_human_only_weights(y_human: pd.Series) -> np.ndarray:
    weight_map = build_class_weight_map(y_human)
    return y_human.map(weight_map).to_numpy(dtype=float)


def build_weighted_cadt_sample_weights(
    *,
    human_train_project: pd.DataFrame,
    human_anchor_y: pd.Series,
    human_train_y_in_train: pd.Series,
    cadt_only_project: pd.DataFrame,
    cadt_only_y: pd.Series,
    cadt_weight: float,
    domain_weight_floor: float,
) -> tuple[np.ndarray, np.ndarray]:
    class_weight_map = build_class_weight_map(human_anchor_y)
    human_props = get_class_proportions(human_anchor_y)
    cadt_props = get_class_proportions(cadt_only_y)

    human_weights = human_train_y_in_train.map(class_weight_map).to_numpy(dtype=float)
    if len(cadt_only_project) == 0:
        return human_weights, np.array([], dtype=float)

    class_adjust: dict[int, float] = {}
    for cls in range(NUM_CLASS):
        if cadt_props[cls] <= 0:
            class_adjust[cls] = 1.0
        else:
            ratio = human_props[cls] / cadt_props[cls]
            class_adjust[cls] = float(np.clip(ratio, 0.6, 1.5))

    domain_scores = build_domain_overlap_scores(human_train_project, cadt_only_project)
    domain_weights = domain_weight_floor + (1.0 - domain_weight_floor) * domain_scores
    cadt_weights = (
        cadt_only_y.map(class_weight_map).to_numpy(dtype=float)
        * cadt_only_y.map(class_adjust).to_numpy(dtype=float)
        * domain_weights
        * cadt_weight
    )
    return human_weights, cadt_weights


def load_global_augmented_project_for_agency(agency: str) -> pd.DataFrame:
    human_step1 = STEP2_AGENCY_RUNS[agency]["human_step1"]
    _, human_project = load_single_agency_base(human_step1, agency)
    if not GLOBAL_CADT_STEP1.exists():
        raise FileNotFoundError(f"Missing global CADT Step 1 file: {GLOBAL_CADT_STEP1}")

    cadt_step1 = pd.read_csv(GLOBAL_CADT_STEP1, low_memory=False)
    cadt_rows = normalize_cadt_rows(cadt_step1)
    matched_cadt = match_cadt_rows(cadt_rows, human_project)
    unmatched_cadt = matched_cadt[matched_cadt["matched_project_group_id"].astype(str).str.strip() == ""].copy()

    augmented_project = augment_base_project_level(human_project, matched_cadt)
    unmatched_project = build_unmatched_cadt_projects(unmatched_cadt)
    return pd.concat([augmented_project, unmatched_project], ignore_index=True, sort=False)


def build_variant_train_project(
    *,
    agency: str,
    comparison_group: str,
    human_train_project: pd.DataFrame,
    agency_augmented_train_project: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.DataFrame, int]:
    if comparison_group == "human_only_baseline":
        return human_train_project.copy().reset_index(drop=True), pd.DataFrame(), 0

    if comparison_group == "new_agency_specific_cadt_augmentation":
        augmented_train = agency_augmented_train_project.copy().reset_index(drop=True)
    elif comparison_group == "old_global_cadt_augmentation":
        global_augmented_project = load_global_augmented_project_for_agency(agency)
        train_ids = set(human_train_project["project_group_id"].tolist())
        human_train_augmented = global_augmented_project[global_augmented_project["project_group_id"].isin(train_ids)].copy()
        cadt_only_train = global_augmented_project[
            (global_augmented_project["has_human_rating"] == 0)
            & (global_augmented_project["has_cadt_predicted"] == 1)
        ].copy()
        augmented_train = pd.concat([human_train_augmented, cadt_only_train], ignore_index=True, sort=False)
    else:
        raise ValueError(f"Unknown comparison group: {comparison_group}")

    cadt_only_project = augmented_train[
        (augmented_train["has_human_rating"] == 0) & (augmented_train["has_cadt_predicted"] == 1)
    ].copy()
    return augmented_train.reset_index(drop=True), cadt_only_project.reset_index(drop=True), int(len(cadt_only_project))


def build_datasets(
    *,
    train_project: pd.DataFrame,
    human_train_project: pd.DataFrame,
    human_validation_project: pd.DataFrame,
    human_test_project: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    train_tree, methodology_mapping = build_tree_dataset(train_project, methodology_mapping=None)
    human_train_tree, _ = build_tree_dataset(human_train_project, methodology_mapping=methodology_mapping)
    validation_tree, _ = build_tree_dataset(human_validation_project, methodology_mapping=methodology_mapping)
    test_tree, _ = build_tree_dataset(human_test_project, methodology_mapping=methodology_mapping)
    return train_tree, human_train_tree, validation_tree, test_tree


def evaluate_variant(
    *,
    agency: str,
    comparison_group: str,
    human_train_project: pd.DataFrame,
    human_validation_project: pd.DataFrame,
    human_test_project: pd.DataFrame,
    agency_augmented_train_project: pd.DataFrame,
    baseline_params: dict[str, object],
    weighted_params: dict[str, object],
    weighted_variant_params: dict[str, object],
    best_overall: dict[str, object],
) -> ComparisonResult:
    train_project, cadt_only_project, cadt_train_rows = build_variant_train_project(
        agency=agency,
        comparison_group=comparison_group,
        human_train_project=human_train_project,
        agency_augmented_train_project=agency_augmented_train_project,
    )
    train_tree, human_train_tree, validation_tree, test_tree = build_datasets(
        train_project=train_project,
        human_train_project=human_train_project,
        human_validation_project=human_validation_project,
        human_test_project=human_test_project,
    )

    X_train = train_tree.drop(columns=["final_tier", "y_encoded"], errors="ignore")
    y_train = train_tree["y_encoded"].astype(int).reset_index(drop=True)
    X_human_train = human_train_tree.drop(columns=["final_tier", "y_encoded"], errors="ignore")
    y_human_train = human_train_tree["y_encoded"].astype(int).reset_index(drop=True)
    X_val = validation_tree.drop(columns=["final_tier", "y_encoded"], errors="ignore")
    y_val = validation_tree["y_encoded"].astype(int).reset_index(drop=True)
    X_test = test_tree.drop(columns=["final_tier", "y_encoded"], errors="ignore")
    y_test = test_tree["y_encoded"].astype(int).reset_index(drop=True)

    preprocessor = fit_preprocessor(X_train)
    X_train_enc = preprocessor.fit_transform(X_train)
    X_human_train_enc = preprocessor.transform(X_human_train)
    X_val_enc = preprocessor.transform(X_val)
    X_test_enc = preprocessor.transform(X_test)

    if comparison_group == "human_only_baseline":
        model = make_xgb_classifier(baseline_params)
        sample_weight = build_human_only_weights(y_train)
        min_domain_score = 0.0
        cadt_weight = 0.0
        domain_weight_floor = 0.0
    else:
        model = make_xgb_classifier(weighted_params)
        human_rows_in_train = int(len(train_project) - len(cadt_only_project))
        human_train_y_in_train = y_train.iloc[:human_rows_in_train].reset_index(drop=True)
        cadt_only_y = y_train.iloc[human_rows_in_train:].reset_index(drop=True)
        human_weights, cadt_weights = build_weighted_cadt_sample_weights(
            human_train_project=human_train_project,
            human_anchor_y=y_human_train,
            human_train_y_in_train=human_train_y_in_train,
            cadt_only_project=cadt_only_project,
            cadt_only_y=cadt_only_y,
            cadt_weight=float(weighted_variant_params["cadt_weight"]),
            domain_weight_floor=float(weighted_variant_params["domain_weight_floor"]),
        )
        sample_weight = np.concatenate([human_weights, cadt_weights], axis=0)
        min_domain_score = float(best_overall["min_domain_score"])
        cadt_weight = float(weighted_variant_params["cadt_weight"])
        domain_weight_floor = float(weighted_variant_params["domain_weight_floor"])

    model.fit(
        X_train_enc,
        y_train.to_numpy(),
        sample_weight=sample_weight,
        eval_set=[(X_val_enc, y_val.to_numpy())],
        verbose=False,
    )

    train_pred = model.predict(X_human_train_enc)
    val_pred = model.predict(X_val_enc)
    test_pred = model.predict(X_test_enc)

    train_metrics = calc_metrics(y_human_train.to_numpy(), train_pred)
    val_metrics = calc_metrics(y_val.to_numpy(), val_pred)
    test_metrics = calc_metrics(y_test.to_numpy(), test_pred)

    accuracy_gap_train_val = train_metrics["accuracy"] - val_metrics["accuracy"]
    f1_gap_train_val = train_metrics["f1_macro"] - val_metrics["f1_macro"]
    bal_gap_train_val = train_metrics["balanced_accuracy"] - val_metrics["balanced_accuracy"]

    return ComparisonResult(
        agency=agency,
        comparison_group=comparison_group,
        model="XGBoost",
        train_variant=(
            "human_only_train"
            if comparison_group == "human_only_baseline"
            else "human_train_plus_cadt_train_only"
        ),
        validation_variant="human_only_validation",
        test_variant="human_only_test",
        human_train_rows=int(len(human_train_project)),
        cadt_train_rows=int(cadt_train_rows),
        total_train_rows=int(len(train_project)),
        human_validation_rows=int(len(human_validation_project)),
        human_test_rows=int(len(human_test_project)),
        min_domain_score=min_domain_score,
        cadt_weight=cadt_weight,
        domain_weight_floor=domain_weight_floor,
        best_iteration=int(getattr(model, "best_iteration", MAX_ESTIMATORS - 1)),
        selection_score_val=compute_selection_score(val_metrics["f1_macro"], f1_gap_train_val),
        accuracy_train_human=train_metrics["accuracy"],
        f1_macro_train_human=train_metrics["f1_macro"],
        bal_acc_train_human=train_metrics["balanced_accuracy"],
        accuracy_val=val_metrics["accuracy"],
        f1_macro_val=val_metrics["f1_macro"],
        bal_acc_val=val_metrics["balanced_accuracy"],
        accuracy_test=test_metrics["accuracy"],
        f1_macro_test=test_metrics["f1_macro"],
        bal_acc_test=test_metrics["balanced_accuracy"],
        accuracy_gap_train_val=accuracy_gap_train_val,
        f1_macro_gap_train_val=f1_gap_train_val,
        bal_acc_gap_train_val=bal_gap_train_val,
        accuracy_gap_val_test=val_metrics["accuracy"] - test_metrics["accuracy"],
        f1_macro_gap_val_test=val_metrics["f1_macro"] - test_metrics["f1_macro"],
        bal_acc_gap_val_test=val_metrics["balanced_accuracy"] - test_metrics["balanced_accuracy"],
    )


def build_summary(result_df: pd.DataFrame) -> pd.DataFrame:
    agency_best = (
        result_df.sort_values(
            ["agency", "selection_score_val", "f1_macro_val", "accuracy_val"],
            ascending=[True, False, False, False],
        )
        .groupby("agency", as_index=False)
        .head(1)
        .copy()
    )
    agency_best.insert(0, "summary_type", "agency_best")

    group_mean = (
        result_df.groupby("comparison_group", as_index=False)[
            [
                "selection_score_val",
                "accuracy_val",
                "f1_macro_val",
                "accuracy_test",
                "f1_macro_test",
                "accuracy_gap_val_test",
                "f1_macro_gap_val_test",
            ]
        ]
        .mean()
        .copy()
    )
    group_mean.insert(0, "summary_type", "comparison_group_mean")
    group_mean.insert(1, "agency", "ALL")
    group_mean["model"] = "XGBoost"
    group_mean["train_variant"] = ""
    group_mean["validation_variant"] = "human_only_validation"
    group_mean["test_variant"] = "human_only_test"

    common_columns = [
        "summary_type",
        "agency",
        "comparison_group",
        "model",
        "train_variant",
        "validation_variant",
        "test_variant",
        "selection_score_val",
        "accuracy_val",
        "f1_macro_val",
        "accuracy_test",
        "f1_macro_test",
        "accuracy_gap_val_test",
        "f1_macro_gap_val_test",
    ]
    return pd.concat(
        [
            agency_best[common_columns],
            group_mean[common_columns],
        ],
        ignore_index=True,
    )


def build_notes(result_df: pd.DataFrame, summary_df: pd.DataFrame) -> str:
    group_mean = (
        result_df.groupby("comparison_group", as_index=False)[["accuracy_test", "f1_macro_test", "selection_score_val"]]
        .mean()
        .sort_values("selection_score_val", ascending=False)
        .reset_index(drop=True)
    )
    best_group = group_mean.iloc[0]
    agency_best = summary_df[summary_df["summary_type"] == "agency_best"].copy()

    lines = [
        "# Centralized Agency-Specific CADT Comparison v1",
        "",
        "This comparison keeps human-only validation and human-only test for every branch.",
        "The same fixed centralized XGBoost setup is reused across the three comparison groups so the main change is the training data design.",
        "",
        "## Compared groups",
        "",
        "- `human_only_baseline`: train on trusted human rows only.",
        "- `old_global_cadt_augmentation`: train on trusted human rows plus the old globally-labeled CADT branch.",
        "- `new_agency_specific_cadt_augmentation`: train on trusted human rows plus the new agency-specific CADT branch.",
        "",
        "## Overall reading",
        "",
        f"- Best mean selection score across agencies: `{best_group['comparison_group']}`.",
        f"- Mean test accuracy for that group: `{best_group['accuracy_test']:.4f}`.",
        f"- Mean test F1-macro for that group: `{best_group['f1_macro_test']:.4f}`.",
        "",
        "## Best group by agency",
        "",
    ]

    for row in agency_best.itertuples(index=False):
        lines.append(
            f"- `{row.agency}`: `{row.comparison_group}` "
            f"(val acc `{row.accuracy_val:.4f}`, val F1 `{row.f1_macro_val:.4f}`, "
            f"test acc `{row.accuracy_test:.4f}`, test F1 `{row.f1_macro_test:.4f}`)"
        )

    lines.extend(
        [
            "",
            "## Important note",
            "",
            "The evaluation policy is safe in this comparison because validation and test are human-only.",
            "For the strictest end-to-end pseudo-labeling discipline, the agency-specific CADT labelers can later be regenerated using the exact saved human train holdouts before the final thesis run.",
        ]
    )
    return "\n".join(lines) + "\n"


def main() -> int:
    baseline_payload, weighted_payload, best_overall = load_best_params()
    baseline_params = baseline_payload["xgboost_params"]
    weighted_params = weighted_payload["xgboost_params"]
    weighted_variant_params = weighted_payload["variant_params"]

    results: list[ComparisonResult] = []
    for agency, holdout_config in HOLDOUT_RUNS.items():
        human_train_project = pd.read_csv(holdout_config["human_train"], low_memory=False)
        human_validation_project = pd.read_csv(holdout_config["human_validation"], low_memory=False)
        human_test_project = pd.read_csv(holdout_config["human_test"], low_memory=False)
        agency_augmented_train_project = pd.read_csv(holdout_config["augmented_train"], low_memory=False)

        for comparison_group in COMPARISON_GROUPS:
            result = evaluate_variant(
                agency=agency,
                comparison_group=comparison_group,
                human_train_project=human_train_project,
                human_validation_project=human_validation_project,
                human_test_project=human_test_project,
                agency_augmented_train_project=agency_augmented_train_project,
                baseline_params=baseline_params,
                weighted_params=weighted_params,
                weighted_variant_params=weighted_variant_params,
                best_overall=best_overall,
            )
            results.append(result)
            print(
                f"{agency:7} | {comparison_group:34} | "
                f"val Acc={result.accuracy_val:.4f} | val F1={result.f1_macro_val:.4f} | "
                f"test Acc={result.accuracy_test:.4f} | test F1={result.f1_macro_test:.4f}"
            )

    result_df = pd.DataFrame([asdict(row) for row in results])
    summary_df = build_summary(result_df)
    notes_text = build_notes(result_df, summary_df)

    result_df.to_csv(OUTPUT_RESULTS, index=False)
    summary_df.to_csv(OUTPUT_SUMMARY, index=False)
    OUTPUT_NOTES.write_text(notes_text, encoding="utf-8")

    print(f"\nSaved results: {OUTPUT_RESULTS}")
    print(f"Saved summary: {OUTPUT_SUMMARY}")
    print(f"Saved notes: {OUTPUT_NOTES}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
