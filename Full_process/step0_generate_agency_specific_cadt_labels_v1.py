from __future__ import annotations

import json
import warnings
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import MaxAbsScaler, OneHotEncoder
from sklearn.exceptions import ConvergenceWarning

from cadt_pipeline_utils import build_project_key, normalize_country_to_iso3, normalize_registry_display
from step1_prepare_cadt_predicted_v1 import pick_date_like, pick_first_nonempty
from step3_preprocess_supervisor_v1 import (
    MISSING_TOKEN,
    normalize_country,
    normalize_methodology,
    normalize_project_label,
    normalize_project_name,
    normalize_registry,
    normalize_status,
)


RANDOM_STATE = 42
TEST_SIZE = 0.20
VAL_SIZE_WITHIN_TRAIN_POOL = 0.25
PSEUDO_LABEL_MODEL_TYPE = "logistic_regression"
PSEUDO_LABEL_VERSION = "agency_specific_cadt_v1"

warnings.filterwarnings("ignore", category=ConvergenceWarning)

CALYX_STEP1 = Path("calyx_step1_schema_recommended.csv")
BEZERO_STEP1 = Path("bezero_step1_schema_recommended.csv")
SYLVERA_STEP1 = Path("sylvera_step1_schema_recommended.csv")
CADT_RAW_INPUT = Path("cadt_project_predictions.csv")

OUTPUT_FILES = {
    "sylvera": Path("cadt_project_predictions_sylvera_agency_specific_cadt_v1.csv"),
    "calyx": Path("cadt_project_predictions_calyx_agency_specific_cadt_v1.csv"),
    "bezero": Path("cadt_project_predictions_bezero_agency_specific_cadt_v1.csv"),
}
OUTPUT_SUMMARY = Path("cadt_agency_specific_labeling_summary_v1.csv")

TIER_TO_TEXT = {1: "Tier 1", 2: "Tier 2", 3: "Tier 3"}
AGENCY_INPUTS = {
    "sylvera": SYLVERA_STEP1,
    "calyx": CALYX_STEP1,
    "bezero": BEZERO_STEP1,
}


@dataclass
class AgencyLabelingSummary:
    agency: str
    human_total_rows: int
    human_train_rows: int
    human_val_rows: int
    human_test_rows: int
    cadt_rows_predicted: int
    val_accuracy: float
    val_f1_macro: float
    test_accuracy: float
    test_f1_macro: float
    predicted_tier_1_count: int
    predicted_tier_2_count: int
    predicted_tier_3_count: int
    train_class_distribution: str
    val_class_distribution: str
    test_class_distribution: str


def load_human_step1(path: Path) -> pd.DataFrame:
    if not path.exists():
        raise FileNotFoundError(f"Missing trusted human Step 1 file: {path}")
    df = pd.read_csv(path, low_memory=False)
    if "target_tier" not in df.columns:
        raise ValueError(f"Expected target_tier column in {path}")
    df["target_tier"] = pd.to_numeric(df["target_tier"], errors="coerce")
    df = df.dropna(subset=["target_tier"]).copy()
    df["target_tier"] = df["target_tier"].astype(int)
    return df.reset_index(drop=True)


def build_unlabeled_cadt_step1_like(raw_cadt: pd.DataFrame) -> pd.DataFrame:
    registry_name = [
        normalize_registry_display(pick_first_nonempty(origin, current))
        for origin, current in zip(raw_cadt["registryOfOrigin"], raw_cadt["currentRegistry"], strict=False)
    ]
    registry_project_id = [
        pick_first_nonempty(origin_id, project_id)
        for origin_id, project_id in zip(raw_cadt["originProjectId"], raw_cadt["projectId"], strict=False)
    ]

    cadt = pd.DataFrame(
        {
            "project_key": [build_project_key(reg, pid) for reg, pid in zip(registry_name, registry_project_id, strict=False)],
            "agency": "cadt_unlabeled",
            "project_name": raw_cadt["projectName"].fillna("").astype(str).str.strip(),
            "registry_name": registry_name,
            "registry_project_id": registry_project_id,
            "country": raw_cadt["country_raw"].map(normalize_country_to_iso3),
            "country_raw": raw_cadt["country_raw"].fillna("").astype(str).str.strip(),
            "project_type": raw_cadt["sector"].fillna("").astype(str).str.strip(),
            "project_subtype": raw_cadt["projectType"].fillna("").astype(str).str.strip(),
            "status": raw_cadt["projectStatus"].fillna("").astype(str).str.strip(),
            "start_date_like": raw_cadt.apply(pick_date_like, axis=1),
            "methodology": raw_cadt["methodology"].fillna("").astype(str).str.strip(),
            "proponent": raw_cadt["projectDeveloper"].fillna("").astype(str).str.strip(),
            "credits_amount_hint": pd.to_numeric(raw_cadt["credits_amount_hint_raw"], errors="coerce"),
        }
    )

    for column in ["project_name", "country", "project_type", "project_subtype", "status", "methodology", "proponent"]:
        cadt[column] = cadt[column].replace("", MISSING_TOKEN)
    return cadt.reset_index(drop=True)


def build_feature_frame(df: pd.DataFrame) -> pd.DataFrame:
    frame = pd.DataFrame()
    frame["project_name_norm"] = df["project_name"].map(lambda value: normalize_project_name(value, value))
    frame["registry_name"] = df["registry_name"].map(normalize_registry)
    frame["country"] = df["country"].map(normalize_country)
    frame["project_type"] = df["project_type"].map(normalize_project_label)
    frame["project_subtype"] = df["project_subtype"].map(normalize_project_label)
    frame["status"] = df["status"].map(normalize_status)
    frame["methodology_norm"] = df["methodology"].map(normalize_methodology)

    parsed_dates = pd.to_datetime(df["start_date_like"], errors="coerce", utc=True)
    year = parsed_dates.dt.year.fillna(0).astype(int)
    frame["start_year_offset"] = np.where(year > 0, year - 2000, 0).astype(int)

    credits = pd.to_numeric(df["credits_amount_hint"], errors="coerce").fillna(0.0).clip(lower=0.0)
    frame["credits_log1p"] = np.log1p(credits).astype(float)

    text_parts = pd.DataFrame(
        {
            "project_name_norm": frame["project_name_norm"],
            "project_type": frame["project_type"],
            "project_subtype": frame["project_subtype"],
            "status": frame["status"],
            "methodology_norm": frame["methodology_norm"],
        }
    )
    frame["combined_text"] = text_parts.apply(
        lambda row: " ".join(value for value in row.tolist() if value and value != MISSING_TOKEN),
        axis=1,
    )
    frame["combined_text"] = frame["combined_text"].replace("", MISSING_TOKEN)
    return frame


def class_distribution(y: pd.Series) -> dict[str, int]:
    counts = y.value_counts().sort_index().reindex([1, 2, 3], fill_value=0)
    return {f"Tier {idx}": int(count) for idx, count in counts.items()}


def safe_stratified_split(
    df: pd.DataFrame,
    *,
    label_col: str,
    test_size: float,
    random_state: int,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    label_counts = df[label_col].value_counts()
    if len(label_counts) < 2:
        raise ValueError("Need at least two classes for stratified pseudo-labeler splitting.")
    if int(label_counts.min()) < 2:
        raise ValueError("At least one class has fewer than 2 rows; cannot do safe stratified splitting.")

    left_idx, right_idx = train_test_split(
        df.index,
        test_size=test_size,
        random_state=random_state,
        stratify=df[label_col],
    )
    return df.loc[left_idx].reset_index(drop=True), df.loc[right_idx].reset_index(drop=True)


def build_pipeline() -> Pipeline:
    preprocessor = ColumnTransformer(
        transformers=[
            ("text", TfidfVectorizer(max_features=2500, ngram_range=(1, 2), min_df=3), "combined_text"),
            (
                "cat",
                OneHotEncoder(handle_unknown="ignore", sparse_output=True),
                ["registry_name", "country", "project_type", "project_subtype", "status"],
            ),
            ("num", MaxAbsScaler(), ["start_year_offset", "credits_log1p"]),
        ],
        remainder="drop",
        sparse_threshold=0.3,
    )
    classifier = LogisticRegression(
        max_iter=8000,
        tol=1e-3,
        C=0.5,
        class_weight="balanced",
        solver="saga",
        random_state=RANDOM_STATE,
    )
    return Pipeline(
        steps=[
            ("preprocessor", preprocessor),
            ("classifier", classifier),
        ]
    )


def evaluate_predictions(y_true: pd.Series, y_pred: np.ndarray) -> tuple[float, float]:
    return (
        float(accuracy_score(y_true, y_pred)),
        float(f1_score(y_true, y_pred, average="macro")),
    )


def run_for_agency(
    *,
    agency: str,
    human_df: pd.DataFrame,
    cadt_raw_df: pd.DataFrame,
    cadt_step1_like: pd.DataFrame,
) -> AgencyLabelingSummary:
    train_pool_df, test_df = safe_stratified_split(
        human_df,
        label_col="target_tier",
        test_size=TEST_SIZE,
        random_state=RANDOM_STATE,
    )
    train_df, val_df = safe_stratified_split(
        train_pool_df,
        label_col="target_tier",
        test_size=VAL_SIZE_WITHIN_TRAIN_POOL,
        random_state=RANDOM_STATE,
    )

    X_train = build_feature_frame(train_df)
    X_val = build_feature_frame(val_df)
    X_test = build_feature_frame(test_df)
    X_cadt = build_feature_frame(cadt_step1_like)

    y_train = train_df["target_tier"].astype(int)
    y_val = val_df["target_tier"].astype(int)
    y_test = test_df["target_tier"].astype(int)

    pipeline = build_pipeline()
    pipeline.fit(X_train, y_train)

    val_pred = pipeline.predict(X_val)
    test_pred = pipeline.predict(X_test)
    cadt_pred = pipeline.predict(X_cadt).astype(int)

    val_accuracy, val_f1_macro = evaluate_predictions(y_val, val_pred)
    test_accuracy, test_f1_macro = evaluate_predictions(y_test, test_pred)

    output_df = cadt_raw_df.copy()
    if "model_predicted_tier" in output_df.columns:
        output_df["previous_model_predicted_tier_global"] = output_df["model_predicted_tier"]
    output_df["model_predicted_tier_num"] = cadt_pred
    output_df["model_predicted_tier"] = pd.Series(cadt_pred).map(TIER_TO_TEXT)
    output_df["pseudo_label_source_agency"] = agency
    output_df["pseudo_label_model_type"] = PSEUDO_LABEL_MODEL_TYPE
    output_df["pseudo_label_version"] = PSEUDO_LABEL_VERSION
    output_df["label_source_type"] = "model_predicted"
    output_df.to_csv(OUTPUT_FILES[agency], index=False)

    prediction_counts = pd.Series(cadt_pred).value_counts().sort_index().reindex([1, 2, 3], fill_value=0)
    return AgencyLabelingSummary(
        agency=agency,
        human_total_rows=int(len(human_df)),
        human_train_rows=int(len(train_df)),
        human_val_rows=int(len(val_df)),
        human_test_rows=int(len(test_df)),
        cadt_rows_predicted=int(len(cadt_pred)),
        val_accuracy=val_accuracy,
        val_f1_macro=val_f1_macro,
        test_accuracy=test_accuracy,
        test_f1_macro=test_f1_macro,
        predicted_tier_1_count=int(prediction_counts.loc[1]),
        predicted_tier_2_count=int(prediction_counts.loc[2]),
        predicted_tier_3_count=int(prediction_counts.loc[3]),
        train_class_distribution=json.dumps(class_distribution(y_train), sort_keys=True),
        val_class_distribution=json.dumps(class_distribution(y_val), sort_keys=True),
        test_class_distribution=json.dumps(class_distribution(y_test), sort_keys=True),
    )


def main() -> int:
    for path in [*AGENCY_INPUTS.values(), CADT_RAW_INPUT]:
        if not path.exists():
            raise FileNotFoundError(f"Missing required input: {path}")

    cadt_raw_df = pd.read_csv(CADT_RAW_INPUT, low_memory=False)
    cadt_step1_like = build_unlabeled_cadt_step1_like(cadt_raw_df)

    summary_rows: list[AgencyLabelingSummary] = []
    for agency, path in AGENCY_INPUTS.items():
        human_df = load_human_step1(path)
        summary = run_for_agency(
            agency=agency,
            human_df=human_df,
            cadt_raw_df=cadt_raw_df,
            cadt_step1_like=cadt_step1_like,
        )
        summary_rows.append(summary)
        print(
            f"{agency:8} | train={summary.human_train_rows:4d} | "
            f"val_acc={summary.val_accuracy:.4f} | test_acc={summary.test_accuracy:.4f} | "
            f"cadt_rows={summary.cadt_rows_predicted}"
        )

    summary_df = pd.DataFrame([asdict(row) for row in summary_rows])
    summary_df.to_csv(OUTPUT_SUMMARY, index=False)

    print(f"Saved summary: {OUTPUT_SUMMARY}")
    for agency, path in OUTPUT_FILES.items():
        print(f"Saved {agency} predictions: {path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
