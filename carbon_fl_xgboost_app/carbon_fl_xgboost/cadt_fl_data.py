from __future__ import annotations

import json
import re
import unicodedata
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.utils.class_weight import compute_class_weight

from .leakage_detector import assert_no_feature_leakage, assert_preprocessor_safe
from .feature_schema import select_predictive_features
from .preprocessing import build_preprocessor_from_config, fit_human_training_preprocessor
from .sample_weighting import apply_explicit_sample_weights, legacy_compatible_weight_config

REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_SOURCE_ROOT = REPO_ROOT.parent / "Full_process"
DEFAULT_HUMAN_PROJECT_CSV = DEFAULT_SOURCE_ROOT / "step2_project_level_final.csv"
DEFAULT_AUGMENTED_PROJECT_CSV = DEFAULT_SOURCE_ROOT / "step2_project_level_final_with_cadt_v1.csv"
DEFAULT_DOMAIN_SIMILARITY_CONFIG = REPO_ROOT.parent / "configs" / "cadt_domain_similarity_v1.json"
DEFAULT_CADT_RELIABILITY_CONFIG = REPO_ROOT.parent / "configs" / "cadt_reliability_v1.json"
DEFAULT_AGENCY_SPECIFIC_HOLDOUT_FILES = {
    "sylvera": {
        "human_train": DEFAULT_SOURCE_ROOT / "step2_project_level_sylvera_human_train_agency_specific_cadt_holdout_v1.csv",
        "human_validation": DEFAULT_SOURCE_ROOT / "step2_project_level_sylvera_human_validation_agency_specific_cadt_holdout_v1.csv",
        "human_test": DEFAULT_SOURCE_ROOT / "step2_project_level_sylvera_human_test_agency_specific_cadt_holdout_v1.csv",
        "augmented_train": DEFAULT_SOURCE_ROOT / "step2_project_level_sylvera_augmented_train_agency_specific_cadt_holdout_v1.csv",
    },
    "calyx": {
        "human_train": DEFAULT_SOURCE_ROOT / "step2_project_level_calyx_human_train_agency_specific_cadt_holdout_v1.csv",
        "human_validation": DEFAULT_SOURCE_ROOT / "step2_project_level_calyx_human_validation_agency_specific_cadt_holdout_v1.csv",
        "human_test": DEFAULT_SOURCE_ROOT / "step2_project_level_calyx_human_test_agency_specific_cadt_holdout_v1.csv",
        "augmented_train": DEFAULT_SOURCE_ROOT / "step2_project_level_calyx_augmented_train_agency_specific_cadt_holdout_v1.csv",
    },
    "bezero": {
        "human_train": DEFAULT_SOURCE_ROOT / "step2_project_level_bezero_human_train_agency_specific_cadt_holdout_v1.csv",
        "human_validation": DEFAULT_SOURCE_ROOT / "step2_project_level_bezero_human_validation_agency_specific_cadt_holdout_v1.csv",
        "human_test": DEFAULT_SOURCE_ROOT / "step2_project_level_bezero_human_test_agency_specific_cadt_holdout_v1.csv",
        "augmented_train": DEFAULT_SOURCE_ROOT / "step2_project_level_bezero_augmented_train_agency_specific_cadt_holdout_v1.csv",
    },
}

RANDOM_STATE = 42
TEST_SIZE = 0.2
VAL_SIZE_WITHIN_TRAIN = 0.2
TARGET_COL = "y_encoded"
DISPLAY_TARGET = "final_tier"
LABEL_COL = "label"

BEST_MIN_DOMAIN_SCORE = 0.25
BEST_CADT_WEIGHT = 0.3614381770563153
BEST_DOMAIN_WEIGHT_FLOOR = 0.53128522691469
BEST_MAX_CADT_ROWS = 0
BEST_CADT_CLASS_BALANCE = False
BEST_CADT_PARTICIPATION_RATE = 1.0

MISSING_TOKEN = "missing"
UNKNOWN_ORDINAL = -1
CADT_RELIABILITY_COL = "cadt_reliability_score"
OWNER_AGENCY_COL = "owner_agency"

REGISTRY_ALIASES = {
    "vcs": "verified carbon standard",
    "verra": "verified carbon standard",
    "verified carbon standard": "verified carbon standard",
    "gs": "gold standard",
    "gold standard": "gold standard",
    "acr": "american carbon registry",
    "american carbon registry": "american carbon registry",
    "car": "climate action reserve",
    "climate action reserve": "climate action reserve",
    "cdm": "clean development mechanism",
    "clean development mechanism": "clean development mechanism",
    "puro": "puro.earth",
    "puro earth": "puro.earth",
    "puro.earth": "puro.earth",
}

PROJECT_ALIASES = {
    "arr": "afforestation reforestation and revegetation",
    "ifm": "improved forest management",
    "lfm": "landfill methane",
    "clw": "clean water",
    "wma mixed": "mixed project types",
    "redd+": "redd avoided deforestation",
}

STATUS_ALIASES = {
    "pre issuance": "pre issuance",
    "preissuance": "pre issuance",
    "issuance pending": "issuance pending",
    "on hold": "on hold",
}

SOURCE_NAME_MAP = {
    "calyx": "calyx",
    "bezero": "bezero",
    "sylvera": "sylvera",
    "cadt predicted": "cadt",
    "cadt_predicted": "cadt",
    "cadt": "cadt",
}
HUMAN_SOURCES = {"calyx", "bezero", "sylvera"}


@dataclass
class SplitBundle:
    human_base: pd.DataFrame
    augmented_base: pd.DataFrame
    human_train_base: pd.DataFrame
    human_train_augmented: pd.DataFrame
    human_val_base: pd.DataFrame
    human_test_base: pd.DataFrame
    cadt_only: pd.DataFrame


def normalize_ascii(value: object) -> str:
    if pd.isna(value):
        return ""
    text = str(value).strip()
    if not text or text.lower() == "nan":
        return ""
    return unicodedata.normalize("NFKD", text).encode("ascii", "ignore").decode("ascii")


def normalize_text(value: object) -> str:
    text = normalize_ascii(value).lower()
    if not text:
        return ""
    text = text.replace("&", " & ")
    text = re.sub(r"[\[\]\{\}\(\)\"']", " ", text)
    text = re.sub(r"[_/\\|,+-]+", " ", text)
    text = re.sub(r"[.:]+", " ", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text


def json_or_scalar_tokens(value: object) -> list[str]:
    raw = normalize_ascii(value)
    if not raw:
        return []
    segments = [seg.strip() for seg in raw.split(";") if seg.strip()]
    if not segments:
        segments = [raw]

    tokens: list[str] = []
    for segment in segments:
        parsed = None
        if segment.startswith("[") and segment.endswith("]"):
            try:
                parsed = json.loads(segment.replace("'", '"'))
            except Exception:
                parsed = None
        if isinstance(parsed, list):
            for item in parsed:
                if isinstance(item, (str, int, float)):
                    tokens.append(str(item))
        else:
            tokens.append(segment)
    return tokens


def dedupe_preserve_order(values: list[str]) -> list[str]:
    seen: set[str] = set()
    ordered: list[str] = []
    for value in values:
        if value and value not in seen:
            seen.add(value)
            ordered.append(value)
    return ordered


def normalize_registry(value: object) -> str:
    cleaned = normalize_text(value)
    if not cleaned:
        return MISSING_TOKEN
    return REGISTRY_ALIASES.get(cleaned, cleaned)


def normalize_country(value: object) -> str:
    text = normalize_ascii(value).strip().upper()
    if not text or text == "NAN":
        return MISSING_TOKEN
    text = re.sub(r"[^A-Z]", "", text)
    return text or MISSING_TOKEN


def normalize_project_label(value: object) -> str:
    cleaned = normalize_text(value)
    if not cleaned:
        return MISSING_TOKEN
    return PROJECT_ALIASES.get(cleaned, cleaned)


def normalize_status(value: object) -> str:
    cleaned = normalize_text(value)
    if not cleaned:
        return MISSING_TOKEN
    return STATUS_ALIASES.get(cleaned, cleaned)


def normalize_methodology(value: object) -> str:
    tokens = [normalize_text(token) for token in json_or_scalar_tokens(value)]
    tokens = [token for token in tokens if token and token != "[]"]
    tokens = dedupe_preserve_order(tokens)
    return ";".join(tokens) if tokens else MISSING_TOKEN


def split_normalized_sources(value: object) -> list[str]:
    tokens = [normalize_text(token) for token in json_or_scalar_tokens(value)]
    normalized: list[str] = []
    for token in tokens:
        mapped = SOURCE_NAME_MAP.get(token)
        if mapped:
            normalized.append(mapped)
    return dedupe_preserve_order(normalized)


def normalize_agencies(value: object) -> str:
    tokens = split_normalized_sources(value)
    return ";".join(tokens) if tokens else MISSING_TOKEN


def human_sources_from_value(value: object) -> list[str]:
    return [source for source in split_normalized_sources(value) if source in HUMAN_SOURCES]


def normalize_project_name(raw_name: object, fallback_name: object) -> str:
    cleaned = normalize_text(raw_name)
    if cleaned:
        return cleaned
    cleaned = normalize_text(fallback_name)
    return cleaned or MISSING_TOKEN


def build_methodology_mapping(methodology: pd.Series) -> dict[str, int]:
    unique_values = sorted(value for value in methodology.dropna().unique() if value != MISSING_TOKEN)
    mapping = {MISSING_TOKEN: 0}
    mapping.update({value: idx for idx, value in enumerate(unique_values, start=1)})
    return mapping


def encode_methodology(methodology: pd.Series, mapping: dict[str, int]) -> pd.Series:
    series = methodology.fillna(MISSING_TOKEN).astype(str)
    return series.map(mapping).fillna(UNKNOWN_ORDINAL).astype(int)


def normalize_project_frame(
    df: pd.DataFrame,
    methodology_mapping: dict[str, int] | None = None,
) -> tuple[pd.DataFrame, dict[str, int]]:
    frame = df.reset_index(drop=True).copy()
    model_ready = pd.DataFrame()
    model_ready["project_name_norm"] = [
        normalize_project_name(raw, fallback)
        for raw, fallback in zip(frame["project_name"], frame["project_name_norm"], strict=False)
    ]
    model_ready["registry_name"] = frame["registry_name"].map(normalize_registry)
    model_ready["country"] = frame["country"].map(normalize_country)
    model_ready["project_type"] = frame["project_type"].map(normalize_project_label)
    model_ready["project_subtype"] = frame["project_subtype"].map(normalize_project_label)
    model_ready["status"] = frame["status"].map(normalize_status)
    parsed_dates = pd.to_datetime(frame["start_date_like"], errors="coerce", utc=True)
    model_ready["start_date_like"] = parsed_dates.dt.tz_convert(None).dt.strftime("%Y-%m-%d").fillna("")
    model_ready["methodology"] = frame["methodology"].map(normalize_methodology)
    model_ready["final_source_agencies"] = frame["final_source_agencies"].map(normalize_agencies)
    model_ready["num_agencies"] = pd.to_numeric(frame["num_agencies"], errors="coerce")
    model_ready["num_ratings"] = pd.to_numeric(frame["num_ratings"], errors="coerce")
    model_ready[DISPLAY_TARGET] = pd.to_numeric(frame[DISPLAY_TARGET], errors="coerce").astype(int)
    model_ready[TARGET_COL] = model_ready[DISPLAY_TARGET] - 1

    if methodology_mapping is None:
        methodology_mapping = build_methodology_mapping(model_ready["methodology"])
    model_ready["methodology_ordinal"] = encode_methodology(model_ready["methodology"], methodology_mapping)
    model_ready["credits_amount_hint"] = pd.to_numeric(frame["credits_amount_hint"], errors="coerce")
    return model_ready, methodology_mapping


def build_tree_features(model_ready: pd.DataFrame) -> pd.DataFrame:
    tree = pd.DataFrame()
    for column in [
        "registry_name",
        "country",
        "project_type",
        "project_subtype",
        "status",
        "final_source_agencies",
    ]:
        tree[column] = model_ready[column].fillna(MISSING_TOKEN)

    parsed_dates = pd.to_datetime(model_ready["start_date_like"], errors="coerce")
    start_date_missing = parsed_dates.isna().astype(int)
    start_year = parsed_dates.dt.year.fillna(0).astype(int)
    start_month = parsed_dates.dt.month.fillna(0).astype(int)
    start_quarter = np.where(start_month > 0, ((start_month - 1) // 3) + 1, 0).astype(int)
    start_dayofyear = parsed_dates.dt.dayofyear.fillna(0).astype(int)

    num_agencies = pd.to_numeric(model_ready["num_agencies"], errors="coerce")
    num_ratings = pd.to_numeric(model_ready["num_ratings"], errors="coerce")
    num_agencies_missing = num_agencies.isna().astype(int)
    num_ratings_missing = num_ratings.isna().astype(int)
    num_agencies_filled = num_agencies.fillna(0.0)
    num_ratings_filled = num_ratings.fillna(0.0)

    tree["methodology_ordinal"] = model_ready["methodology_ordinal"].astype(int)
    tree["methodology"] = model_ready["methodology"].fillna(MISSING_TOKEN)
    tree["credits_amount_hint"] = model_ready["credits_amount_hint"]
    tree["methodology_missing"] = (model_ready["methodology"] == MISSING_TOKEN).astype(int)
    tree["start_year"] = start_year
    tree["start_month"] = start_month
    tree["start_quarter"] = start_quarter
    tree["start_dayofyear"] = start_dayofyear
    tree["start_date_missing"] = start_date_missing
    tree["num_agencies"] = num_agencies_filled
    tree["num_ratings"] = num_ratings_filled
    tree["num_agencies_missing"] = num_agencies_missing
    tree["num_ratings_missing"] = num_ratings_missing
    tree["ratings_per_agency"] = np.where(num_agencies_filled > 0, num_ratings_filled / num_agencies_filled, 0.0)
    tree["project_type_equals_subtype"] = (
        (model_ready["project_type"] != MISSING_TOKEN)
        & (model_ready["project_type"] == model_ready["project_subtype"])
    ).astype(int)
    tree[DISPLAY_TARGET] = model_ready[DISPLAY_TARGET].astype(int)
    tree[TARGET_COL] = model_ready[TARGET_COL].astype(int)
    tree["final_rating"] = tree[DISPLAY_TARGET].astype(int)
    tree[LABEL_COL] = tree[TARGET_COL].astype(int)
    return tree


def build_tree_dataset(
    project_df: pd.DataFrame,
    methodology_mapping: dict[str, int] | None = None,
) -> tuple[pd.DataFrame, dict[str, int]]:
    normalized, methodology_mapping = normalize_project_frame(project_df, methodology_mapping=methodology_mapping)
    tree = build_tree_features(normalized)
    n_rows = len(project_df)
    label_source = (
        project_df["label_source_type"]
        if "label_source_type" in project_df.columns
        else pd.Series(["human_rated"] * n_rows, index=project_df.index)
    )
    has_human = (
        pd.to_numeric(project_df["has_human_rating"], errors="coerce").fillna(1)
        if "has_human_rating" in project_df.columns
        else pd.Series([1] * n_rows, index=project_df.index)
    )
    has_cadt = (
        pd.to_numeric(project_df["has_cadt_predicted"], errors="coerce").fillna(0)
        if "has_cadt_predicted" in project_df.columns
        else pd.Series([0] * n_rows, index=project_df.index)
    )
    tree["project_group_id"] = project_df["project_group_id"].astype(str).to_numpy()
    tree["project_key_primary"] = project_df["project_key_primary"].astype(str).to_numpy()
    tree["label_source_type"] = label_source.fillna("unknown").astype(str).to_numpy()
    tree["has_human_rating"] = has_human.astype(int).to_numpy()
    tree["has_cadt_predicted"] = has_cadt.astype(int).to_numpy()
    tree["human_agencies"] = project_df["final_source_agencies"].apply(
        lambda value: ";".join(human_sources_from_value(value)) or MISSING_TOKEN
    ).to_numpy()
    if OWNER_AGENCY_COL in project_df.columns:
        tree[OWNER_AGENCY_COL] = project_df[OWNER_AGENCY_COL].fillna(MISSING_TOKEN).astype(str).str.lower().to_numpy()
    tree["source_group"] = np.where(tree["has_human_rating"] == 1, "human", "cadt")
    tree["sample_weight"] = 1.0
    if "domain_score" in project_df.columns:
        tree["domain_score"] = (
            pd.to_numeric(project_df["domain_score"], errors="coerce").fillna(1.0).clip(0.0, 1.0).to_numpy()
        )
    else:
        tree["domain_score"] = 1.0
    # Audit-only diagnostics. The explicit feature schema excludes these from model inputs.
    for column in sorted(name for name in project_df if name.startswith("domain_similarity_match_")):
        tree[column] = pd.to_numeric(project_df[column], errors="coerce").to_numpy()
    tree[CADT_RELIABILITY_COL] = 1.0
    return tree, methodology_mapping


def build_preprocessor(X: pd.DataFrame) -> ColumnTransformer:
    X = X.copy()
    assert_no_feature_leakage(X.columns, stage="raw_dataframe_predictive_inputs")
    return build_preprocessor_from_config()


def save_preprocessor(preprocessor: ColumnTransformer, output_path: Path) -> None:
    if output_path.exists():
        raise FileExistsError(f"Refusing to overwrite fitted preprocessor: {output_path}")
    joblib.dump(preprocessor, output_path)


def save_label_mapping(output_path: Path) -> dict[str, int]:
    mapping = {str(idx): idx for idx in range(3)}
    output_path.write_text(json.dumps(mapping, indent=2), encoding="utf-8")
    return mapping


def load_project_sources(
    human_project_csv: Path,
    augmented_project_csv: Path,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    human_base = pd.read_csv(human_project_csv, low_memory=False)
    augmented_base = pd.read_csv(augmented_project_csv, low_memory=False)
    return human_base, augmented_base


def create_split_bundle(
    human_project_csv: Path = DEFAULT_HUMAN_PROJECT_CSV,
    augmented_project_csv: Path = DEFAULT_AUGMENTED_PROJECT_CSV,
    test_size: float = TEST_SIZE,
    val_size_within_train: float = VAL_SIZE_WITHIN_TRAIN,
    seed: int = RANDOM_STATE,
) -> SplitBundle:
    human_base, augmented_base = load_project_sources(human_project_csv, augmented_project_csv)

    train_pool_ids, test_ids = train_test_split(
        human_base["project_group_id"],
        test_size=test_size,
        random_state=seed,
        stratify=human_base[DISPLAY_TARGET],
    )
    train_pool = human_base[human_base["project_group_id"].isin(set(train_pool_ids.tolist()))].copy()
    train_ids, val_ids = train_test_split(
        train_pool["project_group_id"],
        test_size=val_size_within_train,
        random_state=seed,
        stratify=train_pool[DISPLAY_TARGET],
    )

    train_ids = set(train_ids.tolist())
    val_ids = set(val_ids.tolist())
    test_ids = set(test_ids.tolist())

    human_train_base = human_base[human_base["project_group_id"].isin(train_ids)].copy()
    human_val_base = human_base[human_base["project_group_id"].isin(val_ids)].copy()
    human_test_base = human_base[human_base["project_group_id"].isin(test_ids)].copy()
    human_train_augmented = augmented_base[augmented_base["project_group_id"].isin(train_ids)].copy()
    cadt_only = augmented_base[
        (augmented_base["has_human_rating"] == 0) & (augmented_base["has_cadt_predicted"] == 1)
    ].copy()

    return SplitBundle(
        human_base=human_base,
        augmented_base=augmented_base,
        human_train_base=human_train_base,
        human_train_augmented=human_train_augmented,
        human_val_base=human_val_base,
        human_test_base=human_test_base,
        cadt_only=cadt_only,
    )


def load_domain_similarity_config(path: Path = DEFAULT_DOMAIN_SIMILARITY_CONFIG) -> dict[str, Any]:
    """Load and validate the explicit five-field overlap policy."""
    config = json.loads(path.read_text(encoding="utf-8"))
    expected = ["registry_name", "country", "project_type", "project_subtype", "status"]
    fields = config.get("compared_fields", [])
    if config.get("schema_version") != "1.0" or [item.get("name") for item in fields] != expected:
        raise ValueError(f"Domain-similarity policy must define these ordered fields: {expected}")
    weights = [item.get("weight") for item in fields]
    if any(not isinstance(weight, (int, float)) or weight < 0 for weight in weights) or not np.isclose(sum(weights), 1.0):
        raise ValueError("Domain-similarity field weights must be non-negative and sum to one")
    if config.get("score_range") != [0.0, 1.0]:
        raise ValueError("Domain-similarity score range must be [0, 1]")
    for key in ("missing_value_score", "unseen_value_score", "empty_reference_score"):
        if config.get(key) != 0.0:
            raise ValueError(f"Domain-similarity policy requires {key}=0.0")
    if not config.get("missing_tokens") or MISSING_TOKEN not in {str(value).lower() for value in config["missing_tokens"]}:
        raise ValueError("Domain-similarity policy must identify the normalized missing token")
    return config


def build_domain_reference_sets(human_normalized: pd.DataFrame, config: dict[str, Any]) -> dict[str, set[str]]:
    """Build field-specific human-training vocabularies with all missing markers removed."""
    missing = {str(value).strip().lower() for value in config["missing_tokens"]}
    reference: dict[str, set[str]] = {}
    for field in config["compared_fields"]:
        name = field["name"]
        if name not in human_normalized:
            raise ValueError(f"Human reference data lacks domain-similarity field: {name}")
        values = human_normalized[name].fillna("").astype(str).str.strip()
        reference[name] = {value for value in values if value.lower() not in missing}
    return reference


def score_domain_similarity_field(values: pd.Series, reference_values: set[str], *, missing_tokens: set[str]) -> pd.Series:
    """Return a binary exact-normalized overlap score; missing and unseen values always score zero."""
    cleaned = values.fillna("").astype(str).str.strip()
    present = ~cleaned.str.lower().isin(missing_tokens)
    return (present & cleaned.isin(reference_values)).astype(float)


def build_domain_similarity_audit(human_train_project: pd.DataFrame, cadt_only_project: pd.DataFrame,
                                  config: dict[str, Any] | None = None) -> pd.DataFrame:
    """Return per-field overlap decisions and their configured weighted score for each CADT row."""
    policy = config or load_domain_similarity_config()
    component_names = [f"{policy['component_column_prefix']}{item['name']}" for item in policy["compared_fields"]]
    if cadt_only_project.empty:
        return pd.DataFrame({name: pd.Series(dtype=float) for name in [*component_names, policy["score_column"]]})
    # An empty reference has no eligible vocabulary, even if it has no declared columns.
    if human_train_project.empty:
        human_norm = pd.DataFrame({item["name"]: pd.Series(dtype="object") for item in policy["compared_fields"]})
    else:
        # normalize_project_frame also validates the established project-level input contract.
        human_norm, _ = normalize_project_frame(human_train_project, methodology_mapping=None)
    cadt_norm, _ = normalize_project_frame(cadt_only_project, methodology_mapping=None)
    references = build_domain_reference_sets(human_norm, policy)
    missing = {str(value).strip().lower() for value in policy["missing_tokens"]}
    audit = pd.DataFrame(index=cadt_only_project.index)
    weighted = np.zeros(len(cadt_only_project), dtype=float)
    for field, component_name in zip(policy["compared_fields"], component_names, strict=True):
        component = score_domain_similarity_field(cadt_norm[field["name"]], references[field["name"]], missing_tokens=missing)
        audit[component_name] = component.to_numpy()
        weighted += component.to_numpy() * float(field["weight"])
    audit[policy["score_column"]] = np.clip(weighted, 0.0, 1.0)
    return audit


def build_domain_overlap_scores(human_train_project: pd.DataFrame, cadt_only_project: pd.DataFrame) -> np.ndarray:
    """Backward-compatible final-score view of :func:`build_domain_similarity_audit`."""
    audit = build_domain_similarity_audit(human_train_project, cadt_only_project)
    return audit[load_domain_similarity_config()["score_column"]].to_numpy(dtype=float)


def _present_score(series: pd.Series) -> pd.Series:
    values = series.fillna("").astype(str).str.strip().str.lower()
    return (~values.isin({"", MISSING_TOKEN, "nan", "none"})).astype(float)


def load_cadt_reliability_config(path: Path = DEFAULT_CADT_RELIABILITY_CONFIG) -> dict[str, Any]:
    config = json.loads(path.read_text(encoding="utf-8"))
    expected = ["domain_similarity", "metadata_completeness", "registry_recognition",
        "methodology_availability_recognition", "date_availability_validity"]
    if config.get("schema_version") != "1.0" or list(config.get("components", {})) != expected:
        raise ValueError(f"CADT reliability policy must define ordered components: {expected}")
    coefficients = [config["components"][name].get("coefficient") for name in expected]
    if any(not isinstance(value, (int, float)) or value < 0 for value in coefficients) or not np.isclose(sum(coefficients), 1.0):
        raise ValueError("CADT reliability coefficients must be non-negative and sum to one")
    if config.get("raw_score_range") != [0.0, 1.0]:
        raise ValueError("CADT reliability raw score range must be [0, 1]")
    floor, ceiling = config.get("legacy_output_floor"), config.get("output_ceiling")
    if not isinstance(floor, (int, float)) or not isinstance(ceiling, (int, float)) or not 0 <= floor <= ceiling <= 1:
        raise ValueError("CADT reliability output bounds are invalid")
    return config


def _numeric_evidence(frame: pd.DataFrame, column: str, default: float) -> pd.Series:
    raw = frame[column] if column in frame else pd.Series(default, index=frame.index, dtype=float)
    return pd.to_numeric(raw, errors="coerce").fillna(default)


def reliability_domain_similarity(frame: pd.DataFrame) -> pd.Series:
    """Continuous domain overlap in [0,1]; absent/malformed values become zero."""
    return _numeric_evidence(frame, "domain_score", 0.0).clip(0.0, 1.0).astype(float)


def reliability_metadata_completeness(frame: pd.DataFrame) -> pd.Series:
    """Fraction of seven established metadata fields with usable values."""
    text_columns = ["registry_name", "country", "project_type", "project_subtype", "status"]
    parts = [_present_score(frame[name]) if name in frame else pd.Series(0.0, index=frame.index) for name in text_columns]
    parts.extend([(_numeric_evidence(frame, name, 0.0) > 0).astype(float) for name in ("methodology_ordinal", "start_year")])
    if len(frame) == 0: return pd.Series(index=frame.index, dtype=float)
    return pd.concat(parts, axis=1).mean(axis=1).reindex(frame.index).fillna(0.0).clip(0.0, 1.0).astype(float)


def reliability_registry_recognition(frame: pd.DataFrame) -> pd.Series:
    """Binary recognition of a normalized registry; this is not a registry-quality measure."""
    values = frame["registry_name"] if "registry_name" in frame else pd.Series(MISSING_TOKEN, index=frame.index)
    normalized = values.map(normalize_registry)
    return normalized.isin(set(REGISTRY_ALIASES.values())).astype(float)


def reliability_methodology_availability_recognition(frame: pd.DataFrame) -> pd.Series:
    """Binary evidence that methodology is present and has a positive known ordinal."""
    ordinal = _numeric_evidence(frame, "methodology_ordinal", 0.0)
    missing = _numeric_evidence(frame, "methodology_missing", 1.0)
    return ((ordinal > 0) & (missing == 0)).astype(float)


def reliability_date_availability_validity(frame: pd.DataFrame) -> pd.Series:
    """Binary evidence that parsing produced a positive year and did not flag the date missing."""
    year = _numeric_evidence(frame, "start_year", 0.0)
    missing = _numeric_evidence(frame, "start_date_missing", 1.0)
    return ((year > 0) & (missing == 0)).astype(float)


def compute_cadt_reliability_audit(cadt_tree: pd.DataFrame, config: dict[str, Any] | None = None) -> pd.DataFrame:
    """Compute five separately auditable components and their configured weighted score."""
    policy = config or load_cadt_reliability_config()
    prefix = policy["audit_column_prefix"]
    functions = {
        "domain_similarity": reliability_domain_similarity,
        "metadata_completeness": reliability_metadata_completeness,
        "registry_recognition": reliability_registry_recognition,
        "methodology_availability_recognition": reliability_methodology_availability_recognition,
        "date_availability_validity": reliability_date_availability_validity,
    }
    audit = pd.DataFrame(index=cadt_tree.index)
    raw = pd.Series(0.0, index=cadt_tree.index, dtype=float)
    for name, function in functions.items():
        component = function(cadt_tree).clip(0.0, 1.0).astype(float)
        audit[f"{prefix}{name}"] = component
        raw = raw.add(component * float(policy["components"][name]["coefficient"]), fill_value=0.0)
    audit[f"{prefix}raw_weighted_sum"] = raw.clip(0.0, 1.0)
    audit[policy["output_column"]] = raw.clip(float(policy["legacy_output_floor"]), float(policy["output_ceiling"]))
    return audit


def compute_cadt_reliability_scores(cadt_tree: pd.DataFrame) -> pd.Series:
    """Backward-compatible final-score view of the structured reliability audit."""
    return compute_cadt_reliability_audit(cadt_tree)[CADT_RELIABILITY_COL]


def summarize_numeric(values: pd.Series) -> dict[str, float | None]:
    cleaned = pd.to_numeric(values, errors="coerce").dropna()
    if cleaned.empty:
        return {"min": None, "mean": None, "max": None}
    return {
        "min": float(cleaned.min()),
        "mean": float(cleaned.mean()),
        "max": float(cleaned.max()),
    }


def build_class_weight_map(y: pd.Series) -> dict[int, float]:
    classes = np.sort(y.unique())
    weights = compute_class_weight(class_weight="balanced", classes=classes, y=y)
    return {int(cls): float(weight) for cls, weight in zip(classes, weights)}


def get_class_proportions(y: pd.Series) -> dict[int, float]:
    props = y.value_counts(normalize=True).sort_index().to_dict()
    return {int(cls): float(props.get(cls, 0.0)) for cls in range(3)}


def apply_cadt_participation_rate(cadt_only: pd.DataFrame, rate: float, seed: int) -> pd.DataFrame:
    rate = float(np.clip(rate, 0.0, 1.0))
    if rate >= 1.0 or cadt_only.empty:
        return cadt_only.reset_index(drop=True)
    if rate <= 0.0:
        return cadt_only.iloc[0:0].copy().reset_index(drop=True)
    keep_n = max(1, int(np.ceil(len(cadt_only) * rate)))
    sampled = cadt_only.sample(n=keep_n, random_state=int(seed)).copy()
    if "domain_score" in sampled.columns:
        sampled = sampled.sort_values(["domain_score", DISPLAY_TARGET], ascending=[False, True])
    return sampled.reset_index(drop=True)


def prepare_standard_frames(
    split_bundle: SplitBundle,
    min_domain_score: float = BEST_MIN_DOMAIN_SCORE,
    cadt_weight: float = BEST_CADT_WEIGHT,
    domain_weight_floor: float = BEST_DOMAIN_WEIGHT_FLOOR,
    max_cadt_rows: int | None = BEST_MAX_CADT_ROWS,
    cadt_class_balance: bool = BEST_CADT_CLASS_BALANCE,
    cadt_participation_rate: float = BEST_CADT_PARTICIPATION_RATE,
    cadt_sample_seed: int = RANDOM_STATE,
) -> dict[str, pd.DataFrame | dict[str, Any]]:
    human_train_project = split_bundle.human_train_augmented.copy()
    cadt_only = split_bundle.cadt_only.copy().reset_index(drop=True)
    domain_audit = build_domain_similarity_audit(human_train_project, cadt_only).reset_index(drop=True)
    cadt_domain_scores_full = domain_audit["domain_score"].to_numpy(dtype=float)
    keep_mask = cadt_domain_scores_full >= float(min_domain_score)
    cadt_only = cadt_only.loc[keep_mask].copy().reset_index(drop=True)
    retained_domain_audit = domain_audit.loc[keep_mask].reset_index(drop=True)
    cadt_rows_after_domain_filter = 0
    cadt_rows_after_max_rows = 0
    cadt_rows_after_participation = 0
    if len(cadt_only) > 0:
        for column in retained_domain_audit:
            cadt_only[column] = retained_domain_audit[column].to_numpy()
        cadt_rows_after_domain_filter = int(len(cadt_only))
        max_rows = int(max_cadt_rows or 0)
        if max_rows > 0 and len(cadt_only) > max_rows:
            cadt_only = sample_cadt_training_rows(
                cadt_only,
                max_rows=max_rows,
                class_balance=bool(cadt_class_balance),
                seed=int(cadt_sample_seed),
            )
        cadt_rows_after_max_rows = int(len(cadt_only))
        cadt_only = apply_cadt_participation_rate(
            cadt_only,
            rate=float(cadt_participation_rate),
            seed=int(cadt_sample_seed),
        )
        cadt_rows_after_participation = int(len(cadt_only))

    combined_train = pd.concat([human_train_project, cadt_only], ignore_index=True)

    train_tree, methodology_mapping = build_tree_dataset(combined_train, methodology_mapping=None)
    human_train_tree, _ = build_tree_dataset(human_train_project, methodology_mapping=methodology_mapping)
    val_tree, _ = build_tree_dataset(split_bundle.human_val_base, methodology_mapping=methodology_mapping)
    test_tree, _ = build_tree_dataset(split_bundle.human_test_base, methodology_mapping=methodology_mapping)

    train_tree[CADT_RELIABILITY_COL] = 1.0

    cadt_mask = (train_tree["has_human_rating"] == 0) & (train_tree["has_cadt_predicted"] == 1)
    if cadt_mask.any():
        reliability_audit = compute_cadt_reliability_audit(train_tree.loc[cadt_mask])
        for column in reliability_audit:
            train_tree.loc[cadt_mask, column] = reliability_audit[column].to_numpy()
    human_mask = train_tree["has_human_rating"].eq(1)
    train_tree, class_weight_map = apply_explicit_sample_weights(train_tree, human_mask=human_mask, cadt_mask=cadt_mask,
        config=legacy_compatible_weight_config(global_cadt_influence=cadt_weight, domain_factor_floor=domain_weight_floor))

    val_tree["sample_weight"] = 1.0
    test_tree["sample_weight"] = 1.0

    summary = {
        "policy": {
            "cadt_in_training_only": True,
            "human_only_validation": True,
            "human_only_test": True,
        },
        "counts": {
            "human_train_rows": int(len(human_train_tree)),
            "cadt_train_rows": int(cadt_mask.sum()),
            "cadt_available_after_domain_filter": int(cadt_rows_after_domain_filter),
            "cadt_rows_after_domain_filter": int(cadt_rows_after_domain_filter),
            "cadt_rows_after_max_rows": int(cadt_rows_after_max_rows),
            "cadt_rows_after_participation": int(cadt_rows_after_participation),
            "total_train_rows": int(len(train_tree)),
            "human_val_rows": int(len(val_tree)),
            "human_test_rows": int(len(test_tree)),
        },
        "weighting": {
            "min_domain_score": float(min_domain_score),
            "cadt_weight": float(cadt_weight),
            "domain_weight_floor": float(domain_weight_floor),
            "max_cadt_rows": int(max_cadt_rows or 0),
            "cadt_class_balance": bool(cadt_class_balance),
            "cadt_participation_rate": float(np.clip(cadt_participation_rate, 0.0, 1.0)),
            "cadt_sample_seed": int(cadt_sample_seed),
        },
        CADT_RELIABILITY_COL: summarize_numeric(train_tree.loc[cadt_mask, CADT_RELIABILITY_COL]),
    }
    return {
        "train": train_tree,
        "val": val_tree,
        "test": test_tree,
        "methodology_mapping": methodology_mapping,
        "summary": summary,
    }


def sample_cadt_training_rows(
    cadt_only: pd.DataFrame,
    max_rows: int,
    class_balance: bool,
    seed: int = RANDOM_STATE,
) -> pd.DataFrame:
    """Select a high-quality CADT subset for CADT-lite training.

    Rows are ranked by domain overlap first. If ``class_balance`` is enabled,
    the selector tries to keep a balanced tier mix before filling any leftover
    capacity with the best remaining rows.
    """
    if max_rows <= 0 or len(cadt_only) <= max_rows:
        return cadt_only.reset_index(drop=True)

    ranked = cadt_only.sort_values(["domain_score", DISPLAY_TARGET], ascending=[False, True]).copy()
    if not class_balance:
        return ranked.head(max_rows).reset_index(drop=True)

    rng = np.random.default_rng(seed)
    selected_indices: list[int] = []
    per_class_quota = max(1, max_rows // 3)

    for tier in sorted(ranked[DISPLAY_TARGET].dropna().astype(int).unique().tolist()):
        tier_rows = ranked[ranked[DISPLAY_TARGET].astype(int) == int(tier)]
        selected_indices.extend(tier_rows.head(per_class_quota).index.tolist())

    selected_indices = list(dict.fromkeys(selected_indices))
    if len(selected_indices) < max_rows:
        remaining = ranked[~ranked.index.isin(selected_indices)]
        selected_indices.extend(remaining.head(max_rows - len(selected_indices)).index.tolist())

    selected = ranked.loc[selected_indices[:max_rows]].copy()
    selected = selected.sample(frac=1.0, random_state=int(rng.integers(0, 2**31 - 1))).reset_index(drop=True)
    return selected


def build_agency_training_frame(train_frame: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    records: list[dict[str, Any]] = []
    for row in train_frame.to_dict(orient="records"):
        if int(row.get("has_human_rating", 0)) == 1:
            agencies = human_sources_from_value(row.get("human_agencies", ""))
        else:
            agencies = ["cadt"] if int(row.get("has_cadt_predicted", 0)) == 1 else []
        if not agencies:
            continue
        per_agency_weight = float(row.get("sample_weight", 1.0)) / max(len(agencies), 1)
        for agency_name in agencies:
            agency_row = dict(row)
            agency_row["agency_name"] = agency_name
            agency_row["sample_weight"] = per_agency_weight
            records.append(agency_row)

    agency_train = pd.DataFrame.from_records(records)
    if agency_train.empty:
        raise ValueError("Agency-mode training frame is empty after expanding agencies.")
    agency_train = agency_train.reset_index(drop=True)
    agency_train.insert(0, "agency_record_id", range(len(agency_train)))
    manifest = agency_train[
        ["agency_record_id", "project_group_id", "project_key_primary", "agency_name", LABEL_COL, TARGET_COL, "label_source_type"]
    ].copy()
    manifest["split"] = "train"
    return agency_train, manifest


def load_agency_specific_holdout_frames(
    holdout_files: dict[str, dict[str, Path]] | None = None,
) -> dict[str, dict[str, pd.DataFrame]]:
    files = holdout_files or DEFAULT_AGENCY_SPECIFIC_HOLDOUT_FILES
    loaded: dict[str, dict[str, pd.DataFrame]] = {}
    for agency, split_paths in files.items():
        loaded[agency] = {}
        for split_name, split_path in split_paths.items():
            if not split_path.exists():
                raise FileNotFoundError(
                    f"Missing agency-specific CADT holdout file {split_path}. "
                    "Rebuild the Full_process agency-specific holdouts first."
                )
            loaded[agency][split_name] = pd.read_csv(split_path, low_memory=False)
    return loaded


def _prepare_agency_specific_branch_projects(
    agency: str,
    branch_frames: dict[str, pd.DataFrame],
    min_domain_score: float,
    max_cadt_rows: int | None,
    cadt_class_balance: bool,
    cadt_participation_rate: float,
    cadt_sample_seed: int,
) -> dict[str, Any]:
    human_train_project = branch_frames["human_train"].copy().reset_index(drop=True)
    human_val_project = branch_frames["human_validation"].copy().reset_index(drop=True)
    human_test_project = branch_frames["human_test"].copy().reset_index(drop=True)
    augmented_train_project = branch_frames["augmented_train"].copy().reset_index(drop=True)

    cadt_only = augmented_train_project[
        (augmented_train_project["has_human_rating"] == 0)
        & (augmented_train_project["has_cadt_predicted"] == 1)
    ].copy()
    cadt_only = cadt_only.reset_index(drop=True)
    domain_audit = build_domain_similarity_audit(human_train_project, cadt_only).reset_index(drop=True)
    cadt_domain_scores_full = domain_audit["domain_score"].to_numpy(dtype=float)
    keep_mask = cadt_domain_scores_full >= float(min_domain_score)
    cadt_only = cadt_only.loc[keep_mask].copy().reset_index(drop=True)
    retained_domain_audit = domain_audit.loc[keep_mask].reset_index(drop=True)

    cadt_rows_after_domain_filter = 0
    cadt_rows_after_max_rows = 0
    cadt_rows_after_participation = 0
    if len(cadt_only) > 0:
        for column in retained_domain_audit:
            cadt_only[column] = retained_domain_audit[column].to_numpy()
        cadt_rows_after_domain_filter = int(len(cadt_only))
        max_rows = int(max_cadt_rows or 0)
        if max_rows > 0 and len(cadt_only) > max_rows:
            cadt_only = sample_cadt_training_rows(
                cadt_only,
                max_rows=max_rows,
                class_balance=bool(cadt_class_balance),
                seed=int(cadt_sample_seed),
            )
        cadt_rows_after_max_rows = int(len(cadt_only))
        cadt_only = apply_cadt_participation_rate(
            cadt_only,
            rate=float(cadt_participation_rate),
            seed=int(cadt_sample_seed),
        )
        cadt_rows_after_participation = int(len(cadt_only))

    branch_train_project = pd.concat([human_train_project, cadt_only], ignore_index=True)
    for frame in [branch_train_project, human_val_project, human_test_project]:
        frame[OWNER_AGENCY_COL] = agency

    return {
        "train_project": branch_train_project,
        "val_project": human_val_project,
        "test_project": human_test_project,
        "summary": {
            "human_train_rows": int(len(human_train_project)),
            "cadt_available_after_domain_filter": int(cadt_rows_after_domain_filter),
            "cadt_rows_after_domain_filter": int(cadt_rows_after_domain_filter),
            "cadt_rows_after_max_rows": int(cadt_rows_after_max_rows),
            "cadt_rows_after_participation": int(cadt_rows_after_participation),
            "total_train_rows": int(len(branch_train_project)),
            "human_val_rows": int(len(human_val_project)),
            "human_test_rows": int(len(human_test_project)),
        },
    }


def _apply_agency_specific_weights(
    train_tree: pd.DataFrame,
    agencies: list[str],
    cadt_weight: float,
    domain_weight_floor: float,
) -> dict[str, dict[str, float | None]]:
    train_tree[CADT_RELIABILITY_COL] = 1.0
    reliability_summary: dict[str, dict[str, float | None]] = {}

    for agency in agencies:
        branch_mask = train_tree[OWNER_AGENCY_COL].astype(str).str.lower() == agency
        human_mask = branch_mask & (train_tree["has_human_rating"] == 1)
        cadt_mask = branch_mask & (train_tree["has_human_rating"] == 0) & (train_tree["has_cadt_predicted"] == 1)

        human_y = train_tree.loc[human_mask, TARGET_COL].astype(int)
        if human_y.empty:
            raise ValueError(f"Agency-specific CADT branch {agency!r} has no human training rows.")

        if not cadt_mask.any():
            weighted, _ = apply_explicit_sample_weights(train_tree.loc[branch_mask].copy(),
                human_mask=pd.Series(True, index=train_tree.index[branch_mask]),
                cadt_mask=pd.Series(False, index=train_tree.index[branch_mask]),
                config=legacy_compatible_weight_config(global_cadt_influence=cadt_weight, domain_factor_floor=domain_weight_floor))
            for column in weighted: train_tree.loc[branch_mask, column] = weighted[column].to_numpy()
            reliability_summary[agency] = {"min": None, "mean": None, "max": None}
            continue

        reliability_audit = compute_cadt_reliability_audit(train_tree.loc[cadt_mask])
        for column in reliability_audit:
            train_tree.loc[cadt_mask, column] = reliability_audit[column].to_numpy()
        reliability_scores = reliability_audit[CADT_RELIABILITY_COL]

        branch = train_tree.loc[branch_mask].copy()
        weighted, _ = apply_explicit_sample_weights(branch,
            human_mask=branch["has_human_rating"].eq(1),
            cadt_mask=branch["has_human_rating"].eq(0) & branch["has_cadt_predicted"].eq(1),
            config=legacy_compatible_weight_config(global_cadt_influence=cadt_weight, domain_factor_floor=domain_weight_floor))
        for column in weighted: train_tree.loc[branch_mask, column] = weighted[column].to_numpy()
        reliability_summary[agency] = summarize_numeric(reliability_scores)

    return reliability_summary


def prepare_agency_specific_cadt_frames(
    holdout_files: dict[str, dict[str, Path]] | None = None,
    min_domain_score: float = BEST_MIN_DOMAIN_SCORE,
    cadt_weight: float = BEST_CADT_WEIGHT,
    domain_weight_floor: float = BEST_DOMAIN_WEIGHT_FLOOR,
    max_cadt_rows: int | None = BEST_MAX_CADT_ROWS,
    cadt_class_balance: bool = BEST_CADT_CLASS_BALANCE,
    cadt_participation_rate: float = BEST_CADT_PARTICIPATION_RATE,
    cadt_sample_seed: int = RANDOM_STATE,
) -> dict[str, pd.DataFrame | dict[str, Any]]:
    branch_frames = load_agency_specific_holdout_frames(holdout_files=holdout_files)
    agencies = sorted(branch_frames)
    prepared_branches: dict[str, dict[str, Any]] = {}
    combined_train_projects: list[pd.DataFrame] = []
    combined_val_projects: list[pd.DataFrame] = []
    combined_test_projects: list[pd.DataFrame] = []

    for agency in agencies:
        prepared = _prepare_agency_specific_branch_projects(
            agency=agency,
            branch_frames=branch_frames[agency],
            min_domain_score=min_domain_score,
            max_cadt_rows=max_cadt_rows,
            cadt_class_balance=bool(cadt_class_balance),
            cadt_participation_rate=float(cadt_participation_rate),
            cadt_sample_seed=int(cadt_sample_seed),
        )
        prepared_branches[agency] = prepared
        combined_train_projects.append(prepared["train_project"])
        combined_val_projects.append(prepared["val_project"])
        combined_test_projects.append(prepared["test_project"])

    combined_train_project = pd.concat(combined_train_projects, ignore_index=True)
    combined_val_project = pd.concat(combined_val_projects, ignore_index=True)
    combined_test_project = pd.concat(combined_test_projects, ignore_index=True)

    train_tree, methodology_mapping = build_tree_dataset(combined_train_project, methodology_mapping=None)
    val_tree, _ = build_tree_dataset(combined_val_project, methodology_mapping=methodology_mapping)
    test_tree, _ = build_tree_dataset(combined_test_project, methodology_mapping=methodology_mapping)

    reliability_summary = _apply_agency_specific_weights(
        train_tree=train_tree,
        agencies=agencies,
        cadt_weight=float(cadt_weight),
        domain_weight_floor=float(domain_weight_floor),
    )
    val_tree["sample_weight"] = 1.0
    test_tree["sample_weight"] = 1.0

    branch_counts = {
        agency: prepared_branches[agency]["summary"]
        | {CADT_RELIABILITY_COL: reliability_summary.get(agency, {"min": None, "mean": None, "max": None})}
        for agency in agencies
    }
    total_cadt_rows = int(((train_tree["has_human_rating"] == 0) & (train_tree["has_cadt_predicted"] == 1)).sum())
    summary = {
        "mode": "agency-specific-cadt-v1",
        "policy": {
            "cadt_in_training_only": True,
            "human_only_validation": True,
            "human_only_test": True,
            "dedicated_cadt_client": False,
        },
        "agencies": branch_counts,
        "counts": {
            "human_train_rows": int((train_tree["has_human_rating"] == 1).sum()),
            "cadt_train_rows": total_cadt_rows,
            "total_train_rows": int(len(train_tree)),
            "human_val_rows": int(len(val_tree)),
            "human_test_rows": int(len(test_tree)),
        },
        "weighting": {
            "min_domain_score": float(min_domain_score),
            "cadt_weight": float(cadt_weight),
            "domain_weight_floor": float(domain_weight_floor),
            "max_cadt_rows": int(max_cadt_rows or 0),
            "cadt_class_balance": bool(cadt_class_balance),
            "cadt_participation_rate": float(np.clip(cadt_participation_rate, 0.0, 1.0)),
            "cadt_sample_seed": int(cadt_sample_seed),
        },
        CADT_RELIABILITY_COL: summarize_numeric(train_tree.loc[train_tree["has_human_rating"] == 0, CADT_RELIABILITY_COL]),
    }
    return {
        "train": train_tree,
        "val": val_tree,
        "test": test_tree,
        "methodology_mapping": methodology_mapping,
        "summary": summary,
    }


def build_agency_specific_training_frame(train_frame: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    if OWNER_AGENCY_COL not in train_frame.columns:
        raise ValueError("Agency-specific training frame requires owner_agency column.")
    agency_train = train_frame.copy().reset_index(drop=True)
    agency_train["agency_name"] = agency_train[OWNER_AGENCY_COL].fillna(MISSING_TOKEN).astype(str).str.lower()
    invalid = sorted(set(agency_train["agency_name"]) - HUMAN_SOURCES)
    if invalid:
        raise ValueError(f"Unexpected owner agencies in agency-specific training frame: {invalid}")
    agency_train.insert(0, "agency_record_id", range(len(agency_train)))
    manifest = agency_train[
        ["agency_record_id", "project_group_id", "project_key_primary", "agency_name", LABEL_COL, TARGET_COL, "label_source_type"]
    ].copy()
    manifest["split"] = "train"
    return agency_train, manifest


def build_agency_node_allocation_summary(
    agency_train: pd.DataFrame,
    nodes_per_agency: int,
    seed: int = RANDOM_STATE,
) -> pd.DataFrame:
    if nodes_per_agency <= 0:
        raise ValueError("nodes_per_agency must be >= 1.")
    required_cols = {"agency_record_id", "agency_name", "has_human_rating", "has_cadt_predicted"}
    missing = sorted(required_cols - set(agency_train.columns))
    if missing:
        raise ValueError(f"Agency node allocation summary requires columns: {missing}")

    rows: list[dict[str, Any]] = []
    global_node_id = 0
    for agency in sorted(agency_train["agency_name"].dropna().astype(str).str.lower().unique().tolist()):
        agency_rows = agency_train[agency_train["agency_name"].astype(str).str.lower() == agency].copy()
        agency_rows = agency_rows.sample(frac=1.0, random_state=int(seed)).reset_index(drop=True)
        record_ids = agency_rows["agency_record_id"].to_numpy(dtype=int)
        chunks = [np.asarray(chunk, dtype=int) for chunk in np.array_split(record_ids, nodes_per_agency)]
        for agency_node_id, chunk in enumerate(chunks, start=1):
            chunk_rows = agency_rows[agency_rows["agency_record_id"].isin(chunk)].copy()
            human_rows = int((chunk_rows["has_human_rating"] == 1).sum())
            cadt_rows = int(((chunk_rows["has_human_rating"] == 0) & (chunk_rows["has_cadt_predicted"] == 1)).sum())
            total_rows = int(len(chunk_rows))
            rows.append(
                {
                    "agency": agency,
                    "node_id": int(agency_node_id),
                    "global_node_id": int(global_node_id),
                    "human_rows": human_rows,
                    "cadt_rows": cadt_rows,
                    "total_rows": total_rows,
                }
            )
            global_node_id += 1
    return pd.DataFrame(rows)


def feature_drop_columns(extra: list[str] | None = None) -> list[str]:
    cols = [
        DISPLAY_TARGET,
        TARGET_COL,
        LABEL_COL,
        "final_rating",
        "project_group_id",
        "project_key_primary",
        "label_source_type",
        "has_human_rating",
        "has_cadt_predicted",
        "source_group",
        "sample_weight",
        "domain_score",
        CADT_RELIABILITY_COL,
        "human_agencies",
        "agency_name",
        "agency_record_id",
        OWNER_AGENCY_COL,
        "final_source_agencies",
        "num_agencies",
        "num_ratings",
        "num_agencies_missing",
        "num_ratings_missing",
        "ratings_per_agency",
    ]
    if extra:
        cols.extend(extra)
    return cols


def fit_and_save_artifacts(train_df: pd.DataFrame, data_dir: Path, preproc_name: str, mapping_name: str) -> None:
    preproc = fit_human_training_preprocessor(train_df, split_role="human_training")
    assert_preprocessor_safe(preproc)
    save_preprocessor(preproc, data_dir / preproc_name)
    save_label_mapping(data_dir / mapping_name)


def write_frame(df: pd.DataFrame, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(path, index=False)


def build_cadt_source_report(summary: dict[str, Any], output_path: Path) -> None:
    output_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
