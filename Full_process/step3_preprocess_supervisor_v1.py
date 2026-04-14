from __future__ import annotations

import argparse
import json
import re
import unicodedata
from pathlib import Path

import numpy as np
import pandas as pd


DEFAULT_INPUT = Path("step2_project_level_final.csv")
DEFAULT_SUFFIX = "_supervisor_v1"
MISSING_TOKEN = "missing"
UNKNOWN_TOKEN = "__UNKNOWN__"
UNKNOWN_ORDINAL = -1
DROPPED_FEATURES = [
    "credits_amount_hint",
    "credits_amount_hint_log1p",
    "credits_per_agency",
    "credits_per_rating",
    "proponent",
]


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


def make_versioned_name(base_name: str, suffix: str) -> str:
    path = Path(base_name)
    return f"{path.stem}{suffix}{path.suffix}"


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


def normalize_agencies(value: object) -> str:
    tokens = [normalize_text(token) for token in json_or_scalar_tokens(value)]
    tokens = [token for token in tokens if token]
    if not tokens:
        return MISSING_TOKEN
    return ";".join(sorted(set(tokens)))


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


def encode_methodology(
    methodology: pd.Series,
    mapping: dict[str, int],
    unknown_value: int = UNKNOWN_ORDINAL,
) -> pd.Series:
    series = methodology.fillna(MISSING_TOKEN).astype(str)
    return series.map(mapping).fillna(unknown_value).astype(int)


def add_frequency_code_features(
    df: pd.DataFrame,
    source_col: str,
    prefix: str,
) -> tuple[pd.DataFrame, dict[str, int]]:
    series = df[source_col].fillna(MISSING_TOKEN).astype(str)
    missing_flag = (series == MISSING_TOKEN).astype(int)
    mapping_values = sorted(value for value in series.unique().tolist() if value != MISSING_TOKEN)
    mapping = {value: idx for idx, value in enumerate(mapping_values, start=1)}
    freq_map = series.value_counts(normalize=True).to_dict()

    features = pd.DataFrame(
        {
            f"{prefix}_code": series.map(mapping).fillna(0).astype(int),
            f"{prefix}_freq": series.map(freq_map).fillna(0.0).astype(float),
            f"{prefix}_missing": missing_flag.astype(int),
        }
    )
    return features, mapping


def build_model_ready(df: pd.DataFrame) -> tuple[pd.DataFrame, dict[str, int]]:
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
    model_ready["final_tier"] = pd.to_numeric(df["final_tier"], errors="coerce")
    model_ready = model_ready.dropna(subset=["final_tier"]).reset_index(drop=True)
    model_ready["final_tier"] = model_ready["final_tier"].astype(int)
    model_ready["y_encoded"] = model_ready["final_tier"] - 1

    methodology_mapping = build_methodology_mapping(model_ready["methodology"])
    model_ready["methodology_ordinal"] = encode_methodology(model_ready["methodology"], methodology_mapping)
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
    tree["final_tier"] = model_ready["final_tier"].astype(int)
    tree["y_encoded"] = model_ready["y_encoded"].astype(int)
    return tree


def build_linear_features(model_ready: pd.DataFrame) -> tuple[pd.DataFrame, dict[str, dict[str, int]]]:
    feature_frames: list[pd.DataFrame] = []
    codebooks: dict[str, dict[str, int]] = {}

    for column in [
        ("registry_name", "registry_name"),
        ("country", "country"),
        ("project_type", "project_type"),
        ("project_subtype", "project_subtype"),
        ("status", "status"),
        ("final_source_agencies", "final_source_agencies"),
    ]:
        frame, mapping = add_frequency_code_features(model_ready, column[0], column[1])
        feature_frames.append(frame)
        codebooks[column[0]] = mapping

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

    numeric_features = pd.DataFrame(
        {
            "methodology_ordinal": model_ready["methodology_ordinal"].astype(int),
            "methodology_missing": (model_ready["methodology"] == MISSING_TOKEN).astype(int),
            "start_year": start_year,
            "start_month": start_month,
            "start_quarter": start_quarter,
            "start_dayofyear": start_dayofyear,
            "start_date_missing": start_date_missing,
            "num_agencies": num_agencies_filled,
            "num_ratings": num_ratings_filled,
            "num_agencies_missing": num_agencies_missing,
            "num_ratings_missing": num_ratings_missing,
            "ratings_per_agency": np.where(num_agencies_filled > 0, num_ratings_filled / num_agencies_filled, 0.0),
            "project_type_equals_subtype": (
                (model_ready["project_type"] != MISSING_TOKEN)
                & (model_ready["project_type"] == model_ready["project_subtype"])
            ).astype(int),
            "final_tier": model_ready["final_tier"].astype(int),
            "y_encoded": model_ready["y_encoded"].astype(int),
        }
    )

    feature_frames.append(numeric_features)
    linear = pd.concat(feature_frames, axis=1)
    return linear, codebooks


def write_outputs(
    model_ready: pd.DataFrame,
    tree_features: pd.DataFrame,
    linear_features: pd.DataFrame,
    methodology_mapping: dict[str, int],
    codebooks: dict[str, dict[str, int]],
    input_file: Path,
    suffix: str,
) -> dict[str, str]:
    outputs = {
        "model_ready": make_versioned_name("step3_model_ready.csv", suffix),
        "tree_features": make_versioned_name("step3_features_tree.csv", suffix),
        "linear_features": make_versioned_name("step3_features_linear_nn.csv", suffix),
        "methodology_mapping": make_versioned_name("step3_methodology_ordinal_mapping.csv", suffix),
        "category_codebooks": make_versioned_name("step3_category_codebooks.json", suffix),
        "summary": make_versioned_name("step3_preprocessing_summary.json", suffix),
    }

    model_ready.to_csv(outputs["model_ready"], index=False)
    tree_features.to_csv(outputs["tree_features"], index=False)
    linear_features.to_csv(outputs["linear_features"], index=False)

    methodology_df = pd.DataFrame(
        [(UNKNOWN_TOKEN, UNKNOWN_ORDINAL)] + sorted(methodology_mapping.items(), key=lambda item: item[1]),
        columns=["methodology", "methodology_ordinal"],
    )
    methodology_df.to_csv(outputs["methodology_mapping"], index=False)

    with open(outputs["category_codebooks"], "w", encoding="utf-8") as handle:
        json.dump(codebooks, handle, indent=2, sort_keys=True)

    summary = {
        "input_file": str(input_file),
        "rows_model_ready": int(len(model_ready)),
        "rows_tree_features": int(len(tree_features)),
        "rows_linear_features": int(len(linear_features)),
        "methodology_cardinality_excluding_missing": int(
            sum(1 for key in methodology_mapping if key != MISSING_TOKEN)
        ),
        "dropped_features": DROPPED_FEATURES,
        "imputation": {
            "enabled": False,
            "strategy": "none",
            "reason": "credits-based feature family removed in supervisor_v1 preprocessing",
        },
        "methodology_encoding": {
            "type": "ordinal",
            "mapping_file": outputs["methodology_mapping"],
            "missing_token": MISSING_TOKEN,
            "missing_value": methodology_mapping[MISSING_TOKEN],
            "unknown_token": UNKNOWN_TOKEN,
            "unknown_value": UNKNOWN_ORDINAL,
        },
        "target_encoding": {"final_tier_values": [1, 2, 3], "y_encoded_values": [0, 1, 2]},
        "outputs": outputs,
    }
    with open(outputs["summary"], "w", encoding="utf-8") as handle:
        json.dump(summary, handle, indent=2, sort_keys=True)

    return outputs


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Build supervisor-compliant Step 3 preprocessing outputs from "
            "step2_project_level_final.csv without credits-based features or KNN imputation."
        ),
    )
    parser.add_argument(
        "--input",
        type=Path,
        default=DEFAULT_INPUT,
        help="Input Step 2 project-level CSV.",
    )
    parser.add_argument(
        "--suffix",
        default=DEFAULT_SUFFIX,
        help="Version suffix appended to new output filenames.",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    source_path = args.input
    if not source_path.exists():
        raise FileNotFoundError(f"Input file not found: {source_path}")

    source_df = pd.read_csv(source_path)
    model_ready, methodology_mapping = build_model_ready(source_df)
    tree_features = build_tree_features(model_ready)
    linear_features, codebooks = build_linear_features(model_ready)
    codebooks["methodology"] = methodology_mapping
    outputs = write_outputs(
        model_ready=model_ready,
        tree_features=tree_features,
        linear_features=linear_features,
        methodology_mapping=methodology_mapping,
        codebooks=codebooks,
        input_file=source_path,
        suffix=args.suffix,
    )

    print(f"Input rows: {len(source_df):,}")
    print(f"Model-ready rows: {len(model_ready):,}")
    for label, path in outputs.items():
        print(f"{label}: {path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
