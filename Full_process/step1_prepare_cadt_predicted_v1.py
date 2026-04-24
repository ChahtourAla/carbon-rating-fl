from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

from cadt_pipeline_utils import (
    MISSING_TOKEN,
    build_project_key,
    normalize_ascii,
    normalize_country_to_iso3,
    normalize_registry_display,
)


DEFAULT_INPUT = Path("cadt_project_predictions.csv")
DEFAULT_OUTPUT = Path("cadt_step1_schema_predicted_v1.csv")

TIER_MAP = {"tier 1": 1, "tier 2": 2, "tier 3": 3}


def pick_first_nonempty(*values: object) -> str:
    for value in values:
        text = normalize_ascii(value).strip()
        if text:
            return text
    return ""


def pick_date_like(row: pd.Series) -> str:
    for field in ["validationDate", "projectStatusDate"]:
        value = normalize_ascii(row.get(field, "")).strip()
        if value:
            return value
    return ""


def build_step1_frame(df: pd.DataFrame) -> pd.DataFrame:
    registry_name = [
        normalize_registry_display(pick_first_nonempty(origin, current))
        for origin, current in zip(df["registryOfOrigin"], df["currentRegistry"], strict=False)
    ]
    registry_project_id = [
        pick_first_nonempty(origin_id, project_id)
        for origin_id, project_id in zip(df["originProjectId"], df["projectId"], strict=False)
    ]

    step1 = pd.DataFrame(
        {
            "project_key": [build_project_key(reg, pid) for reg, pid in zip(registry_name, registry_project_id, strict=False)],
            "agency": "cadt_predicted",
            "project_name": df["projectName"].map(normalize_ascii).str.strip(),
            "registry_name": registry_name,
            "registry_project_id": registry_project_id,
            "country": df["country_raw"].map(normalize_country_to_iso3),
            "project_type": df["sector"].map(normalize_ascii).str.strip(),
            "project_subtype": df["projectType"].map(normalize_ascii).str.strip(),
            "status": df["projectStatus"].map(normalize_ascii).str.strip(),
            "start_date_like": df.apply(pick_date_like, axis=1),
            "target_tier": df["model_predicted_tier"].map(lambda x: TIER_MAP.get(normalize_ascii(x).lower(), pd.NA)),
            "source_tier_raw": df["model_predicted_tier"].map(normalize_ascii).str.strip(),
            "methodology": df["methodology"].map(normalize_ascii).str.strip(),
            "proponent": df["projectDeveloper"].map(normalize_ascii).str.strip(),
            "credits_amount_hint": pd.to_numeric(df["credits_amount_hint_raw"], errors="coerce"),
            "label_source_type": "model_predicted",
            "raw_registry_name": df["registryOfOrigin"].fillna(df["currentRegistry"]).map(normalize_ascii).str.strip(),
            "raw_country": df["country_raw"].map(normalize_ascii).str.strip(),
        }
    )

    for column in ["project_type", "project_subtype", "status", "methodology", "proponent"]:
        step1[column] = step1[column].replace("", MISSING_TOKEN)

    step1 = step1.dropna(subset=["target_tier"]).copy()
    step1["target_tier"] = step1["target_tier"].astype(int)
    step1["project_name"] = step1["project_name"].replace("", MISSING_TOKEN)
    step1["country"] = step1["country"].replace("", MISSING_TOKEN)
    return step1


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Convert CADT predicted projects into the common Step 1 schema.")
    parser.add_argument("--input", type=Path, default=DEFAULT_INPUT, help="Path to the raw CADT prediction CSV.")
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT, help="Output CSV path.")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    if not args.input.exists():
        raise FileNotFoundError(f"CADT input file not found: {args.input}")

    source_df = pd.read_csv(args.input, low_memory=False)
    step1_df = build_step1_frame(source_df)
    step1_df.to_csv(args.output, index=False)

    print(f"Input rows: {len(source_df):,}")
    print(f"Step 1 CADT rows: {len(step1_df):,}")
    print(f"Output: {args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
