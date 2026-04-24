from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from cadt_pipeline_utils import build_project_key, normalize_ascii, normalize_country_to_iso3


RAW_CALYX = Path("calyx_projects.csv")
RAW_BEZERO = Path("bezero_projects.csv")
RAW_SYLVERA = Path("sylvera_projects.csv")

OUT_CALYX = Path("calyx_step1_schema_recommended.csv")
OUT_BEZERO = Path("bezero_step1_schema_recommended.csv")
OUT_SYLVERA = Path("sylvera_step1_schema_recommended.csv")


CALYX_TIER_MAP = {"tier 1": 1, "tier 2": 2, "tier 3": 3}
LETTER_TIER_MAP = {
    "AAA": 1,
    "AA": 1,
    "A": 1,
    "BBB": 2,
    "BB": 2,
    "B": 2,
    "C": 3,
    "D": 3,
}


def build_step1_columns(
    *,
    project_key: pd.Series,
    agency: str,
    project_name: pd.Series,
    registry_name: pd.Series,
    registry_project_id: pd.Series,
    country: pd.Series,
    country_raw: pd.Series,
    project_type: pd.Series,
    project_subtype: pd.Series,
    status: pd.Series,
    start_date_like: pd.Series,
    target_tier: pd.Series,
    source_tier_raw: pd.Series,
    methodology: pd.Series,
    proponent: pd.Series,
    credits_amount_hint: pd.Series,
) -> pd.DataFrame:
    frame = pd.DataFrame(
        {
            "project_key": project_key,
            "agency": agency,
            "project_name": project_name,
            "registry_name": registry_name,
            "registry_project_id": registry_project_id,
            "country": country,
            "country_raw": country_raw,
            "project_type": project_type,
            "project_subtype": project_subtype,
            "status": status,
            "start_date_like": start_date_like,
            "target_tier": target_tier,
            "source_tier_raw": source_tier_raw,
            "methodology": methodology,
            "proponent": proponent,
            "credits_amount_hint": credits_amount_hint,
        }
    )
    frame = frame.dropna(subset=["target_tier"]).copy()
    frame["target_tier"] = pd.to_numeric(frame["target_tier"], errors="coerce").astype(int)
    return frame


def prepare_calyx(df: pd.DataFrame) -> pd.DataFrame:
    registry_name = df["registry_name"].map(normalize_ascii).str.strip()
    registry_project_id = df["registry_project_id"].map(normalize_ascii).str.strip()
    project_key = pd.Series(
        [build_project_key(reg, pid) for reg, pid in zip(registry_name, registry_project_id, strict=False)]
    )
    target_tier = df["ghg_rating"].map(lambda value: CALYX_TIER_MAP.get(normalize_ascii(value).lower().strip()))

    return build_step1_columns(
        project_key=project_key,
        agency="calyx",
        project_name=df["project_name"].map(normalize_ascii).str.strip(),
        registry_name=registry_name,
        registry_project_id=registry_project_id,
        country=df["country_display"].fillna(df["country"]).map(normalize_country_to_iso3),
        country_raw=df["country_display"].fillna(df["country"]).map(normalize_ascii).str.strip(),
        project_type=df["project_type"].map(normalize_ascii).str.strip(),
        project_subtype=df["project_type_display"].map(normalize_ascii).str.strip(),
        status=df["project_workflow_state"].map(normalize_ascii).str.strip(),
        start_date_like=df["first_live_date"].fillna(df["ghg_rating_updated_date"]).map(normalize_ascii).str.strip(),
        target_tier=target_tier,
        source_tier_raw=df["ghg_rating"].map(normalize_ascii).str.strip(),
        methodology=df["methodology"].map(normalize_ascii).str.strip(),
        proponent=df["proponent_name"].map(normalize_ascii).str.strip(),
        credits_amount_hint=pd.Series(np.nan, index=df.index, dtype="float64"),
    )


def prepare_bezero(df: pd.DataFrame) -> pd.DataFrame:
    registry_name = df["accreditorName"].map(normalize_ascii).str.strip()
    registry_project_id = df["registry_id"].fillna(df["id"]).map(normalize_ascii).str.strip()
    project_key = pd.Series(
        [build_project_key(reg, pid) for reg, pid in zip(registry_name, registry_project_id, strict=False)]
    )

    return build_step1_columns(
        project_key=project_key,
        agency="bezero",
        project_name=df["name"].map(normalize_ascii).str.strip(),
        registry_name=registry_name,
        registry_project_id=registry_project_id,
        country=df["countryIso"].map(normalize_country_to_iso3),
        country_raw=df["countryIso"].map(normalize_ascii).str.strip(),
        project_type=df["creditType"].map(normalize_ascii).str.strip(),
        project_subtype=df["sector"].map(normalize_ascii).str.strip(),
        status=df["rating_status"].map(normalize_ascii).str.strip(),
        start_date_like=df["start_date"].fillna(df["startDate"]).map(normalize_ascii).str.strip(),
        target_tier=df["rating_headline"].map(lambda value: LETTER_TIER_MAP.get(normalize_ascii(value).upper().strip())),
        source_tier_raw=df["rating_headline"].map(normalize_ascii).str.strip(),
        methodology=pd.Series(pd.NA, index=df.index, dtype="object"),
        proponent=pd.Series(pd.NA, index=df.index, dtype="object"),
        credits_amount_hint=pd.to_numeric(df["credits_remaining"], errors="coerce"),
    )


def normalize_sylvera_country(country_value: object, country_iso2_value: object) -> str:
    iso2 = normalize_ascii(country_iso2_value).strip().upper()
    if len(iso2) == 2:
        return iso2
    return normalize_country_to_iso3(country_value)


def select_sylvera_tier(df: pd.DataFrame) -> pd.Series:
    direct = df["latest_rating_score"].map(normalize_ascii).str.upper().str.strip()
    ranged = df["latest_rating_range_min"].map(normalize_ascii).str.upper().str.strip()
    selected = direct.where(direct != "", ranged)
    return selected.map(LETTER_TIER_MAP)


def prepare_sylvera(df: pd.DataFrame) -> pd.DataFrame:
    registry_name = df["registry_name"].map(normalize_ascii).str.strip()
    registry_project_id = df["registry_project_id"].map(normalize_ascii).str.strip()
    project_key = pd.Series(
        [build_project_key(reg, pid) for reg, pid in zip(registry_name, registry_project_id, strict=False)]
    )
    country = pd.Series(
        [
            normalize_sylvera_country(country_value, iso2_value)
            for country_value, iso2_value in zip(df["country"], df["country_iso2"], strict=False)
        ]
    )

    return build_step1_columns(
        project_key=project_key,
        agency="sylvera",
        project_name=df["name"].map(normalize_ascii).str.strip(),
        registry_name=registry_name,
        registry_project_id=registry_project_id,
        country=country,
        country_raw=df["country"].map(normalize_ascii).str.strip(),
        project_type=df["project_type"].map(normalize_ascii).str.strip(),
        project_subtype=df["project_type_short"].map(normalize_ascii).str.strip(),
        status=df["status"].map(normalize_ascii).str.strip(),
        start_date_like=df["latest_assessment_date"].map(normalize_ascii).str.strip(),
        target_tier=select_sylvera_tier(df),
        source_tier_raw=df["latest_rating_score"].map(normalize_ascii).str.strip().replace("", pd.NA),
        methodology=df["methodologies_json"].map(normalize_ascii).str.strip(),
        proponent=df["proponents_json"].map(normalize_ascii).str.strip(),
        credits_amount_hint=pd.to_numeric(df["estimated_credits_supply"], errors="coerce"),
    )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Build the common Step 1 schema for Calyx, BeZero, and Sylvera.")
    parser.add_argument("--calyx-input", type=Path, default=RAW_CALYX)
    parser.add_argument("--bezero-input", type=Path, default=RAW_BEZERO)
    parser.add_argument("--sylvera-input", type=Path, default=RAW_SYLVERA)
    return parser.parse_args()


def run_step1(
    calyx_input: Path = RAW_CALYX,
    bezero_input: Path = RAW_BEZERO,
    sylvera_input: Path = RAW_SYLVERA,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    for path in [calyx_input, bezero_input, sylvera_input]:
        if not path.exists():
            raise FileNotFoundError(f"Missing required raw input: {path}")

    calyx_raw = pd.read_csv(calyx_input, low_memory=False)
    bezero_raw = pd.read_csv(bezero_input, low_memory=False)
    sylvera_raw = pd.read_csv(sylvera_input, low_memory=False)

    calyx_step1 = prepare_calyx(calyx_raw)
    bezero_step1 = prepare_bezero(bezero_raw)
    sylvera_step1 = prepare_sylvera(sylvera_raw)

    calyx_step1.to_csv(OUT_CALYX, index=False)
    bezero_step1.to_csv(OUT_BEZERO, index=False)
    sylvera_step1.to_csv(OUT_SYLVERA, index=False)

    print(f"Calyx raw rows: {len(calyx_raw):,} -> Step 1 rows: {len(calyx_step1):,}")
    print(f"BeZero raw rows: {len(bezero_raw):,} -> Step 1 rows: {len(bezero_step1):,}")
    print(f"Sylvera raw rows: {len(sylvera_raw):,} -> Step 1 rows: {len(sylvera_step1):,}")
    print(f"Outputs: {OUT_CALYX}, {OUT_BEZERO}, {OUT_SYLVERA}")
    return calyx_step1, bezero_step1, sylvera_step1


def main() -> int:
    args = parse_args()
    run_step1(
        calyx_input=args.calyx_input,
        bezero_input=args.bezero_input,
        sylvera_input=args.sylvera_input,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
