from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from cadt_pipeline_utils import (
    MISSING_TOKEN,
    canonical_registry_project_key,
    clean_joined_text,
    dedupe_preserve_order,
    normalize_country_to_iso3,
    normalize_project_name,
)


BASE_MERGED_ALL = Path("step2_merged_schema_all.csv")
BASE_PROJECT_FINAL = Path("step2_project_level_final.csv")
CADT_STEP1 = Path("cadt_step1_schema_predicted_v1.csv")

OUTPUT_MERGED = Path("step2_merged_schema_all_with_cadt_v1.csv")
OUTPUT_DUPLICATES = Path("step2_duplicate_project_keys_with_cadt_v1.csv")
OUTPUT_SUMMARY = Path("step2_merge_summary_with_cadt_v1.csv")
OUTPUT_PROJECT_FINAL = Path("step2_project_level_final_with_cadt_v1.csv")

HUMAN_AGENCIES = {"calyx", "bezero", "sylvera"}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Safely augment the existing human-rated Step 2 outputs with CADT pseudo-labeled rows."
    )
    parser.add_argument("--base-merged-all", type=Path, default=BASE_MERGED_ALL)
    parser.add_argument("--base-project-final", type=Path, default=BASE_PROJECT_FINAL)
    parser.add_argument("--cadt-step1", type=Path, default=CADT_STEP1)
    return parser.parse_args()


def normalize_cadt_rows(cadt_step1: pd.DataFrame) -> pd.DataFrame:
    rows = cadt_step1.copy()
    rows["source_file"] = "cadt_step1_schema_predicted_v1.csv"
    rows["target_tier_num"] = pd.to_numeric(rows["target_tier"], errors="coerce").astype("Int64")
    rows["country_raw"] = rows["country"].astype(str)
    rows["country_short"] = rows["country"].map(normalize_country_to_iso3)
    rows["project_name_norm"] = rows["project_name"].map(normalize_project_name)
    rows["project_name_country_key"] = np.where(
        (rows["project_name_norm"] != MISSING_TOKEN) & (rows["country_short"] != MISSING_TOKEN),
        rows["project_name_norm"] + "||" + rows["country_short"],
        "",
    )
    rows["canonical_registry_project_key"] = [
        canonical_registry_project_key(reg, rid)
        for reg, rid in zip(rows["registry_name"], rows["registry_project_id"], strict=False)
    ]
    rows["matched_project_group_id"] = ""
    rows["matched_by"] = ""
    rows["label_source_type"] = "model_predicted"
    return rows


def build_base_lookup(project_df: pd.DataFrame) -> tuple[dict[str, str], dict[str, str], dict[str, str]]:
    project_key_map: dict[str, str] = {}
    canonical_map: dict[str, str] = {}
    name_country_counts = (
        project_df["project_name_norm"].fillna(MISSING_TOKEN).astype(str)
        + "||"
        + project_df["country"].fillna(MISSING_TOKEN).astype(str)
    ).value_counts()
    unique_name_country = set(name_country_counts[name_country_counts == 1].index.tolist())
    name_country_map: dict[str, str] = {}

    for row in project_df.itertuples(index=False):
        group_id = row.project_group_id
        source_keys = [token.strip() for token in str(row.source_project_keys).split(";") if token.strip()]
        for key in source_keys:
            project_key_map.setdefault(key, group_id)

        canonical_key = canonical_registry_project_key(row.registry_name, row.registry_project_id)
        if canonical_key:
            canonical_map.setdefault(canonical_key, group_id)

        name_country_key = f"{row.project_name_norm}||{row.country}"
        if name_country_key in unique_name_country:
            name_country_map.setdefault(name_country_key, group_id)

    return project_key_map, canonical_map, name_country_map


def match_cadt_rows(cadt_rows: pd.DataFrame, base_project: pd.DataFrame) -> pd.DataFrame:
    project_key_map, canonical_map, name_country_map = build_base_lookup(base_project)
    matched = cadt_rows.copy()

    for idx, row in matched.iterrows():
        group_id = ""
        matched_by = ""

        project_key = str(row.get("project_key", "")).strip()
        if project_key and project_key in project_key_map:
            group_id = project_key_map[project_key]
            matched_by = "project_key"
        else:
            canonical_key = str(row.get("canonical_registry_project_key", "")).strip()
            if canonical_key and canonical_key in canonical_map:
                group_id = canonical_map[canonical_key]
                matched_by = "canonical_registry_project_key"
            else:
                name_country_key = str(row.get("project_name_country_key", "")).strip()
                if name_country_key and name_country_key in name_country_map:
                    group_id = name_country_map[name_country_key]
                    matched_by = "project_name_country_key"

        matched.at[idx, "matched_project_group_id"] = group_id
        matched.at[idx, "matched_by"] = matched_by

    return matched


def split_semicolon(value: object) -> list[str]:
    text = str(value).strip()
    if not text or text.lower() == "nan":
        return []
    return [token.strip() for token in text.split(";") if token.strip()]


def merge_semicolon_text(base_value: object, additions: list[object]) -> str:
    tokens = split_semicolon(base_value)
    extra = []
    for value in additions:
        extra.extend(split_semicolon(value))
        if not split_semicolon(value):
            raw = str(value).strip()
            if raw and raw.lower() != "nan":
                extra.append(raw)
    return ";".join(dedupe_preserve_order(tokens + extra))


def build_unmatched_cadt_projects(cadt_only: pd.DataFrame) -> pd.DataFrame:
    rows: list[dict[str, object]] = []
    for entry in cadt_only.itertuples(index=False):
        project_key = str(entry.project_key).strip()
        group_id = project_key or f"cadt::{entry.registry_name}::{entry.registry_project_id}"
        final_tier = int(entry.target_tier_num)
        rows.append(
            {
                "project_group_id": group_id,
                "project_key_primary": project_key,
                "project_name": entry.project_name,
                "project_name_norm": entry.project_name_norm,
                "registry_name": entry.registry_name,
                "registry_project_id": entry.registry_project_id,
                "country": entry.country_short,
                "project_type": entry.project_type,
                "project_subtype": entry.project_subtype,
                "status": entry.status,
                "start_date_like": entry.start_date_like,
                "methodology": entry.methodology,
                "proponent": entry.proponent,
                "credits_amount_hint": entry.credits_amount_hint,
                "source_tier_raw": entry.source_tier_raw,
                "num_source_project_keys": 1,
                "source_project_keys": project_key,
                "num_agencies": 1,
                "num_ratings": 1,
                "final_source_agencies": "cadt_predicted",
                "source_tier_breakdown": f"cadt_predicted:{final_tier}",
                "weighted_score": float(final_tier),
                "final_resolution": "cadt_predicted_only",
                "final_tier": final_tier,
                "label_source_type": "model_predicted",
                "has_human_rating": 0,
                "has_cadt_predicted": 1,
                "num_human_ratings": 0,
                "num_cadt_ratings": 1,
            }
        )
    return pd.DataFrame(rows)


def augment_base_project_level(base_project: pd.DataFrame, matched_cadt: pd.DataFrame) -> pd.DataFrame:
    project_df = base_project.copy()
    project_df["label_source_type"] = "human_rated"
    project_df["has_human_rating"] = 1
    project_df["has_cadt_predicted"] = 0
    project_df["num_human_ratings"] = project_df["num_ratings"].astype(int)
    project_df["num_cadt_ratings"] = 0

    matched_only = matched_cadt[matched_cadt["matched_project_group_id"].astype(str).str.strip() != ""].copy()
    if matched_only.empty:
        return project_df

    grouped = matched_only.groupby("matched_project_group_id", sort=False)
    for project_group_id, cadt_group in grouped:
        idx = project_df.index[project_df["project_group_id"] == project_group_id]
        if len(idx) != 1:
            continue
        row_idx = idx[0]
        base_row = project_df.loc[row_idx]

        project_df.at[row_idx, "has_cadt_predicted"] = 1
        project_df.at[row_idx, "num_cadt_ratings"] = int(len(cadt_group))
        project_df.at[row_idx, "num_ratings"] = int(base_row["num_ratings"]) + int(len(cadt_group))

        source_keys = split_semicolon(base_row["source_project_keys"]) + cadt_group["project_key"].astype(str).tolist()
        source_keys = dedupe_preserve_order([token for token in source_keys if token])
        project_df.at[row_idx, "source_project_keys"] = ";".join(source_keys)
        project_df.at[row_idx, "num_source_project_keys"] = len(source_keys)

        agencies = split_semicolon(base_row["final_source_agencies"]) + ["cadt_predicted"]
        agencies = dedupe_preserve_order([token for token in agencies if token])
        project_df.at[row_idx, "final_source_agencies"] = ";".join(agencies)
        project_df.at[row_idx, "num_agencies"] = len(agencies)

        cadt_breakdowns = [f"cadt_predicted:{int(v)}" for v in cadt_group["target_tier_num"].astype(int).tolist()]
        project_df.at[row_idx, "source_tier_breakdown"] = merge_semicolon_text(base_row["source_tier_breakdown"], cadt_breakdowns)
        project_df.at[row_idx, "source_tier_raw"] = merge_semicolon_text(base_row["source_tier_raw"], cadt_group["source_tier_raw"].tolist())
        project_df.at[row_idx, "methodology"] = merge_semicolon_text(base_row["methodology"], cadt_group["methodology"].tolist())
        project_df.at[row_idx, "proponent"] = merge_semicolon_text(base_row["proponent"], cadt_group["proponent"].tolist())

        credit_values = pd.to_numeric(cadt_group["credits_amount_hint"], errors="coerce").dropna().tolist()
        current_credit = pd.to_numeric(pd.Series([base_row["credits_amount_hint"]]), errors="coerce").dropna()
        all_credit_values = current_credit.tolist() + credit_values
        if all_credit_values:
            project_df.at[row_idx, "credits_amount_hint"] = max(all_credit_values)

    return project_df


def build_duplicate_report(project_df: pd.DataFrame) -> pd.DataFrame:
    duplicates = project_df[
        (project_df["num_ratings"].astype(int) > 1) | (project_df["num_source_project_keys"].astype(int) > 1)
    ].copy()
    if duplicates.empty:
        return pd.DataFrame(
            columns=[
                "project_group_id",
                "project_keys_in_group",
                "project_name_norm",
                "country_short",
                "rating_rows_per_project",
                "agencies_in_group",
            ]
        )

    return duplicates.rename(
        columns={
            "source_project_keys": "project_keys_in_group",
            "country": "country_short",
            "num_ratings": "rating_rows_per_project",
            "final_source_agencies": "agencies_in_group",
        }
    )[
        [
            "project_group_id",
            "project_keys_in_group",
            "project_name_norm",
            "country_short",
            "rating_rows_per_project",
            "agencies_in_group",
        ]
    ].copy()


def build_summary(
    base_project: pd.DataFrame,
    project_df: pd.DataFrame,
    matched_cadt: pd.DataFrame,
    unmatched_cadt: pd.DataFrame,
) -> pd.DataFrame:
    metrics = [
        ("base_human_projects", len(base_project)),
        ("cadt_rows_total", len(matched_cadt)),
        ("cadt_rows_matched_to_human", int((matched_cadt["matched_project_group_id"].astype(str).str.strip() != "").sum())),
        ("cadt_rows_unmatched", len(unmatched_cadt)),
        ("unique_project_groups", len(project_df)),
        ("projects_with_human_labels", int(project_df["has_human_rating"].sum())),
        ("projects_with_cadt_labels", int(project_df["has_cadt_predicted"].sum())),
        ("projects_cadt_only", int(((project_df["has_human_rating"] == 0) & (project_df["has_cadt_predicted"] == 1)).sum())),
        ("projects_human_and_cadt", int(((project_df["has_human_rating"] == 1) & (project_df["has_cadt_predicted"] == 1)).sum())),
        ("projects_final_tier1", int((project_df["final_tier"] == 1).sum())),
        ("projects_final_tier2", int((project_df["final_tier"] == 2).sum())),
        ("projects_final_tier3", int((project_df["final_tier"] == 3).sum())),
        ("cadt_resolution_policy", "never_override_human_labels"),
    ]
    return pd.DataFrame(metrics, columns=["metric", "value"])


def run_merge(
    base_merged_all_path: Path = BASE_MERGED_ALL,
    base_project_final_path: Path = BASE_PROJECT_FINAL,
    cadt_step1_path: Path = CADT_STEP1,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    for path in [base_merged_all_path, base_project_final_path, cadt_step1_path]:
        if not path.exists():
            raise FileNotFoundError(f"Missing required input: {path}")

    base_merged_all = pd.read_csv(base_merged_all_path, low_memory=False)
    base_project = pd.read_csv(base_project_final_path, low_memory=False)
    cadt_step1 = pd.read_csv(cadt_step1_path, low_memory=False)

    cadt_rows = normalize_cadt_rows(cadt_step1)
    matched_cadt = match_cadt_rows(cadt_rows, base_project)
    unmatched_cadt = matched_cadt[matched_cadt["matched_project_group_id"].astype(str).str.strip() == ""].copy()

    augmented_project = augment_base_project_level(base_project, matched_cadt)
    new_cadt_projects = build_unmatched_cadt_projects(unmatched_cadt)
    project_df = pd.concat([augmented_project, new_cadt_projects], ignore_index=True)

    base_merged_aug = base_merged_all.copy()
    base_merged_aug["matched_project_group_id"] = ""
    base_merged_aug["matched_by"] = ""
    base_merged_aug["label_source_type"] = "human_rated"
    merged_all_with_cadt = pd.concat([base_merged_aug, matched_cadt], ignore_index=True, sort=False)

    duplicate_df = build_duplicate_report(project_df)
    summary_df = build_summary(base_project, project_df, matched_cadt, unmatched_cadt)

    return merged_all_with_cadt, duplicate_df, summary_df, project_df


def main() -> int:
    args = parse_args()
    merged_all_with_cadt, duplicate_df, summary_df, project_df = run_merge(
        base_merged_all_path=args.base_merged_all,
        base_project_final_path=args.base_project_final,
        cadt_step1_path=args.cadt_step1,
    )

    merged_all_with_cadt.to_csv(OUTPUT_MERGED, index=False)
    duplicate_df.to_csv(OUTPUT_DUPLICATES, index=False)
    summary_df.to_csv(OUTPUT_SUMMARY, index=False)
    project_df.to_csv(OUTPUT_PROJECT_FINAL, index=False)

    print(f"Base human projects preserved: {int((project_df['has_human_rating'] == 1).sum()):,}")
    print(f"Final project groups: {len(project_df):,}")
    print(f"Outputs: {OUTPUT_MERGED}, {OUTPUT_DUPLICATES}, {OUTPUT_SUMMARY}, {OUTPUT_PROJECT_FINAL}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
