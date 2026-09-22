from __future__ import annotations

import argparse
import math
from collections import defaultdict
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
from conflicting_rating_resolution import load_resolution_config


CALYX_STEP1 = Path("calyx_step1_schema_recommended.csv")
BEZERO_STEP1 = Path("bezero_step1_schema_recommended.csv")
SYLVERA_STEP1 = Path("sylvera_step1_schema_recommended.csv")

OUT_MERGED = Path("step2_merged_schema_all.csv")
OUT_DUPLICATES = Path("step2_duplicate_project_keys.csv")
OUT_SUMMARY = Path("step2_merge_summary.csv")
OUT_PROJECT_FINAL = Path("step2_project_level_final.csv")

RESOLUTION_CONFIG = load_resolution_config()
AGENCY_PRIORITY = {
    agency: index
    for index, agency in enumerate(
        RESOLUTION_CONFIG["metadata_consolidation"]["primary_record_agency_priority"]
    )
}
HISTORICAL_WEIGHTED_POLICY = RESOLUTION_CONFIG["policies"]["existing_weighted_rule"]
AGENCY_WEIGHTS = HISTORICAL_WEIGHTED_POLICY["agency_weights"]


class UnionFind:
    def __init__(self, size: int) -> None:
        self.parent = list(range(size))

    def find(self, item: int) -> int:
        while self.parent[item] != item:
            self.parent[item] = self.parent[self.parent[item]]
            item = self.parent[item]
        return item

    def union(self, left: int, right: int) -> None:
        left_root = self.find(left)
        right_root = self.find(right)
        if left_root != right_root:
            self.parent[right_root] = left_root


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Merge the human-rated Step 1 files into the project-level Step 2 tables.")
    parser.add_argument("--calyx-step1", type=Path, default=CALYX_STEP1)
    parser.add_argument("--bezero-step1", type=Path, default=BEZERO_STEP1)
    parser.add_argument("--sylvera-step1", type=Path, default=SYLVERA_STEP1)
    return parser.parse_args()


def normalize_country_short(country_value: object, raw_value: object) -> str:
    text = str(country_value).strip()
    if text and text.lower() != "nan":
        return text
    return normalize_country_to_iso3(raw_value)


def enrich_step1_frame(df: pd.DataFrame, source_file: str) -> pd.DataFrame:
    rows = df.copy()
    rows["source_file"] = source_file
    rows["target_tier_num"] = pd.to_numeric(rows["target_tier"], errors="coerce").astype("Int64")
    rows["country_raw"] = rows["country_raw"].fillna(rows["country"]).astype(str)
    rows["country_short"] = [
        normalize_country_short(country_value, raw_value)
        for country_value, raw_value in zip(rows["country"], rows["country_raw"], strict=False)
    ]
    rows["project_name_norm"] = rows["project_name"].map(normalize_project_name)
    rows["project_name_country_key"] = np.where(
        (rows["project_name_norm"] != MISSING_TOKEN) & (rows["country_short"] != MISSING_TOKEN),
        rows["project_name_norm"] + "||" + rows["country_short"],
        "",
    )
    return rows


def build_match_groups(merged_all: pd.DataFrame) -> dict[int, list[int]]:
    union_find = UnionFind(len(merged_all))

    def union_by_key(key_series: pd.Series) -> None:
        buckets: dict[str, list[int]] = defaultdict(list)
        for idx, key in key_series.items():
            token = str(key).strip()
            if token and token.lower() != "nan":
                buckets[token].append(idx)
        for indices in buckets.values():
            anchor = indices[0]
            for idx in indices[1:]:
                union_find.union(anchor, idx)

    union_by_key(merged_all["project_key"])

    canonical_keys = pd.Series(
        [
            canonical_registry_project_key(registry_name, registry_project_id)
            for registry_name, registry_project_id in zip(
                merged_all["registry_name"], merged_all["registry_project_id"], strict=False
            )
        ]
    )
    union_by_key(canonical_keys)

    name_country_groups: dict[str, list[int]] = defaultdict(list)
    for idx, key in merged_all["project_name_country_key"].items():
        token = str(key).strip()
        if token:
            name_country_groups[token].append(idx)

    for indices in name_country_groups.values():
        if len(indices) < 2 or len(indices) > 3:
            continue
        subset = merged_all.loc[indices]
        if subset["agency"].nunique() < 2:
            continue
        anchor = indices[0]
        for idx in indices[1:]:
            union_find.union(anchor, idx)

    grouped: dict[int, list[int]] = defaultdict(list)
    for idx in range(len(merged_all)):
        grouped[union_find.find(idx)].append(idx)
    return grouped


def pick_primary_row(group: pd.DataFrame) -> pd.Series:
    ranked = group.assign(
        _agency_rank=group["agency"].map(AGENCY_PRIORITY).fillna(99).astype(int),
        _row_rank=np.arange(len(group)),
    ).sort_values(["_agency_rank", "_row_rank"], kind="stable")
    return ranked.iloc[0]


def first_nonempty(group: pd.DataFrame, column: str) -> str:
    for value in group[column]:
        text = str(value).strip()
        if text and text.lower() != "nan":
            return text
    return ""


def merge_text_values(group: pd.DataFrame, column: str) -> str:
    return clean_joined_text(group[column].tolist())


def combine_source_tier_breakdown(group: pd.DataFrame) -> str:
    values = [f"{row.agency}:{int(row.target_tier_num)}" for row in group.itertuples(index=False)]
    return ";".join(values)


def compute_weighted_outcome(group: pd.DataFrame) -> tuple[float | float, str, int]:
    tiers = pd.to_numeric(group["target_tier_num"], errors="coerce").astype(int).tolist()
    if HISTORICAL_WEIGHTED_POLICY["tier_1_override"] and any(tier == 1 for tier in tiers):
        return (math.nan, "tier1_override", 1)

    weights = [AGENCY_WEIGHTS.get(str(agency), 0.0) for agency in group["agency"].tolist()]
    weighted_score = float(np.average(tiers, weights=weights))
    if HISTORICAL_WEIGHTED_POLICY["rounding"] != "round_half_to_even":
        raise ValueError("The legacy merger only supports configured half-to-even rounding")
    final_tier = int(round(weighted_score))
    return (weighted_score, "weighted_average", final_tier)


def build_project_level(merged_all: pd.DataFrame) -> pd.DataFrame:
    groups = build_match_groups(merged_all)
    project_rows: list[dict[str, object]] = []

    for group_index, indices in enumerate(groups.values(), start=1):
        group = merged_all.loc[indices].copy()
        primary = pick_primary_row(group)
        project_group_id = str(primary["project_key"]).strip() or f"group::{group_index:05d}"

        source_project_keys = dedupe_preserve_order(
            [str(value).strip() for value in group["project_key"].tolist() if str(value).strip()]
        )
        agencies = sorted({str(value).strip() for value in group["agency"].tolist() if str(value).strip()})
        weighted_score, final_resolution, final_tier = compute_weighted_outcome(group)

        numeric_credits = pd.to_numeric(group["credits_amount_hint"], errors="coerce")
        credits_amount_hint = float(numeric_credits.max()) if numeric_credits.notna().any() else math.nan

        project_rows.append(
            {
                "project_group_id": project_group_id,
                "project_key_primary": str(primary["project_key"]).strip(),
                "project_name": first_nonempty(group, "project_name"),
                "project_name_norm": first_nonempty(group, "project_name_norm"),
                "registry_name": str(primary["registry_name"]).strip(),
                "registry_project_id": str(primary["registry_project_id"]).strip(),
                "country": str(primary["country_short"]).strip(),
                "project_type": first_nonempty(group, "project_type"),
                "project_subtype": first_nonempty(group, "project_subtype"),
                "status": first_nonempty(group, "status"),
                "start_date_like": first_nonempty(group, "start_date_like"),
                "methodology": merge_text_values(group, "methodology"),
                "proponent": merge_text_values(group, "proponent"),
                "credits_amount_hint": credits_amount_hint,
                "source_tier_raw": merge_text_values(group, "source_tier_raw"),
                "num_source_project_keys": len(source_project_keys),
                "source_project_keys": ";".join(source_project_keys),
                "num_agencies": len(agencies),
                "num_ratings": int(len(group)),
                "final_source_agencies": ";".join(agencies),
                "source_tier_breakdown": combine_source_tier_breakdown(group),
                "weighted_score": weighted_score,
                "final_resolution": final_resolution,
                "final_tier": final_tier,
            }
        )

    return pd.DataFrame(project_rows)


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


def build_summary(merged_all: pd.DataFrame, project_df: pd.DataFrame) -> pd.DataFrame:
    metrics = [
        ("input_rows_total", len(merged_all)),
        ("input_rows_calyx", int((merged_all["agency"] == "calyx").sum())),
        ("input_rows_bezero", int((merged_all["agency"] == "bezero").sum())),
        ("input_rows_sylvera", int((merged_all["agency"] == "sylvera").sum())),
        ("unique_project_groups", len(project_df)),
        ("projects_multi_rated", int((project_df["num_ratings"].astype(int) > 1).sum())),
        ("projects_final_tier1", int((project_df["final_tier"] == 1).sum())),
        ("projects_final_tier2", int((project_df["final_tier"] == 2).sum())),
        ("projects_final_tier3", int((project_df["final_tier"] == 3).sum())),
        ("weight_calyx", AGENCY_WEIGHTS["calyx"]),
        ("weight_bezero", AGENCY_WEIGHTS["bezero"]),
        ("weight_sylvera", AGENCY_WEIGHTS["sylvera"]),
        ("tier1_override_rule", "any_tier1_forces_final_tier1"),
    ]
    return pd.DataFrame(metrics, columns=["metric", "value"])


def load_and_merge(calyx_path: Path, bezero_path: Path, sylvera_path: Path) -> tuple[pd.DataFrame, pd.DataFrame]:
    calyx = enrich_step1_frame(pd.read_csv(calyx_path, low_memory=False), calyx_path.name)
    bezero = enrich_step1_frame(pd.read_csv(bezero_path, low_memory=False), bezero_path.name)
    sylvera = enrich_step1_frame(pd.read_csv(sylvera_path, low_memory=False), sylvera_path.name)

    merged_all = pd.concat([calyx, bezero, sylvera], ignore_index=True)
    merged_all = merged_all[
        [
            "project_key",
            "agency",
            "project_name",
            "registry_name",
            "registry_project_id",
            "country",
            "project_type",
            "project_subtype",
            "status",
            "start_date_like",
            "target_tier",
            "source_tier_raw",
            "methodology",
            "proponent",
            "credits_amount_hint",
            "source_file",
            "target_tier_num",
            "country_raw",
            "country_short",
            "project_name_norm",
            "project_name_country_key",
        ]
    ].copy()

    project_df = build_project_level(merged_all)
    return merged_all, project_df


def run_step2(
    calyx_step1: Path = CALYX_STEP1,
    bezero_step1: Path = BEZERO_STEP1,
    sylvera_step1: Path = SYLVERA_STEP1,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    for path in [calyx_step1, bezero_step1, sylvera_step1]:
        if not path.exists():
            raise FileNotFoundError(f"Missing Step 1 input: {path}")

    merged_all, project_df = load_and_merge(calyx_step1, bezero_step1, sylvera_step1)
    duplicate_df = build_duplicate_report(project_df)
    summary_df = build_summary(merged_all, project_df)

    merged_all.to_csv(OUT_MERGED, index=False)
    duplicate_df.to_csv(OUT_DUPLICATES, index=False)
    summary_df.to_csv(OUT_SUMMARY, index=False)
    project_df.to_csv(OUT_PROJECT_FINAL, index=False)

    print(f"Merged Step 2 rows: {len(merged_all):,}")
    print(f"Project-level rows: {len(project_df):,}")
    print(f"Outputs: {OUT_MERGED}, {OUT_DUPLICATES}, {OUT_SUMMARY}, {OUT_PROJECT_FINAL}")
    return merged_all, duplicate_df, summary_df, project_df


def main() -> int:
    args = parse_args()
    run_step2(
        calyx_step1=args.calyx_step1,
        bezero_step1=args.bezero_step1,
        sylvera_step1=args.sylvera_step1,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
