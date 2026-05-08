from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

from step2_merge_human_sources_v1 import build_duplicate_report, build_project_level, enrich_step1_frame
from step2_merge_with_cadt_v1 import (
    augment_base_project_level,
    build_unmatched_cadt_projects,
    match_cadt_rows,
    normalize_cadt_rows,
)


DEFAULT_RUNS = {
    "sylvera": {
        "human_step1": Path("sylvera_step1_schema_recommended.csv"),
        "cadt_step1": Path("cadt_step1_schema_predicted_sylvera_agency_specific_cadt_v1.csv"),
        "output_project": Path("step2_project_level_sylvera_with_own_cadt_agency_specific_cadt_v1.csv"),
        "output_merged": Path("step2_merged_schema_sylvera_with_own_cadt_agency_specific_cadt_v1.csv"),
        "output_duplicates": Path("step2_duplicate_project_keys_sylvera_with_own_cadt_agency_specific_cadt_v1.csv"),
    },
    "calyx": {
        "human_step1": Path("calyx_step1_schema_recommended.csv"),
        "cadt_step1": Path("cadt_step1_schema_predicted_calyx_agency_specific_cadt_v1.csv"),
        "output_project": Path("step2_project_level_calyx_with_own_cadt_agency_specific_cadt_v1.csv"),
        "output_merged": Path("step2_merged_schema_calyx_with_own_cadt_agency_specific_cadt_v1.csv"),
        "output_duplicates": Path("step2_duplicate_project_keys_calyx_with_own_cadt_agency_specific_cadt_v1.csv"),
    },
    "bezero": {
        "human_step1": Path("bezero_step1_schema_recommended.csv"),
        "cadt_step1": Path("cadt_step1_schema_predicted_bezero_agency_specific_cadt_v1.csv"),
        "output_project": Path("step2_project_level_bezero_with_own_cadt_agency_specific_cadt_v1.csv"),
        "output_merged": Path("step2_merged_schema_bezero_with_own_cadt_agency_specific_cadt_v1.csv"),
        "output_duplicates": Path("step2_duplicate_project_keys_bezero_with_own_cadt_agency_specific_cadt_v1.csv"),
    },
}

SUMMARY_OUTPUT = Path("step2_agency_specific_cadt_merge_summary_v1.csv")
BASE_MERGED_COLUMNS = [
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


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Create agency-specific Step 2 branches with human data plus each agency's own pseudo-labeled CADT rows."
    )
    parser.add_argument(
        "--agencies",
        nargs="+",
        default=list(DEFAULT_RUNS),
        choices=list(DEFAULT_RUNS),
        help="Subset of agencies to build.",
    )
    parser.add_argument(
        "--summary-output",
        type=Path,
        default=SUMMARY_OUTPUT,
        help="Summary CSV path.",
    )
    return parser.parse_args()


def validate_human_agency(human_step1: pd.DataFrame, agency_key: str, source_name: str) -> None:
    unique_agencies = sorted({str(value).strip() for value in human_step1["agency"].dropna().tolist() if str(value).strip()})
    if unique_agencies != [agency_key]:
        raise ValueError(f"{source_name} contains unexpected agency values for {agency_key}: {unique_agencies}")


def validate_cadt_agency(cadt_step1: pd.DataFrame, agency_key: str, source_name: str) -> None:
    if "pseudo_label_source_agency" not in cadt_step1.columns:
        raise ValueError(f"{source_name} is missing pseudo_label_source_agency")
    unique_sources = sorted(
        {str(value).strip() for value in cadt_step1["pseudo_label_source_agency"].dropna().tolist() if str(value).strip()}
    )
    if unique_sources != [agency_key]:
        raise ValueError(f"{source_name} contains unexpected pseudo_label_source_agency values for {agency_key}: {unique_sources}")


def load_single_agency_base(human_step1_path: Path, agency_key: str) -> tuple[pd.DataFrame, pd.DataFrame]:
    human_step1 = pd.read_csv(human_step1_path, low_memory=False)
    validate_human_agency(human_step1, agency_key, human_step1_path.name)
    enriched = enrich_step1_frame(human_step1, human_step1_path.name)
    merged_all = enriched[BASE_MERGED_COLUMNS].copy()
    project_df = build_project_level(merged_all)
    return merged_all, project_df


def run_one_agency(agency_key: str, config: dict[str, Path]) -> dict[str, object]:
    for path in [config["human_step1"], config["cadt_step1"]]:
        if not path.exists():
            raise FileNotFoundError(f"Missing required input for {agency_key}: {path}")

    human_merged_all, human_project_df = load_single_agency_base(config["human_step1"], agency_key)

    cadt_step1 = pd.read_csv(config["cadt_step1"], low_memory=False)
    validate_cadt_agency(cadt_step1, agency_key, config["cadt_step1"].name)
    cadt_rows = normalize_cadt_rows(cadt_step1)
    matched_cadt = match_cadt_rows(cadt_rows, human_project_df)
    unmatched_cadt = matched_cadt[matched_cadt["matched_project_group_id"].astype(str).str.strip() == ""].copy()

    augmented_project_df = augment_base_project_level(human_project_df, matched_cadt)
    unmatched_project_df = build_unmatched_cadt_projects(unmatched_cadt)
    final_project_df = pd.concat([augmented_project_df, unmatched_project_df], ignore_index=True, sort=False)

    human_merged_aug = human_merged_all.copy()
    human_merged_aug["matched_project_group_id"] = ""
    human_merged_aug["matched_by"] = ""
    human_merged_aug["label_source_type"] = "human_rated"
    merged_with_cadt_df = pd.concat([human_merged_aug, matched_cadt], ignore_index=True, sort=False)

    duplicate_df = build_duplicate_report(final_project_df)

    merged_with_cadt_df.to_csv(config["output_merged"], index=False)
    duplicate_df.to_csv(config["output_duplicates"], index=False)
    final_project_df.to_csv(config["output_project"], index=False)

    matched_rows = int((matched_cadt["matched_project_group_id"].astype(str).str.strip() != "").sum())
    unmatched_rows = int(len(unmatched_cadt))
    human_only_rows = int(len(human_project_df))
    cadt_added_rows = int(len(cadt_step1))
    total_rows = int(len(final_project_df))

    return {
        "agency": agency_key,
        "human_step1_file": config["human_step1"].name,
        "cadt_step1_file": config["cadt_step1"].name,
        "output_project_file": config["output_project"].name,
        "output_merged_file": config["output_merged"].name,
        "output_duplicates_file": config["output_duplicates"].name,
        "human_only_rows": human_only_rows,
        "cadt_added_rows": cadt_added_rows,
        "total_rows": total_rows,
        "number_of_matched_rows": matched_rows,
        "number_of_unmatched_rows": unmatched_rows,
        "unmatched_project_groups_added": int(len(unmatched_project_df)),
        "trusted_human_labels_anchor": "yes",
        "pseudo_label_source_agency_values": agency_key,
        "cross_agency_contamination_check": "passed",
    }


def main() -> int:
    args = parse_args()

    summary_rows: list[dict[str, object]] = []
    for agency_key in args.agencies:
        summary = run_one_agency(agency_key, DEFAULT_RUNS[agency_key])
        summary_rows.append(summary)
        print(
            f"{agency_key:<7} human_only_rows={summary['human_only_rows']:,} "
            f"cadt_rows={summary['cadt_added_rows']:,} matched={summary['number_of_matched_rows']:,} "
            f"unmatched={summary['number_of_unmatched_rows']:,} total={summary['total_rows']:,}"
        )

    summary_df = pd.DataFrame(summary_rows)
    summary_df.to_csv(args.summary_output, index=False)
    print(f"Saved summary: {args.summary_output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
