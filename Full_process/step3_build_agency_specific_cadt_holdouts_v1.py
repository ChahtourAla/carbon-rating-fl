from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd
from sklearn.model_selection import train_test_split

from cadt_holdout_utils import describe_distribution
from step0_generate_agency_specific_cadt_labels_v1 import RANDOM_STATE, TEST_SIZE, VAL_SIZE_WITHIN_TRAIN_POOL
from step2_merge_agency_specific_cadt_v1 import DEFAULT_RUNS as STEP2_RUNS, load_single_agency_base


DEFAULT_RUNS = {
    "sylvera": {
        "human_step1": STEP2_RUNS["sylvera"]["human_step1"],
        "augmented_project": STEP2_RUNS["sylvera"]["output_project"],
        "human_train": Path("step2_project_level_sylvera_human_train_agency_specific_cadt_holdout_v1.csv"),
        "human_validation": Path("step2_project_level_sylvera_human_validation_agency_specific_cadt_holdout_v1.csv"),
        "human_test": Path("step2_project_level_sylvera_human_test_agency_specific_cadt_holdout_v1.csv"),
        "augmented_train": Path("step2_project_level_sylvera_augmented_train_agency_specific_cadt_holdout_v1.csv"),
        "summary": Path("step2_project_level_sylvera_holdout_summary_agency_specific_cadt_v1.json"),
    },
    "calyx": {
        "human_step1": STEP2_RUNS["calyx"]["human_step1"],
        "augmented_project": STEP2_RUNS["calyx"]["output_project"],
        "human_train": Path("step2_project_level_calyx_human_train_agency_specific_cadt_holdout_v1.csv"),
        "human_validation": Path("step2_project_level_calyx_human_validation_agency_specific_cadt_holdout_v1.csv"),
        "human_test": Path("step2_project_level_calyx_human_test_agency_specific_cadt_holdout_v1.csv"),
        "augmented_train": Path("step2_project_level_calyx_augmented_train_agency_specific_cadt_holdout_v1.csv"),
        "summary": Path("step2_project_level_calyx_holdout_summary_agency_specific_cadt_v1.json"),
    },
    "bezero": {
        "human_step1": STEP2_RUNS["bezero"]["human_step1"],
        "augmented_project": STEP2_RUNS["bezero"]["output_project"],
        "human_train": Path("step2_project_level_bezero_human_train_agency_specific_cadt_holdout_v1.csv"),
        "human_validation": Path("step2_project_level_bezero_human_validation_agency_specific_cadt_holdout_v1.csv"),
        "human_test": Path("step2_project_level_bezero_human_test_agency_specific_cadt_holdout_v1.csv"),
        "augmented_train": Path("step2_project_level_bezero_augmented_train_agency_specific_cadt_holdout_v1.csv"),
        "summary": Path("step2_project_level_bezero_holdout_summary_agency_specific_cadt_v1.json"),
    },
}

MASTER_SUMMARY = Path("agency_specific_cadt_holdout_summary_v1.csv")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Create clean human-only validation/test holdouts and agency-specific augmented training pools."
    )
    parser.add_argument(
        "--agencies",
        nargs="+",
        default=list(DEFAULT_RUNS),
        choices=list(DEFAULT_RUNS),
        help="Subset of agency branches to split.",
    )
    parser.add_argument(
        "--summary-output",
        type=Path,
        default=MASTER_SUMMARY,
        help="Path for the master summary CSV.",
    )
    return parser.parse_args()


def stratified_project_split(project_df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    train_val_ids, test_ids = train_test_split(
        project_df["project_group_id"],
        test_size=TEST_SIZE,
        random_state=RANDOM_STATE,
        stratify=project_df["final_tier"],
    )
    train_val_df = project_df[project_df["project_group_id"].isin(train_val_ids)].copy()
    test_df = project_df[project_df["project_group_id"].isin(test_ids)].copy()

    train_ids, validation_ids = train_test_split(
        train_val_df["project_group_id"],
        test_size=VAL_SIZE_WITHIN_TRAIN_POOL,
        random_state=RANDOM_STATE,
        stratify=train_val_df["final_tier"],
    )
    train_df = project_df[project_df["project_group_id"].isin(train_ids)].copy()
    validation_df = project_df[project_df["project_group_id"].isin(validation_ids)].copy()
    return (
        train_df.reset_index(drop=True),
        validation_df.reset_index(drop=True),
        test_df.reset_index(drop=True),
    )


def build_augmented_train(agency: str, human_train_project: pd.DataFrame, augmented_project: pd.DataFrame) -> tuple[pd.DataFrame, int, int]:
    human_train_ids = set(human_train_project["project_group_id"].tolist())
    human_train_augmented = augmented_project[augmented_project["project_group_id"].isin(human_train_ids)].copy()
    cadt_only_train = augmented_project[
        (augmented_project["has_human_rating"] == 0) & (augmented_project["has_cadt_predicted"] == 1)
    ].copy()

    augmented_train_project = pd.concat([human_train_augmented, cadt_only_train], ignore_index=True)
    augmented_train_project = augmented_train_project.reset_index(drop=True)

    if human_train_augmented["has_human_rating"].eq(0).any():
        raise ValueError(f"{agency}: expected matched human rows in train slice to remain human-anchored.")
    if cadt_only_train["has_human_rating"].eq(1).any():
        raise ValueError(f"{agency}: expected CADT-only rows to have has_human_rating == 0.")

    return augmented_train_project, int(len(human_train_augmented)), int(len(cadt_only_train))


def write_summary_json(path: Path, payload: dict[str, object]) -> None:
    path.write_text(json.dumps(payload, indent=2, sort_keys=True), encoding="utf-8")


def process_one_agency(agency: str, config: dict[str, Path]) -> dict[str, object]:
    if not config["human_step1"].exists():
        raise FileNotFoundError(f"Missing human Step 1 input for {agency}: {config['human_step1']}")
    if not config["augmented_project"].exists():
        raise FileNotFoundError(f"Missing augmented project input for {agency}: {config['augmented_project']}")

    _, human_project = load_single_agency_base(config["human_step1"], agency)
    augmented_project = pd.read_csv(config["augmented_project"], low_memory=False)

    human_train, human_validation, human_test = stratified_project_split(human_project)
    augmented_train, matched_train_rows, cadt_only_rows = build_augmented_train(agency, human_train, augmented_project)

    human_train.to_csv(config["human_train"], index=False)
    human_validation.to_csv(config["human_validation"], index=False)
    human_test.to_csv(config["human_test"], index=False)
    augmented_train.to_csv(config["augmented_train"], index=False)

    summary_payload = {
        "agency": agency,
        "random_state": RANDOM_STATE,
        "test_size": TEST_SIZE,
        "validation_size_within_train_pool": VAL_SIZE_WITHIN_TRAIN_POOL,
        "policy": {
            "human_validation_only": True,
            "human_test_only": True,
            "cadt_used_in_train_only": True,
            "pseudo_labeler_train_alignment_required_for_future_regeneration": True,
        },
        "counts": {
            "human_total_projects": int(len(human_project)),
            "human_train_projects": int(len(human_train)),
            "human_validation_projects": int(len(human_validation)),
            "human_test_projects": int(len(human_test)),
            "human_train_projects_with_cadt_match": matched_train_rows,
            "cadt_only_train_projects": cadt_only_rows,
            "augmented_train_projects_total": int(len(augmented_train)),
        },
        "distributions": {
            "human_train": describe_distribution((pd.to_numeric(human_train["final_tier"], errors="coerce").astype(int) - 1)),
            "human_validation": describe_distribution((pd.to_numeric(human_validation["final_tier"], errors="coerce").astype(int) - 1)),
            "human_test": describe_distribution((pd.to_numeric(human_test["final_tier"], errors="coerce").astype(int) - 1)),
            "augmented_train": describe_distribution((pd.to_numeric(augmented_train["final_tier"], errors="coerce").astype(int) - 1)),
        },
        "outputs": {
            "human_train_project_csv": str(config["human_train"]),
            "human_validation_project_csv": str(config["human_validation"]),
            "human_test_project_csv": str(config["human_test"]),
            "augmented_train_project_csv": str(config["augmented_train"]),
        },
    }
    write_summary_json(config["summary"], summary_payload)

    return {
        "agency": agency,
        "human_total_projects": int(len(human_project)),
        "human_train_projects": int(len(human_train)),
        "human_validation_projects": int(len(human_validation)),
        "human_test_projects": int(len(human_test)),
        "human_train_projects_with_cadt_match": matched_train_rows,
        "cadt_only_train_projects": cadt_only_rows,
        "augmented_train_projects_total": int(len(augmented_train)),
        "validation_human_only": True,
        "test_human_only": True,
        "cadt_training_only": True,
        "summary_json": config["summary"].name,
        "human_train_output": config["human_train"].name,
        "human_validation_output": config["human_validation"].name,
        "human_test_output": config["human_test"].name,
        "augmented_train_output": config["augmented_train"].name,
    }


def main() -> int:
    args = parse_args()

    summary_rows: list[dict[str, object]] = []
    for agency in args.agencies:
        row = process_one_agency(agency, DEFAULT_RUNS[agency])
        summary_rows.append(row)
        print(
            f"{agency:<7} human_total={row['human_total_projects']:,} "
            f"train={row['human_train_projects']:,} val={row['human_validation_projects']:,} "
            f"test={row['human_test_projects']:,} augmented_train={row['augmented_train_projects_total']:,}"
        )

    summary_df = pd.DataFrame(summary_rows)
    summary_df.to_csv(args.summary_output, index=False)
    print(f"Saved master summary: {args.summary_output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
