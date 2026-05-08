"""Build CADT-aware agency FL artifacts with dedicated CADT clients."""

from __future__ import annotations

import argparse
from pathlib import Path

from carbon_fl_xgboost.cadt_fl_data import (
    BEST_CADT_PARTICIPATION_RATE,
    BEST_CADT_WEIGHT,
    BEST_CADT_CLASS_BALANCE,
    BEST_DOMAIN_WEIGHT_FLOOR,
    BEST_MAX_CADT_ROWS,
    BEST_MIN_DOMAIN_SCORE,
    DEFAULT_AUGMENTED_PROJECT_CSV,
    DEFAULT_HUMAN_PROJECT_CSV,
    build_agency_training_frame,
    build_agency_node_allocation_summary,
    build_agency_specific_training_frame,
    build_cadt_source_report,
    create_split_bundle,
    fit_and_save_artifacts,
    prepare_agency_specific_cadt_frames,
    prepare_standard_frames,
    write_frame,
)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--agency-data-mode",
        choices=["default", "agency-specific-cadt-v1"],
        default="default",
    )
    parser.add_argument("--agency-nodes-per-agency", type=int, default=1)
    parser.add_argument("--human-project-csv", type=Path, default=DEFAULT_HUMAN_PROJECT_CSV)
    parser.add_argument("--augmented-project-csv", type=Path, default=DEFAULT_AUGMENTED_PROJECT_CSV)
    parser.add_argument("--test-size", type=float, default=0.2)
    parser.add_argument("--val-size", type=float, default=0.2)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--min-domain-score", type=float, default=BEST_MIN_DOMAIN_SCORE)
    parser.add_argument("--cadt-weight", type=float, default=BEST_CADT_WEIGHT)
    parser.add_argument("--domain-weight-floor", type=float, default=BEST_DOMAIN_WEIGHT_FLOOR)
    parser.add_argument("--max-cadt-rows", type=int, default=BEST_MAX_CADT_ROWS)
    parser.add_argument("--cadt-class-balance", action="store_true", default=BEST_CADT_CLASS_BALANCE)
    parser.add_argument("--cadt-participation-rate", type=float, default=BEST_CADT_PARTICIPATION_RATE)
    parser.add_argument("--cadt-sample-seed", type=int, default=42)
    args = parser.parse_args()

    root = Path(__file__).resolve().parents[1]
    data_dir = root / "data"
    data_dir.mkdir(exist_ok=True)

    if args.agency_data_mode == "agency-specific-cadt-v1":
        prepared = prepare_agency_specific_cadt_frames(
            min_domain_score=args.min_domain_score,
            cadt_weight=args.cadt_weight,
            domain_weight_floor=args.domain_weight_floor,
            max_cadt_rows=args.max_cadt_rows,
            cadt_class_balance=args.cadt_class_balance,
            cadt_participation_rate=args.cadt_participation_rate,
            cadt_sample_seed=args.cadt_sample_seed,
        )
        agency_train_df, manifest_df = build_agency_specific_training_frame(prepared["train"])
        train_name = "agency_specific_cadt_v1_global_train.csv"
        val_name = "agency_specific_cadt_v1_global_val.csv"
        test_name = "agency_specific_cadt_v1_global_test.csv"
        manifest_name = "agency_specific_cadt_v1_client_manifest.csv"
        preproc_name = "agency_specific_cadt_v1_preprocess.joblib"
        mapping_name = "agency_specific_cadt_v1_label_mapping.json"
        summary_name = "agency_specific_cadt_v1_split_summary.json"
        allocation_summary_name = "agency_specific_cadt_node_allocation_summary_v1.csv"
    else:
        split_bundle = create_split_bundle(
            human_project_csv=args.human_project_csv,
            augmented_project_csv=args.augmented_project_csv,
            test_size=args.test_size,
            val_size_within_train=args.val_size,
            seed=args.seed,
        )
        prepared = prepare_standard_frames(
            split_bundle=split_bundle,
            min_domain_score=args.min_domain_score,
            cadt_weight=args.cadt_weight,
            domain_weight_floor=args.domain_weight_floor,
            max_cadt_rows=args.max_cadt_rows,
            cadt_class_balance=args.cadt_class_balance,
            cadt_participation_rate=args.cadt_participation_rate,
            cadt_sample_seed=args.cadt_sample_seed,
        )
        agency_train_df, manifest_df = build_agency_training_frame(prepared["train"])
        train_name = "agency_global_train.csv"
        val_name = "agency_global_val.csv"
        test_name = "agency_global_test.csv"
        manifest_name = "agency_client_manifest.csv"
        preproc_name = "agency_preprocess.joblib"
        mapping_name = "agency_label_mapping.json"
        summary_name = "agency_split_summary.json"
        allocation_summary_name = None

    val_df = prepared["val"]
    test_df = prepared["test"]

    write_frame(agency_train_df, data_dir / train_name)
    write_frame(val_df, data_dir / val_name)
    write_frame(test_df, data_dir / test_name)
    write_frame(manifest_df, data_dir / manifest_name)
    fit_and_save_artifacts(agency_train_df, data_dir, preproc_name, mapping_name)
    build_cadt_source_report(prepared["summary"], data_dir / summary_name)
    if allocation_summary_name is not None:
        allocation_summary = build_agency_node_allocation_summary(
            agency_train_df,
            nodes_per_agency=args.agency_nodes_per_agency,
            seed=args.seed,
        )
        write_frame(allocation_summary, data_dir / allocation_summary_name)

    print("Saved:")
    print(f"- data/{train_name}")
    print(f"- data/{val_name}")
    print(f"- data/{test_name}")
    print(f"- data/{preproc_name}")
    print(f"- data/{mapping_name}")
    print(f"- data/{manifest_name}")
    print(f"- data/{summary_name}")
    if allocation_summary_name is not None:
        print(f"- data/{allocation_summary_name}")
    print(f"Agency train rows: {len(agency_train_df):,} | Val rows: {len(val_df):,} | Test rows: {len(test_df):,}")


if __name__ == "__main__":
    main()
