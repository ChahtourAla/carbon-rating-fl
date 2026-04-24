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
    build_cadt_source_report,
    create_split_bundle,
    fit_and_save_artifacts,
    prepare_standard_frames,
    write_frame,
)


def main() -> None:
    parser = argparse.ArgumentParser()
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
    val_df = prepared["val"]
    test_df = prepared["test"]

    write_frame(agency_train_df, data_dir / "agency_global_train.csv")
    write_frame(val_df, data_dir / "agency_global_val.csv")
    write_frame(test_df, data_dir / "agency_global_test.csv")
    write_frame(manifest_df, data_dir / "agency_client_manifest.csv")
    fit_and_save_artifacts(agency_train_df, data_dir, "agency_preprocess.joblib", "agency_label_mapping.json")
    build_cadt_source_report(prepared["summary"], data_dir / "agency_split_summary.json")

    print("Saved:")
    print("- data/agency_global_train.csv")
    print("- data/agency_global_val.csv")
    print("- data/agency_global_test.csv")
    print("- data/agency_preprocess.joblib")
    print("- data/agency_label_mapping.json")
    print("- data/agency_client_manifest.csv")
    print("- data/agency_split_summary.json")
    print(f"Agency train rows: {len(agency_train_df):,} | Val rows: {len(val_df):,} | Test rows: {len(test_df):,}")


if __name__ == "__main__":
    main()
