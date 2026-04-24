"""Build CADT-aware standard FL artifacts with human-only validation/test."""

from __future__ import annotations

import argparse
from pathlib import Path

from carbon_fl_xgboost.cadt_fl_data import (
    BEST_CADT_WEIGHT,
    BEST_DOMAIN_WEIGHT_FLOOR,
    BEST_MIN_DOMAIN_SCORE,
    DEFAULT_AUGMENTED_PROJECT_CSV,
    DEFAULT_HUMAN_PROJECT_CSV,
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
    )

    train_df = prepared["train"]
    val_df = prepared["val"]
    test_df = prepared["test"]

    write_frame(train_df, data_dir / "global_train.csv")
    write_frame(val_df, data_dir / "global_val.csv")
    write_frame(test_df, data_dir / "global_test.csv")
    fit_and_save_artifacts(train_df, data_dir, "preprocess.joblib", "label_mapping.json")
    build_cadt_source_report(prepared["summary"], data_dir / "split_summary.json")

    print("Saved:")
    print("- data/global_train.csv")
    print("- data/global_val.csv")
    print("- data/global_test.csv")
    print("- data/preprocess.joblib")
    print("- data/label_mapping.json")
    print("- data/split_summary.json")
    print(f"Train rows: {len(train_df):,} | Val rows: {len(val_df):,} | Test rows: {len(test_df):,}")


if __name__ == "__main__":
    main()
