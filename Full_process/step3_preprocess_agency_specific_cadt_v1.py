from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd

from step3_preprocess_supervisor_v1 import (
    DROPPED_FEATURES,
    MISSING_TOKEN,
    UNKNOWN_ORDINAL,
    UNKNOWN_TOKEN,
    build_linear_features,
    build_model_ready,
    build_tree_features,
)


DEFAULT_RUNS = {
    "sylvera": {
        "input": Path("step2_project_level_sylvera_with_own_cadt_agency_specific_cadt_v1.csv"),
        "model_ready": Path("step3_model_ready_sylvera_with_own_cadt_agency_specific_cadt_v1.csv"),
        "tree_features": Path("step3_features_tree_sylvera_with_own_cadt_agency_specific_cadt_v1.csv"),
        "linear_features": Path("step3_features_linear_nn_sylvera_with_own_cadt_agency_specific_cadt_v1.csv"),
        "methodology_mapping": Path("step3_methodology_ordinal_mapping_sylvera_with_own_cadt_agency_specific_cadt_v1.csv"),
        "category_codebooks": Path("step3_category_codebooks_sylvera_with_own_cadt_agency_specific_cadt_v1.json"),
        "summary": Path("step3_preprocessing_summary_sylvera_with_own_cadt_agency_specific_cadt_v1.json"),
    },
    "calyx": {
        "input": Path("step2_project_level_calyx_with_own_cadt_agency_specific_cadt_v1.csv"),
        "model_ready": Path("step3_model_ready_calyx_with_own_cadt_agency_specific_cadt_v1.csv"),
        "tree_features": Path("step3_features_tree_calyx_with_own_cadt_agency_specific_cadt_v1.csv"),
        "linear_features": Path("step3_features_linear_nn_calyx_with_own_cadt_agency_specific_cadt_v1.csv"),
        "methodology_mapping": Path("step3_methodology_ordinal_mapping_calyx_with_own_cadt_agency_specific_cadt_v1.csv"),
        "category_codebooks": Path("step3_category_codebooks_calyx_with_own_cadt_agency_specific_cadt_v1.json"),
        "summary": Path("step3_preprocessing_summary_calyx_with_own_cadt_agency_specific_cadt_v1.json"),
    },
    "bezero": {
        "input": Path("step2_project_level_bezero_with_own_cadt_agency_specific_cadt_v1.csv"),
        "model_ready": Path("step3_model_ready_bezero_with_own_cadt_agency_specific_cadt_v1.csv"),
        "tree_features": Path("step3_features_tree_bezero_with_own_cadt_agency_specific_cadt_v1.csv"),
        "linear_features": Path("step3_features_linear_nn_bezero_with_own_cadt_agency_specific_cadt_v1.csv"),
        "methodology_mapping": Path("step3_methodology_ordinal_mapping_bezero_with_own_cadt_agency_specific_cadt_v1.csv"),
        "category_codebooks": Path("step3_category_codebooks_bezero_with_own_cadt_agency_specific_cadt_v1.json"),
        "summary": Path("step3_preprocessing_summary_bezero_with_own_cadt_agency_specific_cadt_v1.json"),
    },
}

MASTER_SUMMARY = Path("step3_agency_specific_cadt_preprocessing_summary_v1.csv")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run the supervisor-compliant Step 3 preprocessing on the three agency-specific CADT-augmented branches."
    )
    parser.add_argument(
        "--agencies",
        nargs="+",
        default=list(DEFAULT_RUNS),
        choices=list(DEFAULT_RUNS),
        help="Subset of agency branches to preprocess.",
    )
    parser.add_argument(
        "--summary-output",
        type=Path,
        default=MASTER_SUMMARY,
        help="Path for the combined preprocessing summary CSV.",
    )
    return parser.parse_args()


def write_single_outputs(
    *,
    agency: str,
    config: dict[str, Path],
    source_df: pd.DataFrame,
    model_ready: pd.DataFrame,
    tree_features: pd.DataFrame,
    linear_features: pd.DataFrame,
    methodology_mapping: dict[str, int],
    codebooks: dict[str, dict[str, int]],
) -> dict[str, object]:
    model_ready.to_csv(config["model_ready"], index=False)
    tree_features.to_csv(config["tree_features"], index=False)
    linear_features.to_csv(config["linear_features"], index=False)

    methodology_df = pd.DataFrame(
        [(UNKNOWN_TOKEN, UNKNOWN_ORDINAL)] + sorted(methodology_mapping.items(), key=lambda item: item[1]),
        columns=["methodology", "methodology_ordinal"],
    )
    methodology_df.to_csv(config["methodology_mapping"], index=False)

    with open(config["category_codebooks"], "w", encoding="utf-8") as handle:
        json.dump(codebooks, handle, indent=2, sort_keys=True)

    summary_payload = {
        "agency": agency,
        "input_file": str(config["input"]),
        "rows_input": int(len(source_df)),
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
            "mapping_file": str(config["methodology_mapping"]),
            "missing_token": MISSING_TOKEN,
            "missing_value": methodology_mapping[MISSING_TOKEN],
            "unknown_token": UNKNOWN_TOKEN,
            "unknown_value": UNKNOWN_ORDINAL,
        },
        "target_encoding": {"final_tier_values": [1, 2, 3], "y_encoded_values": [0, 1, 2]},
        "outputs": {key: str(value) for key, value in config.items() if key != "input"},
    }
    with open(config["summary"], "w", encoding="utf-8") as handle:
        json.dump(summary_payload, handle, indent=2, sort_keys=True)

    return summary_payload


def process_one_agency(agency: str, config: dict[str, Path]) -> tuple[dict[str, object], list[str], list[str], list[str]]:
    if not config["input"].exists():
        raise FileNotFoundError(f"Input file not found for {agency}: {config['input']}")

    source_df = pd.read_csv(config["input"], low_memory=False)
    model_ready, methodology_mapping = build_model_ready(source_df)
    tree_features = build_tree_features(model_ready)
    linear_features, codebooks = build_linear_features(model_ready)
    codebooks["methodology"] = methodology_mapping

    summary_payload = write_single_outputs(
        agency=agency,
        config=config,
        source_df=source_df,
        model_ready=model_ready,
        tree_features=tree_features,
        linear_features=linear_features,
        methodology_mapping=methodology_mapping,
        codebooks=codebooks,
    )

    row = {
        "agency": agency,
        "input_file": config["input"].name,
        "rows_input": int(len(source_df)),
        "rows_model_ready": int(len(model_ready)),
        "rows_tree_features": int(len(tree_features)),
        "rows_linear_features": int(len(linear_features)),
        "methodology_cardinality_excluding_missing": summary_payload["methodology_cardinality_excluding_missing"],
        "output_model_ready_file": config["model_ready"].name,
        "output_tree_features_file": config["tree_features"].name,
        "output_linear_features_file": config["linear_features"].name,
        "output_methodology_mapping_file": config["methodology_mapping"].name,
        "output_summary_file": config["summary"].name,
    }
    return row, model_ready.columns.tolist(), tree_features.columns.tolist(), linear_features.columns.tolist()


def main() -> int:
    args = parse_args()

    summary_rows: list[dict[str, object]] = []
    reference_model_ready_columns: list[str] | None = None
    reference_tree_columns: list[str] | None = None
    reference_linear_columns: list[str] | None = None

    for agency in args.agencies:
        summary_row, model_ready_columns, tree_columns, linear_columns = process_one_agency(agency, DEFAULT_RUNS[agency])

        if reference_model_ready_columns is None:
            reference_model_ready_columns = model_ready_columns
            reference_tree_columns = tree_columns
            reference_linear_columns = linear_columns

        summary_row["model_ready_columns_match_reference"] = model_ready_columns == reference_model_ready_columns
        summary_row["tree_feature_columns_match_reference"] = tree_columns == reference_tree_columns
        summary_row["linear_feature_columns_match_reference"] = linear_columns == reference_linear_columns
        summary_row["model_ready_column_count"] = len(model_ready_columns)
        summary_row["tree_feature_column_count"] = len(tree_columns)
        summary_row["linear_feature_column_count"] = len(linear_columns)
        summary_rows.append(summary_row)

        print(
            f"{agency:<7} input_rows={summary_row['rows_input']:,} "
            f"model_ready={summary_row['rows_model_ready']:,} "
            f"tree_cols={summary_row['tree_feature_column_count']} "
            f"linear_cols={summary_row['linear_feature_column_count']}"
        )

    summary_df = pd.DataFrame(summary_rows)
    summary_df.to_csv(args.summary_output, index=False)
    print(f"Saved summary: {args.summary_output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
