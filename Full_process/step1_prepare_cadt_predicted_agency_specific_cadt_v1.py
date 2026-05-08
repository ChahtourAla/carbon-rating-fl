from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd

from step1_prepare_cadt_predicted_v1 import build_step1_frame


DEFAULT_RUNS = {
    "sylvera": {
        "input": Path("cadt_project_predictions_sylvera_agency_specific_cadt_v1.csv"),
        "output": Path("cadt_step1_schema_predicted_sylvera_agency_specific_cadt_v1.csv"),
    },
    "calyx": {
        "input": Path("cadt_project_predictions_calyx_agency_specific_cadt_v1.csv"),
        "output": Path("cadt_step1_schema_predicted_calyx_agency_specific_cadt_v1.csv"),
    },
    "bezero": {
        "input": Path("cadt_project_predictions_bezero_agency_specific_cadt_v1.csv"),
        "output": Path("cadt_step1_schema_predicted_bezero_agency_specific_cadt_v1.csv"),
    },
}

SUMMARY_OUTPUT = Path("cadt_agency_specific_step1_summary_v1.csv")
PRESERVED_METADATA_COLUMNS = [
    "pseudo_label_source_agency",
    "pseudo_label_model_type",
    "pseudo_label_version",
    "label_source_type",
    "previous_model_predicted_tier_global",
    "model_predicted_tier_num",
]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Convert agency-specific CADT prediction files into the common Step 1 schema."
    )
    parser.add_argument(
        "--agencies",
        nargs="+",
        default=list(DEFAULT_RUNS),
        choices=list(DEFAULT_RUNS),
        help="Subset of agency-specific CADT prediction files to convert.",
    )
    parser.add_argument(
        "--summary-output",
        type=Path,
        default=SUMMARY_OUTPUT,
        help="Summary CSV path.",
    )
    return parser.parse_args()


def class_distribution_as_json(series: pd.Series) -> str:
    counts = series.fillna("MISSING").astype(str).value_counts().sort_index().to_dict()
    return json.dumps(counts, sort_keys=True)


def convert_one(agency_key: str, input_path: Path, output_path: Path) -> dict[str, object]:
    if not input_path.exists():
        raise FileNotFoundError(f"Agency-specific CADT input file not found: {input_path}")

    source_df = pd.read_csv(input_path, low_memory=False)
    step1_df = build_step1_frame(source_df)

    for column in PRESERVED_METADATA_COLUMNS:
        if column in source_df.columns:
            step1_df[column] = source_df.loc[step1_df.index, column].values

    step1_df.to_csv(output_path, index=False)

    predicted_source_agencies = sorted(
        {str(value).strip() for value in step1_df.get("pseudo_label_source_agency", pd.Series(dtype=str)).dropna() if str(value).strip()}
    )
    label_source_types = sorted(
        {str(value).strip() for value in step1_df.get("label_source_type", pd.Series(dtype=str)).dropna() if str(value).strip()}
    )

    summary_row: dict[str, object] = {
        "agency": agency_key,
        "input_file": input_path.name,
        "output_file": output_path.name,
        "input_rows": int(len(source_df)),
        "step1_rows": int(len(step1_df)),
        "rows_dropped_missing_target": int(len(source_df) - len(step1_df)),
        "pseudo_label_source_agency_values": "|".join(predicted_source_agencies),
        "label_source_type_values": "|".join(label_source_types),
        "predicted_class_distribution": class_distribution_as_json(source_df["model_predicted_tier"]),
        "step1_target_tier_distribution": class_distribution_as_json(step1_df["target_tier"]),
    }
    return summary_row


def main() -> int:
    args = parse_args()

    summary_rows: list[dict[str, object]] = []
    for agency_key in args.agencies:
        run_config = DEFAULT_RUNS[agency_key]
        summary = convert_one(agency_key, run_config["input"], run_config["output"])
        summary_rows.append(summary)
        print(
            f"{agency_key:<7} input_rows={summary['input_rows']:,} "
            f"step1_rows={summary['step1_rows']:,} output={run_config['output']}"
        )

    summary_df = pd.DataFrame(summary_rows)
    summary_df.to_csv(args.summary_output, index=False)
    print(f"Saved summary: {args.summary_output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
