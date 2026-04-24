from __future__ import annotations

import argparse
from pathlib import Path

from step1_prepare_human_sources_v1 import run_step1
from step1_prepare_cadt_predicted_v1 import DEFAULT_INPUT as CADT_DEFAULT_INPUT
from step1_prepare_cadt_predicted_v1 import DEFAULT_OUTPUT as CADT_DEFAULT_OUTPUT
from step1_prepare_cadt_predicted_v1 import build_step1_frame
from step2_merge_human_sources_v1 import run_step2
from step2_merge_with_cadt_v1 import (
    OUTPUT_DUPLICATES,
    OUTPUT_MERGED,
    OUTPUT_PROJECT_FINAL,
    OUTPUT_SUMMARY,
    run_merge,
)
from step3_preprocess_supervisor_v1 import (
    build_linear_features,
    build_model_ready,
    build_tree_features,
    write_outputs,
)

import pandas as pd


STEP3_SUFFIX = "_with_cadt_v1"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run the full CADT-augmented Step 1 -> Step 3 pipeline.")
    parser.add_argument("--cadt-input", type=Path, default=CADT_DEFAULT_INPUT, help="Raw CADT prediction CSV path.")
    parser.add_argument(
        "--rebuild-human-base",
        action="store_true",
        help="Rebuild the human Step 1 and Step 2 base from the raw Calyx, BeZero, and Sylvera CSVs before adding CADT.",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    if not args.cadt_input.exists():
        raise FileNotFoundError(f"CADT input file not found: {args.cadt_input}")

    if args.rebuild_human_base:
        run_step1()
        run_step2()

    cadt_raw = pd.read_csv(args.cadt_input, low_memory=False)
    cadt_step1 = build_step1_frame(cadt_raw)
    cadt_step1.to_csv(CADT_DEFAULT_OUTPUT, index=False)

    merged, duplicate_df, summary_df, project_df = run_merge(cadt_step1_path=CADT_DEFAULT_OUTPUT)

    merged.to_csv(OUTPUT_MERGED, index=False)
    duplicate_df.to_csv(OUTPUT_DUPLICATES, index=False)
    summary_df.to_csv(OUTPUT_SUMMARY, index=False)
    project_df.to_csv(OUTPUT_PROJECT_FINAL, index=False)

    model_ready, methodology_mapping = build_model_ready(project_df)
    tree_features = build_tree_features(model_ready)
    linear_features, codebooks = build_linear_features(model_ready)
    codebooks["methodology"] = methodology_mapping
    step3_outputs = write_outputs(
        model_ready=model_ready,
        tree_features=tree_features,
        linear_features=linear_features,
        methodology_mapping=methodology_mapping,
        codebooks=codebooks,
        input_file=OUTPUT_PROJECT_FINAL,
        suffix=STEP3_SUFFIX,
    )

    print(f"CADT raw rows: {len(cadt_raw):,}")
    print(f"CADT step1 rows: {len(cadt_step1):,}")
    print(f"Merged rows: {len(merged):,}")
    print(f"Project-level rows: {len(project_df):,}")
    print("Step 2 outputs:")
    print(f"- {OUTPUT_MERGED}")
    print(f"- {OUTPUT_DUPLICATES}")
    print(f"- {OUTPUT_SUMMARY}")
    print(f"- {OUTPUT_PROJECT_FINAL}")
    print("Step 3 outputs:")
    for label, path in step3_outputs.items():
        print(f"- {label}: {path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
