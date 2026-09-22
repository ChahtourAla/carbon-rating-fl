"""Apply a versioned CADT filter and save retained plus row-level audit outputs."""
from __future__ import annotations
import argparse
from pathlib import Path
import pandas as pd
from carbon_fl_xgboost.cadt_filtering import load_cadt_filtering_config, write_cadt_filter_outputs

parser = argparse.ArgumentParser()
parser.add_argument("--input-csv", type=Path, required=True)
parser.add_argument("--config", type=Path, required=True)
parser.add_argument("--output-directory", type=Path, required=True)
args = parser.parse_args()
paths = write_cadt_filter_outputs(pd.read_csv(args.input_csv, low_memory=False), args.output_directory,
    load_cadt_filtering_config(args.config))
for name, path in paths.items(): print(f"{name}: {path}")
