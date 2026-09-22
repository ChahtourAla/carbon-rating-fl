"""Aggregate all five coefficient candidates using validation Macro-F1 only."""
from __future__ import annotations
import argparse
import json
from pathlib import Path
from carbon_fl_xgboost.reliability_coefficient_sensitivity import (build_sensitivity_validation_table,
    write_sensitivity_validation_results)

parser = argparse.ArgumentParser()
parser.add_argument("--result", type=Path, action="append", required=True)
parser.add_argument("--output-directory", type=Path, required=True)
args = parser.parse_args()
records = [json.loads(path.read_text(encoding="utf-8")) for path in args.result]
frame = build_sensitivity_validation_table(records)
for name, path in write_sensitivity_validation_results(frame, args.output_directory).items(): print(f"{name}: {path}")
