"""Generate validation-only JSON/CSV/Markdown reliability-ablation tables."""
from __future__ import annotations
import argparse
import json
from pathlib import Path

from carbon_fl_xgboost.reliability_component_ablations import build_validation_comparison, write_validation_comparison

parser = argparse.ArgumentParser()
parser.add_argument("--result", type=Path, action="append", required=True,
    help="Repeat for each structured validation-only variant result JSON.")
parser.add_argument("--output-directory", type=Path, required=True)
args = parser.parse_args()
records = [json.loads(path.read_text(encoding="utf-8")) for path in args.result]
frame = build_validation_comparison(records)
for name, path in write_validation_comparison(frame, args.output_directory).items():
    print(f"{name}: {path}")
