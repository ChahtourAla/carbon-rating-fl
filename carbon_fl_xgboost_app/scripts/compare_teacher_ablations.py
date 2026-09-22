"""Compare isolated CADT pseudo-label outputs without creating an ensemble."""
from __future__ import annotations
import argparse
from pathlib import Path
from carbon_fl_xgboost.teacher_ablations import compare_teacher_predictions

parser = argparse.ArgumentParser()
parser.add_argument("--predictions", type=Path, nargs="+", required=True)
parser.add_argument("--output-directory", type=Path, required=True)
args = parser.parse_args()
paths = compare_teacher_predictions(args.predictions, args.output_directory)
for name, path in paths.items(): print(f"{name}: {path}")
