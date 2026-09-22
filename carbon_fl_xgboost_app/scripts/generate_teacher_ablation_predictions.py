"""Generate one isolated CADT pseudo-label file from one packaged teacher."""
from __future__ import annotations
import argparse
from pathlib import Path
import pandas as pd
from carbon_fl_xgboost.teacher_ablations import generate_ablation_predictions

parser = argparse.ArgumentParser()
parser.add_argument("--teacher-package", type=Path, required=True)
parser.add_argument("--cadt-csv", type=Path, required=True)
parser.add_argument("--output-directory", type=Path, required=True)
args = parser.parse_args()
paths = generate_ablation_predictions(package_path=args.teacher_package,
    cadt_raw=pd.read_csv(args.cadt_csv, low_memory=False), output_directory=args.output_directory)
for name, path in paths.items(): print(f"{name}: {path}")
