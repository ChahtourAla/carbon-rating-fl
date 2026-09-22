"""Materialize all five predefined coefficient candidates without running models."""
from __future__ import annotations
import argparse
from pathlib import Path
from carbon_fl_xgboost.reliability_coefficient_sensitivity import save_candidate_configurations

parser = argparse.ArgumentParser()
parser.add_argument("--output-directory", type=Path, required=True)
args = parser.parse_args()
for candidate, path in save_candidate_configurations(args.output_directory).items():
    print(f"{candidate}: {path}")
