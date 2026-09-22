"""Bind a frozen selected model to explicit human-training lineage."""
from __future__ import annotations
import argparse
from pathlib import Path
import pandas as pd
from carbon_fl_xgboost.teacher_ablations import create_teacher_package

parser = argparse.ArgumentParser()
parser.add_argument("--teacher-type", choices=["centralized_human_only", "agency_local_human_only", "federated_human_only"], required=True)
parser.add_argument("--agency", choices=["calyx", "bezero", "sylvera"])
parser.add_argument("--frozen-artifact", type=Path, required=True)
parser.add_argument("--preprocessor", type=Path, required=True)
parser.add_argument("--human-training-csv", type=Path, required=True)
parser.add_argument("--seed", type=int, required=True)
parser.add_argument("--output-directory", type=Path, required=True)
args = parser.parse_args()
path = create_teacher_package(teacher_type=args.teacher_type, agency=args.agency,
    frozen_artifact=args.frozen_artifact, preprocessor_path=args.preprocessor,
    human_training=pd.read_csv(args.human_training_csv, low_memory=False), seed=args.seed,
    output_directory=args.output_directory)
print(path)
