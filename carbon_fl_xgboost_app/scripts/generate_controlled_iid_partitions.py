"""Generate one immutable, three-client IID partition family from human training only."""
from __future__ import annotations
import argparse
from pathlib import Path
import pandas as pd
from carbon_fl_xgboost.controlled_iid_partition import build_controlled_iid_partitions, write_controlled_iid_partitions

parser = argparse.ArgumentParser()
parser.add_argument("--human-training-pool", type=Path, required=True)
parser.add_argument("--seed", type=int, required=True, choices=[42, 123, 2026, 777, 1001])
parser.add_argument("--output-directory", type=Path, required=True)
args = parser.parse_args()
clients, registry, summary = build_controlled_iid_partitions(
    pd.read_csv(args.human_training_pool, low_memory=False), seed=args.seed)
for name, path in write_controlled_iid_partitions(clients=clients, assignment_registry=registry,
        summary=summary, output_directory=args.output_directory).items():
    print(f"{name}: {path}")
