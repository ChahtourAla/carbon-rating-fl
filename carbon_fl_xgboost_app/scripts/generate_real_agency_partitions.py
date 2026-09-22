"""Build immutable Calyx/BeZero/Sylvera human-only partitions from a global group split."""
from __future__ import annotations
import argparse
from pathlib import Path
import pandas as pd
from carbon_fl_xgboost.real_agency_partitions import build_real_agency_partitions, write_real_agency_partitions

parser = argparse.ArgumentParser()
parser.add_argument("--human-rating-records", type=Path, required=True)
parser.add_argument("--human-projects", type=Path, required=True)
parser.add_argument("--split-registry", type=Path, required=True)
parser.add_argument("--seed", type=int, choices=[42, 123, 2026, 777, 1001])
parser.add_argument("--all-seeds", action="store_true")
parser.add_argument("--config", type=Path, default=None)
parser.add_argument("--output-directory", type=Path, required=True)
args = parser.parse_args()
if args.all_seeds == (args.seed is not None):
    parser.error("select exactly one of --seed or --all-seeds")
from carbon_fl_xgboost.real_agency_partitions import load_real_agency_partition_config
policy = load_real_agency_partition_config(args.config.resolve()) if args.config else load_real_agency_partition_config()
if args.output_directory.exists():
    raise FileExistsError(f"Refusing to overwrite real-agency version: {args.output_directory}")
args.output_directory.mkdir(parents=True, exist_ok=False)
ratings = pd.read_csv(args.human_rating_records, low_memory=False)
projects = pd.read_csv(args.human_projects, low_memory=False)
registry = pd.read_csv(args.split_registry, low_memory=False)
seeds = policy["seeds"] if args.all_seeds else [args.seed]
for seed in seeds:
    result = build_real_agency_partitions(ratings, projects, registry, seed=seed, config=policy)
    clients, observations, audit, agency_summary, summary = result
    for name, path in write_real_agency_partitions(clients=clients, observations=observations,
            multi_agency_audit=audit, agency_summary=agency_summary, summary=summary,
            output_directory=args.output_directory / f"seed_{seed}", config=policy).items(): print(f"seed_{seed} {name}: {path}")
