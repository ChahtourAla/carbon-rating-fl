"""Generate an audited three-client Dirichlet partition without evaluation data access."""
from __future__ import annotations
import argparse
import json
from pathlib import Path
import pandas as pd
from carbon_fl_xgboost.controlled_dirichlet_partition import (ControlledDirichletPartitionError,
    build_controlled_dirichlet_partitions, write_controlled_dirichlet_partitions, write_failed_allocation_attempts)

parser = argparse.ArgumentParser()
parser.add_argument("--human-training-pool", type=Path, required=True)
parser.add_argument("--seed", type=int, required=True, choices=[42, 123, 2026, 777, 1001])
parser.add_argument("--alpha", type=float, required=True, choices=[1.0, 0.5, 0.1])
parser.add_argument("--control-context", type=Path, required=True,
    help="JSON hashes/references shared unchanged by IID and all Dirichlet runs.")
parser.add_argument("--output-directory", type=Path, required=True)
args = parser.parse_args()
try:
    clients, registry, client_summary, attempts, summary = build_controlled_dirichlet_partitions(
        pd.read_csv(args.human_training_pool, low_memory=False), seed=args.seed, alpha=args.alpha,
        control_context=json.loads(args.control_context.read_text(encoding="utf-8")))
    paths = write_controlled_dirichlet_partitions(clients=clients, assignment_registry=registry,
        client_summary=client_summary, attempts=attempts, summary=summary, output_directory=args.output_directory)
except ControlledDirichletPartitionError as error:
    paths = write_failed_allocation_attempts(error, args.output_directory, seed=args.seed, alpha=args.alpha)
    for name, path in paths.items(): print(f"{name}: {path}")
    raise SystemExit(f"Controlled Dirichlet partition failed: {error}") from error
for name, path in paths.items(): print(f"{name}: {path}")
