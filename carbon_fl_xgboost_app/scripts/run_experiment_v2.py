#!/usr/bin/env python
from __future__ import annotations

import argparse
import json
from pathlib import Path

from carbon_fl_xgboost.experiment_execution_v2 import (
    load_execution_config,
    run_centralized_v2,
    run_local_v2,
)
from carbon_fl_xgboost.feature_schema import REPO_ROOT
from carbon_fl_xgboost.federated_execution_v2 import run_federated_v2, run_scenario_b_v2


def main() -> None:
    parser = argparse.ArgumentParser(description="Run approved-v2 validation-selection experiments.")
    parser.add_argument("--config", type=Path, default=REPO_ROOT / "configs/experiment_execution_v2.json")
    commands = parser.add_subparsers(dest="command", required=True)
    central = commands.add_parser("centralized")
    central.add_argument("--seed", type=int, required=True)
    central.add_argument("--model", required=True)
    central.add_argument("--output-dir", type=Path, required=True)
    local = commands.add_parser("local")
    local.add_argument("--seed", type=int, required=True)
    local.add_argument("--agency", required=True, choices=["calyx", "bezero", "sylvera"])
    local.add_argument("--output-dir", type=Path, required=True)
    federated = commands.add_parser("federated")
    federated.add_argument("--seed", type=int, required=True)
    federated.add_argument("--strategy", required=True, choices=["fedxgb_bagging", "fedxgb_cyclic"])
    federated.add_argument("--partition", required=True, choices=["agency", "iid", "dirichlet"])
    federated.add_argument("--alpha", type=float, choices=[1.0, 0.5, 0.1])
    federated.add_argument("--scenario-a-bundle", type=Path)
    federated.add_argument("--output-dir", type=Path, required=True)
    scenario_b = commands.add_parser("scenario-b")
    scenario_b.add_argument("--seed", type=int, required=True)
    scenario_b.add_argument("--strategy", required=True, choices=["fedxgb_bagging", "fedxgb_cyclic"])
    scenario_b.add_argument("--scenario-b-bundle", type=Path, required=True)
    scenario_b.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    config = load_execution_config(args.config.resolve())
    if args.command == "centralized":
        outputs = run_centralized_v2(
            REPO_ROOT, config, seed=args.seed, model=args.model, output=args.output_dir.resolve()
        )
    elif args.command == "local":
        outputs = run_local_v2(
            REPO_ROOT, config, seed=args.seed, agency=args.agency, output=args.output_dir.resolve()
        )
    elif args.command == "federated":
        if args.partition == "dirichlet" and args.alpha is None:
            parser.error("--alpha is required for --partition dirichlet")
        if args.partition != "dirichlet" and args.alpha is not None:
            parser.error("--alpha is only valid for --partition dirichlet")
        outputs = run_federated_v2(
            REPO_ROOT, config, seed=args.seed, strategy=args.strategy,
            partition=args.partition, alpha=args.alpha, output=args.output_dir.resolve(),
            scenario_a_bundle=args.scenario_a_bundle.resolve() if args.scenario_a_bundle else None,
        )
    else:
        outputs = run_scenario_b_v2(
            REPO_ROOT, config, seed=args.seed, strategy=args.strategy,
            scenario_b_bundle=args.scenario_b_bundle.resolve(), output=args.output_dir.resolve(),
        )
    print(json.dumps({key: str(value) for key, value in outputs.items()}, indent=2))


if __name__ == "__main__":
    main()
