#!/usr/bin/env python
from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

from carbon_fl_xgboost.feature_schema import REPO_ROOT
from carbon_fl_xgboost.scenario_a import build_scenario_a_frames, load_scenario_a_config, write_scenario_a_bundle


def main() -> None:
    parser = argparse.ArgumentParser(description="Prepare a versioned, human-only Scenario A Flower bundle.")
    parser.add_argument("--seed", required=True, type=int)
    parser.add_argument("--preprocessor", required=True, type=Path)
    parser.add_argument("--output-dir", required=True, type=Path)
    parser.add_argument("--config", type=Path, default=REPO_ROOT / "configs/scenario_a_federated_human_only_v2.json")
    args = parser.parse_args()
    config = load_scenario_a_config(args.config)
    if args.seed not in config["seeds"]:
        raise ValueError(f"Seed {args.seed} is not configured")
    refs = config["data_references"]
    ratings = pd.read_csv(REPO_ROOT / refs["human_ratings"], low_memory=False)
    projects = pd.read_csv(REPO_ROOT / refs["human_projects"], low_memory=False)
    registry = pd.read_csv(REPO_ROOT / refs["split_registry"], low_memory=False)
    clients, validation, manifest = build_scenario_a_frames(ratings, projects, registry, seed=args.seed, config=config)
    paths = write_scenario_a_bundle(clients, validation, manifest, split_registry=registry,
        seed=args.seed, preprocessor_path=args.preprocessor.resolve(), output_directory=args.output_dir.resolve(), config=config)
    for name, path in paths.items():
        print(f"{name}: {path}")


if __name__ == "__main__":
    main()
