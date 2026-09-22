#!/usr/bin/env python
"""Run validation-only selection for one agency/seed; never load final-test features."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import joblib
import pandas as pd

from carbon_fl_xgboost.feature_schema import REPO_ROOT
from carbon_fl_xgboost.local_baselines import (
    build_agency_training_frame,
    build_shared_validation_frame,
    load_local_baseline_config,
    run_local_xgboost_selection,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--agency", required=True, choices=["calyx", "bezero", "sylvera"])
    parser.add_argument("--seed", required=True, type=int)
    parser.add_argument("--config", type=Path, default=REPO_ROOT / "configs/local_xgboost_baselines_v1.json")
    parser.add_argument("--preprocessor", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    config = load_local_baseline_config(args.config)
    if args.seed not in config["seeds"]:
        raise ValueError(f"Seed {args.seed} is not in the configured seed set")
    data = config["data_policy"]
    ratings_path = REPO_ROOT / data["human_ratings_path"]
    projects_path = REPO_ROOT / data["human_projects_path"]
    registry_path = REPO_ROOT / data["split_registry_root"] / "split_assignment_registry.csv"
    for path in (ratings_path, projects_path, registry_path, args.preprocessor):
        if not path.is_file():
            raise FileNotFoundError(path)
    ratings = pd.read_csv(ratings_path, low_memory=False)
    projects = pd.read_csv(projects_path, low_memory=False)
    registry = pd.read_csv(registry_path, low_memory=False)
    training, training_summary = build_agency_training_frame(
        ratings, projects, registry, agency=args.agency, seed=args.seed)
    validation = build_shared_validation_frame(projects, registry, seed=args.seed)
    seed_registry = registry.loc[pd.to_numeric(registry["split_seed"]).eq(args.seed)].copy()
    seed_registry["resolved_target_tier"] = seed_registry["resolved_target_tier"].astype(int)
    split_counts = {split: int(seed_registry["split"].eq(split).sum()) for split in ("train", "validation", "test")}
    class_distributions = {split: {f"Tier {tier}": int(((seed_registry["split"] == split) &
        (seed_registry["resolved_target_tier"] == tier)).sum()) for tier in (1, 2, 3)}
        for split in ("train", "validation", "test")}
    # A local run has an agency-specific train size/distribution; validation/test remain shared.
    split_counts["train"] = training_summary["training_examples"]
    class_distributions["train"] = training_summary["tier_distribution"]
    dataset_hash = hashlib.sha256(projects_path.read_bytes()).hexdigest()
    outputs = run_local_xgboost_selection(
        agency=args.agency, human_training=training, human_validation=validation,
        training_summary=training_summary, fitted_preprocessor=joblib.load(args.preprocessor),
        seed=args.seed, project_root=REPO_ROOT / "carbon_fl_xgboost_app",
        tuning_directory=args.output_dir.resolve(), dataset_version="human_only_project_dataset_v1",
        dataset_sha256=dataset_hash, protocol_version="experimental_protocol_v1",
        configuration_path=args.config.resolve().relative_to(REPO_ROOT).as_posix(),
        split_counts=split_counts, class_distributions=class_distributions,
        preprocessor_path=str(args.preprocessor.resolve()),
    )
    print(json.dumps({key: str(value) for key, value in outputs.items()}, indent=2))


if __name__ == "__main__":
    main()
