"""Fit all approved seed preprocessors from human training groups only."""
from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

from carbon_fl_xgboost.feature_schema import load_feature_schema
from carbon_fl_xgboost.preprocessing import (
    fit_approved_seed_preprocessor,
    load_preprocessing_config,
    save_preprocessor_bundle,
)

REPO_ROOT = Path(__file__).resolve().parents[2]

def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--config",
        type=Path,
        default=REPO_ROOT / "configs/preprocessing_v2.json",
    )
    args = parser.parse_args()
    config = load_preprocessing_config(args.config.resolve())
    schema = load_feature_schema(REPO_ROOT / config["feature_schema_reference"])
    projects = pd.read_csv(REPO_ROOT / config["projects_file"], low_memory=False)
    assignments = pd.read_csv(REPO_ROOT / config["split_registry"], low_memory=False)
    output_root = REPO_ROOT / config["output_root"]
    for seed in config["seeds"]:
        fitted, leakage, audit = fit_approved_seed_preprocessor(
            projects,
            assignments,
            seed=seed,
            feature_schema=schema,
            config=config,
        )
        path = save_preprocessor_bundle(
            fitted,
            seed=seed,
            output_root=output_root,
            artifact_version=config["artifact_version"],
            config=config,
            leakage_audit=leakage,
            transformation_audit=audit,
        )
        print(path)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
