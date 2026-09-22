from __future__ import annotations

import hashlib
import json
from pathlib import Path

import pandas as pd

from carbon_fl_xgboost.feature_schema import load_feature_schema
from carbon_fl_xgboost.preprocessing import (
    fit_approved_seed_preprocessor,
    load_preprocessing_config,
    save_preprocessor_bundle,
)

REPO_ROOT = Path(__file__).resolve().parents[2]
CONFIG = REPO_ROOT / "configs/preprocessing_v2.json"


def test_all_approved_seeds_fit_train_only_transform_holdouts_and_pass_leakage(tmp_path):
    config = load_preprocessing_config(CONFIG)
    schema = load_feature_schema(REPO_ROOT / config["feature_schema_reference"])
    projects = pd.read_csv(REPO_ROOT / config["projects_file"], low_memory=False)
    assignments = pd.read_csv(REPO_ROOT / config["split_registry"], low_memory=False)
    for seed in config["seeds"]:
        fitted, leakage, audit = fit_approved_seed_preprocessor(
            projects,
            assignments,
            seed=seed,
            feature_schema=schema,
            config=config,
        )
        assert audit["fit_row_count"] == 1916
        assert audit["validation_row_count"] == 480
        assert audit["test_row_count"] == 599
        assert audit["fitted_state_unchanged_after_evaluation_transforms"]
        assert not leakage["configured_feature_findings"]
        assert not leakage["raw_predictive_findings"]
        assert not leakage["preprocessor_input_findings"]
        assert not leakage["encoded_feature_findings"]
        assert leakage["raw_source_findings"]
        path = save_preprocessor_bundle(
            fitted,
            seed=seed,
            output_root=tmp_path,
            artifact_version="v2",
            config=config,
            leakage_audit=leakage,
            transformation_audit=audit,
        )
        hashes = json.loads((path / "artifact_hashes.json").read_text())["files"]
        for name, digest in hashes.items():
            assert hashlib.sha256((path / name).read_bytes()).hexdigest() == digest
