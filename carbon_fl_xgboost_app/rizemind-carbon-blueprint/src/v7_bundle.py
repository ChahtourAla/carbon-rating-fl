"""Portable, hash-locked V7 inputs. Never opens final-test feature records."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import xgboost as xgb

SEEDS = (42, 123, 2026, 777, 1001)
METHOD = "final_confidence_reliability_aware"
AGENCIES = ("calyx", "bezero", "sylvera")


def sha(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def read(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def write(path, value):
    Path(path).write_text(
        json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + "\n",
        encoding="utf-8",
    )


def verify(root, expected=None):
    root = Path(root)
    manifest_path = root / "manifest.json"
    if expected and sha(manifest_path) != expected:
        raise ValueError("V7 manifest hash mismatch")
    manifest = read(manifest_path)
    if manifest["seed"] not in SEEDS or manifest["method"] != METHOD:
        raise ValueError("Unsupported V7 experiment")
    for name, digest in manifest["files"].items():
        path = (root / name).resolve()
        if not path.is_relative_to(root.resolve()) or sha(path) != digest:
            raise ValueError(f"V7 input hash mismatch: {name}")
    return manifest


def human_only(frame):
    if (
        not frame["has_human_rating"].eq(1).all()
        or frame["has_cadt_predicted"].fillna(0).ne(0).any()
    ):
        raise ValueError("Validation must contain human records only")
    if not frame["split"].eq("validation").all() and not frame["split"].eq("val").all():
        raise ValueError("Validation split is not human validation")


class Bundle:
    def __init__(self, root, expected=None):
        self.root = Path(root)
        self.manifest = verify(root, expected)
        self.config = self.manifest["resolved_run_config"]
        self.params = self.config["params"]
        schema = read(self.root / "feature_schema.json")
        self.features = schema["included_numeric"] + schema["included_categorical"]
        self.preprocessor = joblib.load(self.root / "preprocessor.joblib")
        if list(self.preprocessor.feature_names_in_) != self.features:
            raise ValueError(
                "Feature schema order differs from the frozen training-fitted preprocessor"
            )

    def matrix(self, frame, weighted=False):
        labels = pd.to_numeric(frame["y_encoded"], errors="raise").to_numpy(dtype=int)
        if not set(labels).issubset({0, 1, 2}):
            raise ValueError("Invalid V7 label encoding")
        weights = (
            pd.to_numeric(frame["sample_weight"], errors="raise").to_numpy()
            if weighted
            else None
        )
        if weighted and (not np.isfinite(weights).all() or (weights <= 0).any()):
            raise ValueError("Invalid CADT weights")
        return xgb.DMatrix(
            self.preprocessor.transform(frame.loc[:, self.features]),
            label=labels,
            weight=weights,
        )

    def validation(self):
        frame = pd.read_csv(self.root / "shared_human_validation.csv", low_memory=False)
        human_only(frame)
        return self.matrix(frame)

    def client(self, partition):
        if partition not in range(3):
            raise ValueError("V7 has exactly three agency clients")
        frame = pd.read_csv(
            self.root / "clients" / f"{partition}_{AGENCIES[partition]}_train.csv",
            low_memory=False,
        )
        if not frame["split"].eq("train").all():
            raise ValueError("Non-training row in client bundle")
        validation = pd.read_csv(
            self.root / "shared_human_validation.csv", low_memory=False
        )
        if set(frame.project_group_id) & set(validation.project_group_id):
            raise ValueError("Training/validation project overlap")
        return self.matrix(frame, True), self.validation(), len(frame), len(validation)


def from_run_config(config):
    root = config.get("v7-bundle-root", "")
    if not root:
        raise ValueError(
            "Prepare V7 bundles and supply v7-bundle-root; legacy data is disabled"
        )
    expected = config.get("v7-manifest-sha256")
    if not expected or len(expected) != 64:
        raise ValueError("A pinned V7 manifest SHA-256 is required")
    return Bundle(root, expected)
