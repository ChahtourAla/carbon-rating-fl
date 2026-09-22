#!/usr/bin/env python
from __future__ import annotations
import argparse, json
from pathlib import Path
from carbon_fl_xgboost.cadt_threshold_selection_v2 import select_threshold_candidate
from carbon_fl_xgboost.feature_schema import REPO_ROOT
parser = argparse.ArgumentParser(description="Select declared CADT thresholds using validation metrics only.")
parser.add_argument("--candidate-manifest", type=Path, required=True)
parser.add_argument("--output", type=Path, required=True)
args = parser.parse_args()
print(json.dumps(select_threshold_candidate(REPO_ROOT, args.candidate_manifest, args.output), indent=2))
