#!/usr/bin/env python
from __future__ import annotations
import argparse, json
from pathlib import Path
from carbon_fl_xgboost.experiment_execution_v2 import load_execution_config
from carbon_fl_xgboost.feature_schema import REPO_ROOT
from carbon_fl_xgboost.final_evaluation_v2 import evaluate_frozen_v2

parser = argparse.ArgumentParser(description="Explicit one-time final evaluation of a frozen v2 model.")
parser.add_argument("--config", type=Path, default=REPO_ROOT / "configs/experiment_execution_v2.json")
parser.add_argument("--frozen-artifact", type=Path, required=True)
parser.add_argument("--output-dir", type=Path, required=True)
parser.add_argument("--experiment-id", required=True,
    help="Unique stable label, for example centralized_xgboost or dirichlet_0_1_fedxgb_bagging")
parser.add_argument("--authorization-token", required=True)
args = parser.parse_args()
outputs = evaluate_frozen_v2(REPO_ROOT, load_execution_config(args.config),
    frozen_artifact=args.frozen_artifact.resolve(), output_directory=args.output_dir.resolve(),
    authorization_token=args.authorization_token, experiment_id=args.experiment_id)
print(json.dumps({key: str(value) for key, value in outputs.items()}, indent=2))
