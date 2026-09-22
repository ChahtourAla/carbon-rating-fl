"""Prepare one reliability-component ablation without loading final-test data."""
from __future__ import annotations
import argparse
from pathlib import Path
import pandas as pd

import json
from carbon_fl_xgboost.reliability_component_ablations import (resolve_reliability_component_policy,
    validate_frozen_base_cadt_policy)
from carbon_fl_xgboost.scenario_b import build_scenario_b_frames, load_scenario_b_config, write_scenario_b_bundle
from carbon_fl_xgboost.feature_schema import REPO_ROOT

parser = argparse.ArgumentParser()
parser.add_argument("--variant", required=True)
parser.add_argument("--scenario-a-bundle", type=Path, required=True)
parser.add_argument("--cadt-predictions", type=Path, required=True)
parser.add_argument("--teacher-lineage", type=Path, required=True)
parser.add_argument("--frozen-teacher", type=Path, required=True)
parser.add_argument("--preprocessor", type=Path, required=True)
parser.add_argument("--frozen-cadt-policy", type=Path, required=True,
    help="Resolved Step-34 policy recording human-validation selection and no final-test access.")
parser.add_argument("--output-directory", type=Path, required=True)
parser.add_argument("--scenario-config", type=Path, default=REPO_ROOT / "configs/scenario_b_cadt_augmented_v2.json")
args = parser.parse_args()
scenario_config = load_scenario_b_config(args.scenario_config)

reliability = resolve_reliability_component_policy(args.variant)
base_cadt = validate_frozen_base_cadt_policy(json.loads(args.frozen_cadt_policy.read_text(encoding="utf-8")))
clients, validation, manifest, audit = build_scenario_b_frames(
    scenario_a_bundle=args.scenario_a_bundle,
    cadt_predictions=pd.read_csv(args.cadt_predictions, low_memory=False),
    teacher_lineage_path=args.teacher_lineage, frozen_teacher_artifact=args.frozen_teacher,
    filtering_config=base_cadt["filtering_config"], weighting_config=base_cadt["weighting_config"],
    reliability_config=reliability, scenario_config=scenario_config)
audit["summary"].update({"reliability_ablation_variant": args.variant,
    "selection_source": "shared_human_only_validation", "final_test_accessed": False})
paths = write_scenario_b_bundle(clients=clients, validation=validation, manifest=manifest,
    build_audit=audit, scenario_a_bundle=args.scenario_a_bundle,
    preprocessor_path=args.preprocessor, output_directory=args.output_directory,
    config=scenario_config)
for name, path in paths.items():
    print(f"{name}: {path}")
