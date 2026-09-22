"""Prepare one fixed coefficient candidate using a frozen validation-selected CADT policy."""
from __future__ import annotations
import argparse
import json
from pathlib import Path
import pandas as pd
from carbon_fl_xgboost.reliability_coefficient_sensitivity import resolve_coefficient_candidate
from carbon_fl_xgboost.reliability_component_ablations import validate_frozen_base_cadt_policy
from carbon_fl_xgboost.scenario_b import build_scenario_b_frames, load_scenario_b_config, write_scenario_b_bundle
from carbon_fl_xgboost.feature_schema import REPO_ROOT

parser = argparse.ArgumentParser()
parser.add_argument("--candidate", required=True)
parser.add_argument("--scenario-a-bundle", type=Path, required=True)
parser.add_argument("--cadt-predictions", type=Path, required=True)
parser.add_argument("--teacher-lineage", type=Path, required=True)
parser.add_argument("--frozen-teacher", type=Path, required=True)
parser.add_argument("--preprocessor", type=Path, required=True)
parser.add_argument("--frozen-cadt-policy", type=Path, required=True)
parser.add_argument("--output-directory", type=Path, required=True)
parser.add_argument("--scenario-config", type=Path, default=REPO_ROOT / "configs/scenario_b_cadt_augmented_v2.json")
args = parser.parse_args()
scenario_config = load_scenario_b_config(args.scenario_config)
base = validate_frozen_base_cadt_policy(json.loads(args.frozen_cadt_policy.read_text(encoding="utf-8")))
reliability = resolve_coefficient_candidate(args.candidate)
clients, validation, manifest, audit = build_scenario_b_frames(scenario_a_bundle=args.scenario_a_bundle,
    cadt_predictions=pd.read_csv(args.cadt_predictions, low_memory=False), teacher_lineage_path=args.teacher_lineage,
    frozen_teacher_artifact=args.frozen_teacher, filtering_config=base["filtering_config"],
    weighting_config=base["weighting_config"], reliability_config=reliability,
    scenario_config=scenario_config)
audit["summary"].update({"coefficient_sensitivity_candidate": args.candidate,
    "selection_source": "shared_human_only_validation", "final_test_accessed": False})
paths = write_scenario_b_bundle(clients=clients, validation=validation, manifest=manifest,
    build_audit=audit, scenario_a_bundle=args.scenario_a_bundle,
    preprocessor_path=args.preprocessor, output_directory=args.output_directory,
    config=scenario_config)
for name, path in paths.items(): print(f"{name}: {path}")
