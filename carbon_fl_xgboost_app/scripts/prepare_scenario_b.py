"""Create a versioned Scenario B bundle without loading final-test data."""
from __future__ import annotations
import argparse
from pathlib import Path
import pandas as pd
from carbon_fl_xgboost.cadt_filtering import load_cadt_filtering_config
from carbon_fl_xgboost.sample_weighting import load_sample_weight_config
from carbon_fl_xgboost.scenario_b import build_scenario_b_frames, load_scenario_b_config, write_scenario_b_bundle
from carbon_fl_xgboost.feature_schema import REPO_ROOT

parser = argparse.ArgumentParser()
parser.add_argument("--scenario-a-bundle", type=Path, required=True)
parser.add_argument("--cadt-predictions", type=Path, required=True)
parser.add_argument("--teacher-lineage", type=Path, required=True)
parser.add_argument("--frozen-teacher", type=Path, required=True)
parser.add_argument("--preprocessor", type=Path, required=True)
parser.add_argument("--filter-config", type=Path, required=True)
parser.add_argument("--weight-config", type=Path, required=True)
parser.add_argument("--output-directory", type=Path, required=True)
parser.add_argument("--config", type=Path, default=REPO_ROOT / "configs/scenario_b_cadt_augmented_v2.json")
args = parser.parse_args()
scenario_config = load_scenario_b_config(args.config)
clients, validation, manifest, audit = build_scenario_b_frames(scenario_a_bundle=args.scenario_a_bundle,
    cadt_predictions=pd.read_csv(args.cadt_predictions, low_memory=False), teacher_lineage_path=args.teacher_lineage,
    frozen_teacher_artifact=args.frozen_teacher, filtering_config=load_cadt_filtering_config(args.filter_config),
    weighting_config=load_sample_weight_config(args.weight_config), scenario_config=scenario_config)
paths = write_scenario_b_bundle(clients=clients, validation=validation, manifest=manifest, build_audit=audit,
    scenario_a_bundle=args.scenario_a_bundle, preprocessor_path=args.preprocessor,
    output_directory=args.output_directory, config=scenario_config)
for name, path in paths.items(): print(f"{name}: {path}")
