"""Prepare one CADT ablation bundle; this command never reads the final test set."""
from __future__ import annotations
import argparse
import json
from pathlib import Path
import pandas as pd
from carbon_fl_xgboost.cadt_ablations import build_cadt_ablation_frames
from carbon_fl_xgboost.scenario_b import load_scenario_b_config, write_scenario_b_bundle
from carbon_fl_xgboost.feature_schema import REPO_ROOT

parser = argparse.ArgumentParser()
parser.add_argument("--variant", required=True)
parser.add_argument("--scenario-a-bundle", type=Path, required=True)
parser.add_argument("--cadt-predictions", type=Path, required=True)
parser.add_argument("--teacher-lineage", type=Path, required=True)
parser.add_argument("--frozen-teacher", type=Path, required=True)
parser.add_argument("--preprocessor", type=Path, required=True)
parser.add_argument("--output-directory", type=Path, required=True)
parser.add_argument("--selected-thresholds-json", type=Path)
parser.add_argument("--selection-source", choices=["human_validation_only"])
parser.add_argument("--scenario-config", type=Path, default=REPO_ROOT / "configs/scenario_b_cadt_augmented_v2.json")
args = parser.parse_args()
scenario_config = load_scenario_b_config(args.scenario_config)
thresholds = json.loads(args.selected_thresholds_json.read_text(encoding="utf-8")) if args.selected_thresholds_json else None
if thresholds and "selected_thresholds" in thresholds:
    if thresholds.get("selection_source") != "human_validation_only" or thresholds.get("final_test_accessed") is not False:
        raise ValueError("Selected CADT threshold artifact must prove validation-only selection")
    thresholds = thresholds["selected_thresholds"]
clients, validation, manifest, audit, resolved = build_cadt_ablation_frames(
    variant_id=args.variant, scenario_a_bundle=args.scenario_a_bundle,
    cadt_predictions=pd.read_csv(args.cadt_predictions, low_memory=False),
    teacher_lineage_path=args.teacher_lineage, frozen_teacher_artifact=args.frozen_teacher,
    selected_thresholds=thresholds, selection_source=args.selection_source,
    scenario_config=scenario_config)
paths = write_scenario_b_bundle(clients=clients, validation=validation, manifest=manifest,
    build_audit=audit, scenario_a_bundle=args.scenario_a_bundle,
    preprocessor_path=args.preprocessor, output_directory=args.output_directory,
    config=scenario_config)
for name, path in paths.items():
    print(f"{name}: {path}")
