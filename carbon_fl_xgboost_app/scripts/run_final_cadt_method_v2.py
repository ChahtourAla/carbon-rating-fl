#!/usr/bin/env python
"""Prepare/train the frozen validation-selected final CADT policy on all seeds."""
from __future__ import annotations
import argparse, json
from pathlib import Path
import pandas as pd
from carbon_fl_xgboost.cadt_ablations import build_cadt_ablation_frames
from carbon_fl_xgboost.experiment_execution_v2 import load_execution_config
from carbon_fl_xgboost.feature_schema import REPO_ROOT
from carbon_fl_xgboost.federated_execution_v2 import run_scenario_b_v2
from carbon_fl_xgboost.scenario_b import load_scenario_b_config, write_scenario_b_bundle

parser = argparse.ArgumentParser()
parser.add_argument("--run-root", type=Path, required=True)
parser.add_argument("--selection", type=Path, required=True)
parser.add_argument("--execution-config", type=Path,
                    default=REPO_ROOT / "configs/experiment_execution_v2.json")
parser.add_argument("--scenario-a-root", type=Path)
parser.add_argument("--teacher-selection-root", type=Path)
parser.add_argument("--cadt-predictions-root", type=Path)
args = parser.parse_args(); run_root = args.run_root.resolve()
selection = json.loads(args.selection.read_text(encoding="utf-8"))
if selection.get("selection_source") != "human_validation_only" or selection.get("final_test_accessed") is not False:
    raise ValueError("Final CADT method requires a frozen validation-only threshold selection")
thresholds = selection["selected_thresholds"]
execution = load_execution_config(args.execution_config.resolve())
scenario_a_root = args.scenario_a_root.resolve() if args.scenario_a_root else run_root / "bundles" / "scenario_a"
teacher_selection_root = (args.teacher_selection_root.resolve() if args.teacher_selection_root
                          else run_root / "selection" / "federated_search")
predictions_root = args.cadt_predictions_root.resolve() if args.cadt_predictions_root else run_root / "cadt_predictions"
scenario = load_scenario_b_config(REPO_ROOT / "configs/scenario_b_cadt_augmented_v2.json")
outputs_by_seed = {}
for seed in execution["seeds"]:
    scenario_a = scenario_a_root / f"seed_{seed}"
    prediction_root = predictions_root / f"seed_{seed}"
    policy_path = teacher_selection_root / "agency" / "fedxgb_bagging" / f"seed_{seed}" / "selected_federated_policy.json"
    if policy_path.is_file():
        teacher = Path(json.loads(policy_path.read_text(encoding="utf-8"))["selected_candidate"]["frozen_artifact"])
    else:
        teacher = run_root / "selection" / "federated" / "agency" / "fedxgb_bagging" / f"seed_{seed}" / "frozen" / "frozen_configuration.json"
    preprocessor = REPO_ROOT / "metadata" / "preprocessing_artifacts" / "preprocessing_v2" / f"seed_{seed}" / "preprocessor.joblib"
    bundle = run_root / "bundles" / "cadt" / "final_confidence_reliability_aware" / f"seed_{seed}"
    training = run_root / "selection" / "cadt" / "final_confidence_reliability_aware" / f"seed_{seed}"
    frozen = training / "frozen" / "frozen_configuration.json"
    if frozen.is_file() and bundle.is_dir():
        outputs_by_seed[str(seed)] = str(frozen.resolve()); print(f"SKIP complete final method seed {seed}"); continue
    if bundle.exists() or training.exists(): raise FileExistsError(f"Incomplete final CADT output: {bundle} or {training}")
    clients, validation, manifest, audit, _ = build_cadt_ablation_frames(
        variant_id="final_confidence_reliability_aware", scenario_a_bundle=scenario_a,
        cadt_predictions=pd.read_csv(prediction_root / "cadt_federated_teacher_predictions.csv", low_memory=False),
        teacher_lineage_path=prediction_root / "teacher_lineage.json", frozen_teacher_artifact=teacher,
        selected_thresholds=thresholds, selection_source="human_validation_only", scenario_config=scenario)
    audit["summary"].update({"final_method": True, "selected_candidate_id": selection["selected_candidate_id"],
        "selected_thresholds": thresholds, "threshold_selection_artifact": str(args.selection.resolve())})
    write_scenario_b_bundle(clients=clients, validation=validation, manifest=manifest, build_audit=audit,
        scenario_a_bundle=scenario_a, preprocessor_path=preprocessor, output_directory=bundle, config=scenario)
    result = run_scenario_b_v2(REPO_ROOT, execution, seed=seed, strategy="fedxgb_bagging",
        scenario_b_bundle=bundle, output=training)
    outputs_by_seed[str(seed)] = str(result["frozen_configuration"].resolve())
manifest_path = run_root / "frozen_policies" / "final_cadt_method_manifest.json"
if manifest_path.exists(): raise FileExistsError(manifest_path)
manifest_path.write_text(json.dumps({"selection": str(args.selection.resolve()), "selected_thresholds": thresholds,
    "final_test_accessed": False, "frozen_artifacts": outputs_by_seed}, indent=2, sort_keys=True) + "\n", encoding="utf-8")
print(manifest_path)
