#!/usr/bin/env python
"""Prepare/train every approved CADT threshold candidate on all five seeds."""
from __future__ import annotations
import argparse, json
from pathlib import Path
import pandas as pd
from carbon_fl_xgboost.cadt_ablations import build_cadt_ablation_frames
from carbon_fl_xgboost.cadt_threshold_selection_v2 import load_approved_threshold_catalog
from carbon_fl_xgboost.experiment_execution_v2 import load_execution_config
from carbon_fl_xgboost.feature_schema import REPO_ROOT
from carbon_fl_xgboost.federated_execution_v2 import run_scenario_b_v2
from carbon_fl_xgboost.scenario_b import load_scenario_b_config, write_scenario_b_bundle

def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-root", type=Path, required=True)
    parser.add_argument("--catalog", type=Path, default=REPO_ROOT / "configs/cadt_threshold_candidates_v1.json")
    parser.add_argument("--execution-config", type=Path,
                        default=REPO_ROOT / "configs/experiment_execution_v2.json")
    parser.add_argument("--scenario-a-root", type=Path,
                        help="Scenario A bundle root; defaults to <run-root>/bundles/scenario_a")
    parser.add_argument("--teacher-selection-root", type=Path,
                        help="Federated search root; defaults to <run-root>/selection/federated_search")
    parser.add_argument("--cadt-predictions-root", type=Path,
                        help="Prediction root; defaults to <run-root>/cadt_predictions")
    args = parser.parse_args(); run_root = args.run_root.resolve()
    catalog = load_approved_threshold_catalog(args.catalog.resolve())
    execution = load_execution_config(args.execution_config.resolve())
    scenario_a_root = (args.scenario_a_root.resolve() if args.scenario_a_root
                       else run_root / "bundles" / "scenario_a")
    teacher_selection_root = (args.teacher_selection_root.resolve() if args.teacher_selection_root
                              else run_root / "selection" / "federated_search")
    predictions_root = (args.cadt_predictions_root.resolve() if args.cadt_predictions_root
                        else run_root / "cadt_predictions")
    scenario = load_scenario_b_config(REPO_ROOT / "configs/scenario_b_cadt_augmented_v2.json")
    manifest_path = run_root / "frozen_policies" / "cadt_threshold_candidate_manifest.json"
    if manifest_path.exists(): raise FileExistsError(manifest_path)
    manifest = {"schema_version": "cadt_threshold_candidate_manifest_v2",
        "selection_source": "human_validation_only", "final_test_accessed": False,
        "seeds": catalog["seeds"], "catalog": str(args.catalog.resolve()), "candidates": []}
    for candidate in catalog["candidates"]:
        candidate_id, thresholds = candidate["candidate_id"], candidate["thresholds"]
        artifacts = {}
        for seed in catalog["seeds"]:
            scenario_a = scenario_a_root / f"seed_{seed}"
            prediction_root = predictions_root / f"seed_{seed}"
            policy_path = teacher_selection_root / "agency" / "fedxgb_bagging" / f"seed_{seed}" / "selected_federated_policy.json"
            if policy_path.is_file():
                teacher = Path(json.loads(policy_path.read_text(encoding="utf-8"))["selected_candidate"]["frozen_artifact"])
            else:
                teacher = run_root / "selection" / "federated" / "agency" / "fedxgb_bagging" / f"seed_{seed}" / "frozen" / "frozen_configuration.json"
            preprocessor = REPO_ROOT / "metadata" / "preprocessing_artifacts" / "preprocessing_v2" / f"seed_{seed}" / "preprocessor.joblib"
            bundle = run_root / "bundles" / "cadt_threshold_candidates" / candidate_id / f"seed_{seed}"
            training = run_root / "selection" / "cadt_threshold_candidates" / candidate_id / f"seed_{seed}"
            frozen = training / "frozen" / "frozen_configuration.json"
            if frozen.is_file() and bundle.is_dir():
                artifacts[str(seed)] = str(frozen.resolve()); print(f"SKIP complete {candidate_id} seed {seed}"); continue
            if training.exists():
                raise FileExistsError(f"Partial training output requires inspection: {training}")
            required_bundle_files = [bundle / "shared_human_validation.csv",
                bundle / "scenario_b_summary.json", bundle / "client_manifest.csv",
                *[bundle / "clients" / f"{client_id}_{agency}_train.csv"
                  for client_id, agency in enumerate(("calyx", "bezero", "sylvera"))]]
            if bundle.exists():
                missing = [str(path) for path in required_bundle_files if not path.is_file()]
                if missing:
                    raise FileExistsError(
                        f"Partial candidate bundle requires inspection; missing={missing}"
                    )
                print(f"RESUME training from complete bundle {candidate_id} seed {seed}")
            else:
                clients, validation, client_manifest, audit, _ = build_cadt_ablation_frames(
                    variant_id="final_confidence_reliability_aware", scenario_a_bundle=scenario_a,
                    cadt_predictions=pd.read_csv(prediction_root / "cadt_federated_teacher_predictions.csv", low_memory=False),
                    teacher_lineage_path=prediction_root / "teacher_lineage.json", frozen_teacher_artifact=teacher,
                    selected_thresholds=thresholds, selection_source="human_validation_only", scenario_config=scenario)
                audit["summary"].update({"threshold_candidate_id": candidate_id,
                    "threshold_candidate_rationale": candidate["rationale"], "selected_thresholds": thresholds})
                write_scenario_b_bundle(clients=clients, validation=validation, manifest=client_manifest,
                    build_audit=audit, scenario_a_bundle=scenario_a, preprocessor_path=preprocessor,
                    output_directory=bundle, config=scenario)
            outputs = run_scenario_b_v2(REPO_ROOT, execution, seed=seed, strategy="fedxgb_bagging",
                scenario_b_bundle=bundle, output=training)
            artifacts[str(seed)] = str(outputs["frozen_configuration"].resolve())
        manifest["candidates"].append({"candidate_id": candidate_id, "thresholds": thresholds,
            "rationale": candidate["rationale"], "frozen_artifacts": artifacts})
    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    manifest_path.write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(manifest_path)

if __name__ == "__main__": main()
