#!/usr/bin/env python
from __future__ import annotations
import argparse
import json
from pathlib import Path
import pandas as pd
from carbon_fl_xgboost.cadt_federated_teacher import generate_cadt_predictions, load_teacher_config
from carbon_fl_xgboost.federated_teacher_calibration import TeacherCalibrationError
from carbon_fl_xgboost.feature_schema import REPO_ROOT

def main() -> None:
    parser=argparse.ArgumentParser(description="Generate CADT pseudo-labels with the frozen Scenario A global teacher.")
    parser.add_argument("--scenario-a-bundle",type=Path,required=True)
    parser.add_argument("--frozen-teacher",type=Path,required=True)
    parser.add_argument("--cadt-input",type=Path,default=REPO_ROOT/"Full_process/cadt_project_predictions.csv")
    parser.add_argument("--output-dir",type=Path,required=True)
    parser.add_argument("--config",type=Path,default=REPO_ROOT/"configs/cadt_federated_teacher_v2.json")
    args=parser.parse_args(); config=load_teacher_config(args.config)
    try:
        paths=generate_cadt_predictions(cadt_raw=pd.read_csv(args.cadt_input,low_memory=False),
            scenario_bundle=args.scenario_a_bundle.resolve(),frozen_teacher_artifact=args.frozen_teacher.resolve(),
            output_directory=args.output_dir.resolve(),repo_root=REPO_ROOT,config=config)
    except TeacherCalibrationError as error:
        if error.report is not None:
            diagnostic_path = args.output_dir.resolve().parent / f"{args.output_dir.name}_calibration_failure.json"
            if diagnostic_path.exists():
                raise FileExistsError(f"Refusing to overwrite calibration failure report: {diagnostic_path}") from error
            diagnostic_path.parent.mkdir(parents=True, exist_ok=True)
            diagnostic_path.write_text(
                json.dumps(error.report, indent=2, sort_keys=True, allow_nan=False) + "\n",
                encoding="utf-8",
            )
            print(f"calibration_failure_report: {diagnostic_path}")
        raise
    for name,path in paths.items(): print(f"{name}: {path}")
if __name__=="__main__": main()
