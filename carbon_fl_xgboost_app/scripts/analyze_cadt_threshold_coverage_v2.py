#!/usr/bin/env python
"""Report candidate retention before any validation-based threshold selection."""
from __future__ import annotations
import argparse, json
from pathlib import Path
import pandas as pd
from carbon_fl_xgboost.cadt_threshold_selection_v2 import load_approved_threshold_catalog
from carbon_fl_xgboost.feature_schema import REPO_ROOT

parser=argparse.ArgumentParser()
parser.add_argument("--run-root",type=Path,required=True)
parser.add_argument("--catalog",type=Path,default=REPO_ROOT/"configs/cadt_threshold_candidates_v1.json")
parser.add_argument("--output-dir",type=Path,required=True)
args=parser.parse_args(); output=args.output_dir.resolve()
if output.exists(): raise FileExistsError(output)
catalog=load_approved_threshold_catalog(args.catalog.resolve()); rows=[]
for seed in catalog["seeds"]:
    path=args.run_root.resolve()/"bundles"/"cadt"/"human_raw_cadt"/f"seed_{seed}"/"cadt_filter_audit.csv"
    frame=pd.read_csv(path,low_memory=False)
    for candidate in catalog["candidates"]:
        t=candidate["thresholds"]
        mask=(frame["pseudo_label_confidence"]>=t["minimum_teacher_confidence"])
        mask&=(frame["pseudo_label_margin"]>=t["minimum_prediction_margin"])
        mask&=(frame["cadt_reliability_score"]>=t["minimum_reliability"])
        rows.append({"candidate_id":candidate["candidate_id"],"seed":seed,"available_rows":len(frame),
            "retained_rows":int(mask.sum()),"retained_fraction":float(mask.mean()),**t})
result=pd.DataFrame(rows); output.mkdir(parents=True,exist_ok=False)
result.to_csv(output/"threshold_candidate_coverage.csv",index=False)
(output/"threshold_candidate_coverage.json").write_text(json.dumps(result.to_dict("records"),indent=2)+"\n",encoding="utf-8")
summary=result.groupby("candidate_id")["retained_fraction"].agg(["mean","std","min","max"]).reset_index()
(output/"threshold_candidate_coverage.md").write_text(summary.to_markdown(index=False)+"\n",encoding="utf-8")
print(output)
