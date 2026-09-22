"""Generate JSON, CSV, and Markdown feature reports without fitting anything."""
from __future__ import annotations
import argparse
from pathlib import Path
import pandas as pd
from carbon_fl_xgboost.feature_report import build_feature_report, discover_seed_metadata, load_feature_report_config, write_feature_report
from carbon_fl_xgboost.feature_schema import REPO_ROOT

def main() -> int:
    parser=argparse.ArgumentParser()
    parser.add_argument("--version",required=True)
    parser.add_argument("--config",type=Path,default=REPO_ROOT/"configs"/"feature_report_v1.json")
    parser.add_argument("--output-root",type=Path)
    args=parser.parse_args()
    config=load_feature_report_config(args.config)
    dataset_path=REPO_ROOT/config["dataset"]["path"]
    frame=pd.read_csv(dataset_path,low_memory=False)
    report=build_feature_report(frame,dataset_path=config["dataset"]["path"],dataset_source=config["dataset"]["source"],seed_metadata=discover_seed_metadata(config),config=config)
    output_root=args.output_root or REPO_ROOT/config["output_root"]
    print(write_feature_report(report,output_root,args.version))
    return 0
if __name__=="__main__": raise SystemExit(main())
