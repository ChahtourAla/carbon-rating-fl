"""Fit one versioned preprocessing artifact from a human-training table only."""
from __future__ import annotations
import argparse
from pathlib import Path
import pandas as pd
from carbon_fl_xgboost.preprocessing import fit_human_training_preprocessor, save_preprocessor_bundle

def main() -> int:
    parser=argparse.ArgumentParser()
    parser.add_argument("--human-training-csv",type=Path,required=True)
    parser.add_argument("--seed",type=int,required=True,choices=[42,123,2026,777,1001])
    parser.add_argument("--artifact-version",required=True)
    parser.add_argument("--output-root",type=Path,default=Path(__file__).resolve().parents[2]/"metadata"/"preprocessing_artifacts")
    args=parser.parse_args()
    frame=pd.read_csv(args.human_training_csv,low_memory=False)
    fitted=fit_human_training_preprocessor(frame,split_role="human_training")
    output=save_preprocessor_bundle(fitted,seed=args.seed,output_root=args.output_root,artifact_version=args.artifact_version)
    print(output)
    return 0
if __name__=="__main__": raise SystemExit(main())
