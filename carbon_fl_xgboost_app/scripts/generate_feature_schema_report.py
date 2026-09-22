"""Generate a versioned dataset-by-dataset feature-schema validation report."""
from __future__ import annotations
import argparse,json
from pathlib import Path
import pandas as pd
from carbon_fl_xgboost.feature_schema import REPO_ROOT,build_schema_report
def main()->int:
 p=argparse.ArgumentParser(); p.add_argument("--version",required=True); p.add_argument("--output-root",type=Path,default=REPO_ROOT/"metadata"/"feature_schema_reports"); a=p.parse_args(); out=a.output_root/a.version
 if out.exists(): raise FileExistsError(f"Refusing to overwrite {out}")
 report=build_schema_report(REPO_ROOT); out.mkdir(parents=True)
 (out/"feature_schema_report.json").write_text(json.dumps(report,indent=2,sort_keys=True)+"\n",encoding="utf-8")
 pd.DataFrame([row for dataset in report["datasets"] for row in dataset["columns"]]).to_csv(out/"feature_columns.csv",index=False)
 print(json.dumps([{k:d[k] for k in ("dataset","stage","compatible","unknown_columns","missing_included_features","blocking_missing_features")} for d in report["datasets"]],indent=2)); return 0
if __name__=="__main__": raise SystemExit(main())
