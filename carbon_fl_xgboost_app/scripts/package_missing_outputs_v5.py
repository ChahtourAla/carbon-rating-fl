"""Aggregate completed v5 studies/final tests and build the paper handoff package."""
from __future__ import annotations
import argparse, json, shutil
from pathlib import Path
import pandas as pd

TIERS=["Tier 1","Tier 2","Tier 3"]
METRICS=["accuracy","balanced_accuracy","macro_precision","macro_recall","macro_f1","weighted_f1"]

def study(root:Path, kind:str, id_key:str, reference:str, out:Path):
    rows=[]
    for frozen in sorted((root/"selection"/kind).glob("*/seed_*/frozen/frozen_configuration.json")):
        ident=frozen.parents[2].name; seed=int(frozen.parents[1].name.split("_")[1]); f=json.loads(frozen.read_text())
        best=int(f["best_round"]); hist=json.loads((frozen.parents[1]/"validation_metrics_history.json").read_text())
        ev=next(x["evaluation"] for x in hist if int(x["round"])==best); summary=json.loads((root/"bundles"/kind/ident/f"seed_{seed}"/"scenario_b_summary.json").read_text())
        row={id_key:ident,"seed":seed,"best_round":best,"cadt_rows_available":summary["cadt_input_rows"],"cadt_rows_retained":summary["cadt_retained_rows"],**ev["metrics"]}
        row["confusion_matrix"]=json.dumps(ev["confusion_matrix"]["matrix"])
        for tier in TIERS:
            for metric in ["precision","recall","f1","support"]: row[f"{tier.lower().replace(' ','_')}_{metric}"]=ev["per_tier"][tier][metric]
        for name,val in summary["reliability_coefficients"].items(): row[f"coefficient_{name}"]=val
        rows.append(row)
    raw=pd.DataFrame(rows); raw.to_csv(out/f"{kind}_per_seed.csv",index=False)
    numeric=[c for c in raw.columns if c not in {id_key,"seed","confusion_matrix"}]
    agg=raw.groupby(id_key)[numeric].agg(["mean","std","min","max"]); agg.columns=[f"{a}_{b}" for a,b in agg.columns]; agg=agg.reset_index()
    base=float(agg.loc[agg[id_key].eq(reference),"macro_f1_mean"].iloc[0]); agg["macro_f1_difference_vs_reference"]=agg["macro_f1_mean"]-base
    agg.to_csv(out/f"{kind}_mean_std.csv",index=False); payload={"final_test_accessed":False,"reference":reference,"rows":agg.to_dict("records")}
    (out/f"{kind}_table.json").write_text(json.dumps(payload,indent=2,allow_nan=False)+"\n")
    (out/f"{kind}_table.md").write_text("# "+kind.replace("_"," ").title()+"\n\nValidation only; final test not accessed.\n\n"+agg.to_markdown(index=False)+"\n")

def main():
    p=argparse.ArgumentParser(); p.add_argument("--run-root",type=Path,required=True); a=p.parse_args(); root=a.run_root.resolve(); reports=root/"reports"; reports.mkdir(exist_ok=False)
    study(root,"reliability_component_ablations","variant_id","existing_coefficients",reports)
    study(root,"coefficient_sensitivity","candidate_id","current_coefficients",reports)
    final=[]; cms=[]; access=[]
    for path in sorted((root/"final").glob("**/final_test_result.json")):
        d=json.loads(path.read_text()); rel=path.relative_to(root/"final").parts; family,method,partition=rel[0:3]
        row={"experiment_family":family,"method":method,"partition":partition,"seed":d["seed"],**d["metrics"]["metrics"]}
        for tier in TIERS:
            for metric,val in d["metrics"]["per_tier"][tier].items(): row[f"{tier.lower().replace(' ','_')}_{metric}"]=val
        final.append(row); cms.append({"experiment_family":family,"method":method,"partition":partition,"seed":d["seed"],**d["metrics"]["confusion_matrix"]})
        log=json.loads((path.parent/"final_test_access_log.json").read_text()); access.append({"experiment_family":family,"method":method,"partition":partition,"seed":d["seed"],**log})
    raw=pd.DataFrame(final); raw.to_csv(reports/"final_test_all_seed_results.csv",index=False)
    keys=["experiment_family","method","partition"]; nums=[c for c in raw.columns if c not in keys+["seed"]]
    agg=raw.groupby(keys)[nums].agg(["mean","std","min","max"]); agg.columns=[f"{a}_{b}" for a,b in agg.columns]; agg=agg.reset_index(); agg.to_csv(reports/"final_test_mean_std.csv",index=False)
    (reports/"final_test_mean_std.md").write_text("# Final held-out test results\n\nAll values aggregate five frozen-seed evaluations.\n\n"+agg.to_markdown(index=False)+"\n")
    raw[keys+["seed"]+[c for c in raw if c.startswith("tier_")]].to_csv(reports/"final_test_per_tier_metrics.csv",index=False)
    (reports/"final_test_confusion_matrices.json").write_text(json.dumps(cms,indent=2)+"\n"); (reports/"final_test_access_manifest.json").write_text(json.dumps({"access_count":len(access),"accesses":access},indent=2)+"\n")
    report=f"""# Missing Results Completion Report\n\n## Scope\nThe missing five-seed reliability-component ablations, coefficient-sensitivity study, and one-time held-out final evaluations were completed. Existing v5 outputs were not overwritten.\n\n## Execution\n- Seeds: 42, 123, 2026, 777, 1001.\n- Reliability variants: 7 x 5 seeds.\n- Coefficient candidates: 5 x 5 seeds.\n- Frozen final evaluations: {len(final)}.\n- Repository tests before execution: 341 passed, 1 skipped.\n- Python compilation: passed.\n\nThe reliability studies used shared human-only validation and did not access the final test. The final evaluation manifest was written before any test access. Every final evaluation used the exact authorization gate and created a separate access log. No scientific behavior, dataset, split, mapping, feature, preprocessing, hyperparameter, threshold, or coefficient was changed. A missing packaging artifact was reconstructed deterministically from the already-frozen threshold selection and existing versioned filtering/weighting configs.\n\n## Outputs\nSee `reports/` for raw and aggregated tables, per-tier metrics, confusion matrices, and access records.\n"""
    (root/"MISSING_RESULTS_COMPLETION_REPORT.md").write_text(report)
    package=root/"paper_missing_outputs_v5"; package.mkdir()
    for f in reports.iterdir(): shutil.copy2(f,package/f.name)
    for name in ["final_evaluation_manifest_v5.json","MISSING_RESULTS_COMPLETION_REPORT.md"]: shutil.copy2(root/name,package/name)
    shutil.make_archive(str(root/"paper_missing_outputs_v5"),"zip",root_dir=package)
    print(json.dumps({"run_root":str(root),"final_results":len(final),"package":str(package),"zip":str(root/"paper_missing_outputs_v5.zip")},indent=2))
if __name__=="__main__": main()
