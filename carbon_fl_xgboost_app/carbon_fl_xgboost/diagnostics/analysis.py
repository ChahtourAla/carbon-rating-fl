from __future__ import annotations

import itertools
import json
import warnings

import numpy as np
import pandas as pd
from sklearn.metrics import cohen_kappa_score, confusion_matrix

from ..centralized_baselines import load_baseline_config
from ..experiment_execution_v2 import load_development_frames
from ..preprocessing import prepare_project_feature_frame
from ..cadt_federated_teacher import build_cadt_feature_frame
from ..federated_teacher_calibration import apply_class_scaling
from .common import ROOT, read, write, metrics, aligned, validate_predictions, NOTE
from .data import reference_entry, frozen_probabilities


def bootstrap(left, right=None, repetitions=1000, seed=619):
    classes=validate_predictions(left)
    if left.seed.nunique()!=1 or left.split.nunique()!=1:
        raise ValueError("Bootstrap requires one seed and one split; do not pool overlapping runs")
    if right is not None:left,right=aligned(left,right)
    y=left.true_label.to_numpy(int);a=left.predicted_label.to_numpy(int)
    b=None if right is None else right.predicted_label.to_numpy(int)
    def scores(truth,pred):
        # Constant class set, zero-division=0, including classes absent in a draw.
        cm=np.bincount(classes*truth+pred,minlength=classes*classes).reshape(classes,classes)
        denom=cm.sum(0)+cm.sum(1)
        f=np.divide(2*cm.diagonal(),denom,out=np.zeros(classes,float),where=denom>0)
        return np.array([f.mean(),f[0]])
    rng=np.random.default_rng(seed);draws=[]
    for _ in range(repetitions):
        idx=rng.integers(0,len(y),len(y))
        score=scores(y[idx],a[idx])
        if b is not None:score-=scores(y[idx],b[idx])
        draws.append(score)
    point=scores(y,a)-(scores(y,b) if b is not None else 0)
    ci=np.quantile(draws,[.025,.975],axis=0)
    return [{"metric":name,"estimate":float(point[j]),"ci_low":float(ci[0,j]),"ci_high":float(ci[1,j]),
             "repetitions":repetitions,"bootstrap_seed":seed,"projects":len(y),"paired":b is not None,
             "interval":"percentile project bootstrap, conditional on fitted predictions", "zero_division":0}
            for j,name in enumerate(["macro_f1","tier_1_f1"])]


def agreement(ratings,output):
    r=ratings[["match_group_id","agency","target_tier_num"]].copy()
    r["target_tier_num"]=pd.to_numeric(r.target_tier_num).astype(int)
    counts=r.groupby(["match_group_id","agency"]).target_tier_num.nunique()
    conflicts=counts[counts>1].reset_index()[["match_group_id","agency"]]
    conflicts.to_csv(output/"same_agency_conflicts.csv",index=False)
    good=r.merge(conflicts.assign(conflict=True),on=["match_group_id","agency"],how="left")
    good=good.loc[good.conflict.isna()].drop_duplicates(["match_group_id","agency"])
    wide=good.pivot(index="match_group_id",columns="agency",values="target_tier_num")
    rows=[]
    for a,b in itertools.combinations(sorted(wide.columns),2):
        f=wide[[a,b]].dropna();x,y=f[a].astype(int),f[b].astype(int)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            k=cohen_kappa_score(x,y,labels=[1,2,3]);wk=cohen_kappa_score(x,y,labels=[1,2,3],weights="linear")
        rows.append({"agency_a":a,"agency_b":b,"overlap":len(f),"agreement":float((x==y).mean()),
            "disagreement":float((x!=y).mean()),"adjacent":int((abs(x-y)==1).sum()),"extreme":int((abs(x-y)==2).sum()),
            "cohen_kappa":float(k) if np.isfinite(k) else None,"linear_weighted_kappa":float(wk) if np.isfinite(wk) else None})
        pd.DataFrame(confusion_matrix(x,y,labels=[1,2,3]),index=[1,2,3],columns=[1,2,3]).to_csv(output/f"agreement_{a}_{b}.csv")
    complete=wide.dropna()
    fleiss=None
    if len(complete):
        counts=np.stack([(complete.to_numpy()==c).sum(1) for c in [1,2,3]],axis=1)
        n=counts.sum(1)
        if not (n==3).all():raise ValueError("Three-rater table must have exactly three ratings")
        observed=((counts**2).sum(1)-3).mean()/6
        expected=((counts.sum(0)/(3*len(counts)))**2).sum()
        if expected<1:fleiss=float((observed-expected)/(1-expected))
    pd.DataFrame(rows).to_csv(output/"agreement.csv",index=False)
    write(output/"agreement.json",{"pairs":rows,"three_agency_complete_projects":len(complete),"fleiss_kappa":fleiss,
          "scope":"Pre-consensus matched records; identical same-agency duplicates collapsed; conflicting agency/project pairs excluded.",
          "original_scale_comparison":"Not comparable without harmonization", "performance_ceiling_inferred":False})


def source_inventory(config,output):
    ratings=pd.read_csv(ROOT/config["ratings"],low_memory=False)
    # Source meanings traced to step1_prepare_human_sources_v1.py and cadt_federated_teacher.py.
    fields={
      "registry_name":["registry_name","accreditorName","registry_name","registryOfOrigin/currentRegistry"],
      "country":["country_display/country","countryIso","country_iso2/country","country_raw"],
      "project_type":["project_type","creditType","project_type","sector"],
      "project_subtype":["project_type_display","sector","project_type_short","projectType"],
      "status":["project_workflow_state","rating_status","status","projectStatus"],
      "methodology":["methodology","unavailable","methodologies_json","methodology"],
      "start_date_like":["first_live_date/ghg_rating_updated_date","start_date/startDate","latest_assessment_date","validationDate/projectStatusDate"],
      "credits_amount_hint":["unavailable","credits_remaining","estimated_credits_supply","credits_amount_hint_raw"]}
    rows=[]
    for feature,sources in fields.items():
        for agency,source in zip(["calyx","bezero","sylvera","cadt"],sources):
            f=ratings.loc[ratings.agency.eq(agency)]
            missing=None
            if len(f):missing=float((f[feature].isna()|f[feature].astype(str).str.strip().str.lower().isin(["","missing","nan","none","null","unknown","n/a","na"])).mean())
            rows.append({"feature":feature,"agency":agency,"source_field":source,"missing_fraction":missing,
                "units":"Source-specific amount; common units unverified" if feature=="credits_amount_hint" else "source-specific date" if feature=="start_date_like" else "categorical",
                "pre_rating_availability":"unknown; no as-of availability audit",
                "workflow_proxy_risk":feature in ["status","start_date_like","credits_amount_hint"],
                "transformation":"year/month/quarter/dayofyear/missing flag" if feature=="start_date_like" else "numeric coercion, median" if feature=="credits_amount_hint" else "categorical encoding; methodology also missing flag"})
    pd.DataFrame(rows).to_csv(output/"feature_inventory.csv",index=False)
    schema=read(ROOT/"configs/feature_schema_v1.json")
    all_features=schema["included_numeric"]+schema["included_categorical"]
    missing_rows=[]
    for agency,g in ratings.groupby("agency"):
        prepared=prepare_project_feature_frame(g)
        for field in all_features:
            series=prepared[field]
            absent=series.isna()|series.astype(str).str.strip().str.lower().isin(["","missing","nan","none","null","unknown","n/a","na"])
            missing_rows.append({"agency":agency,"feature":field,"rows":len(g),"missing_fraction":float(absent.mean()),
                "scope":"source rating records; zero date sentinels are numeric values"})
    cadt=build_cadt_feature_frame(pd.read_csv(ROOT/config["reference_run"]/f"cadt_predictions/seed_{config['seeds'][0]}/cadt_federated_teacher_predictions.csv",low_memory=False))
    for field in all_features:
        series=cadt[field];absent=series.isna()|series.astype(str).str.strip().str.lower().isin(["","missing","nan","none","null","unknown","n/a","na"])
        missing_rows.append({"agency":"cadt","feature":field,"rows":len(cadt),"missing_fraction":float(absent.mean()),"scope":"auxiliary features before filtering"})
    pd.DataFrame(missing_rows).to_csv(output/"all_feature_missingness.csv",index=False)
    write(output/"feature_inventory_notes.json",{"type_equals_subtype":"Binary equality of prepared type/subtype values",
          "missingness_scope":"pre-consensus source rating records; CADT source missingness unavailable in this table, see CADT diagnostics",
          "date_missing":"1 on parse failure; calendar components zero on failure"})


def search_budgets(config,output):
    execution=read(ROOT/config["execution_config"])
    central=load_baseline_config(ROOT/execution["centralized_selection"])
    federated=read(ROOT/execution["federated_candidate_config"])
    write(output/"exact_search_catalogues.json",{"centralized_resolved":central,"federated":federated,
          "fixed_diagnostic_policy":config["training"],"note":"Equal candidate counts do not imply equal capacity or compute. Runtime not inferred."})
    rows=[]
    for name,items in central["models"].items():
        for item in items:rows.append({"family":name,"candidate_count":len(items),"candidate":json.dumps(item,sort_keys=True),"selection":"human validation Macro-F1"})
    for key,value in federated.items():
        if isinstance(value,list) and value and isinstance(value[0],dict):
            for item in value:rows.append({"family":"federated:"+key,"candidate_count":len(value),"candidate":json.dumps(item,sort_keys=True),"selection":"human validation Macro-F1"})
    pd.DataFrame(rows).to_csv(output/"search_candidates.csv",index=False)
    ref=ROOT/config["reference_run"]
    chosen=[]
    for entry in read(ref/"final_evaluation_manifest_v7.json")["configurations"]:
        f=read(entry["frozen_configuration"])
        chosen.append({"family":entry["experiment_family"],"method":entry["method"],"seed":entry["seed"],
            "configuration":json.dumps(f.get("trial_config",{}),sort_keys=True),"measured_runtime_seconds":None})
    pd.DataFrame(chosen).to_csv(output/"reference_selected_settings.csv",index=False)


def teacher_diagnostics(config,seed,output):
    ref=ROOT/config["reference_run"]
    raw=pd.read_csv(ref/f"cadt_predictions/seed_{seed}/cadt_federated_teacher_predictions.csv",low_memory=False)
    report=read(ref/f"cadt_predictions/seed_{seed}/calibration_selection_report.json")
    selected=report["selected_candidate"]
    entry=reference_entry(config,seed,"agency_federation","fedxgb_bagging")
    _,val=load_development_frames(ROOT,read(ROOT/config["execution_config"]),seed)
    rawval=frozen_probabilities(entry,val);scaled=apply_class_scaling(rawval,selected["class_factors"])
    result={"seed":seed,"validation_raw":metrics(val.y_encoded,rawval.argmax(1),3),
            "validation_scaled":metrics(val.y_encoded,scaled.argmax(1),3),"scaling":selected,"cadt_rows":len(raw)}
    for name,prefix in [("raw","federated_raw_probability_tier_"),("scaled","pseudo_probability_tier_")]:
        prob=raw[[prefix+str(i) for i in [1,2,3]]].to_numpy(float)
        if not np.allclose(prob.sum(1),1,atol=1e-5):raise ValueError("Teacher probability mismatch")
        raw[name+"_entropy"]=-np.sum(prob*np.log(np.maximum(prob,1e-15)),axis=1)
        raw[name+"_confidence"]=prob.max(1)
        raw[name+"_margin"]=np.sort(prob,axis=1)[:,-1]-np.sort(prob,axis=1)[:,-2]
        result[name+"_tier_counts"]=np.bincount(prob.argmax(1),minlength=3).tolist()
    audit_path=ref/f"bundles/cadt/final_confidence_reliability_aware/seed_{seed}/cadt_filter_audit.csv"
    audit=pd.read_csv(audit_path,low_memory=False)
    audit.to_csv(output/"reference_filter_audit.csv",index=False)
    retention_report(audit,output,"reference")
    raw.to_csv(output/"teacher_distributions.csv",index=False)
    distribution=raw[[c for c in raw if c.endswith(("_entropy","_confidence","_margin"))]].describe(percentiles=[.1,.5,.9]).reset_index()
    distribution.to_csv(output/"teacher_quantiles.csv",index=False)
    result["cadt_correctness_known"]=False
    write(output/"teacher_quality.json",result)


def retention_report(frame,output,prefix="cadt"):
    """All rows must be present so denominators include rejected records."""
    f=frame.copy()
    if "retained" not in f:
        if "cadt_filter_status" in f:
            f["retained"]=f.cadt_filter_status.eq("retained")
        else:
            raise ValueError("Filter audit has no retention indicator")
    if f.retained.dtype!=bool:
        f["retained"]=f.retained.astype(str).str.lower().map({"true":True,"false":False})
        if f.retained.isna().any():raise ValueError("Unknown retention flags")
    rows=[]
    for col in ["pseudo_label","registry_name","project_type","domain_score"]:
        if col not in f:continue
        for value,g in f.groupby(col,dropna=False):
            rows.append({"field":col,"value":str(value),"input_rows":len(g),"retained_rows":int(g.retained.sum()),
                         "retention_rate":float(g.retained.mean())})
    pd.DataFrame(rows).to_csv(output/f"{prefix}_retention_groups.csv",index=False)
    reasons=next((c for c in ["rejection_reason","cadt_filter_rejection_reason"] if c in f),None)
    if reasons:
        f[reasons].fillna("none").value_counts().rename_axis("reason").reset_index(name="rows").to_csv(output/f"{prefix}_rejection_reasons.csv",index=False)
