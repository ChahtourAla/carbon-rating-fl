from __future__ import annotations

import copy
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import xgboost as xgb

from ..experiment_execution_v2 import load_development_frames, load_agency_training_frame
from ..cadt_federated_teacher import build_cadt_feature_frame
from ..cadt_fl_data import (MISSING_TOKEN, normalize_methodology, compute_cadt_reliability_audit,
                           load_cadt_reliability_config)
from ..cadt_filtering import filter_cadt_rows
from ..sample_weighting import apply_explicit_sample_weights
from ..scenario_b import _domain_audit_from_model_features
from ..federated_teacher_calibration import select_calibration, apply_class_scaling
from .common import ROOT, read, digest, write, predictions, metrics
from .modeling import balanced, encoders, assert_isolation


def reference_entry(config, seed, family, method):
    ref = ROOT/config["reference_run"]
    entries = read(ref/"final_evaluation_manifest_v7.json")["configurations"]
    found = [e for e in entries if e["seed"] == seed and e["experiment_family"] == family and e["method"] == method]
    if len(found) != 1:
        raise ValueError(f"Expected one frozen artifact for {family}/{method}/{seed}, got {len(found)}")
    e = found[0]
    for pathkey, hashkey in [("model_artifact","model_sha256"),("preprocessor","preprocessor_sha256")]:
        if digest(e[pathkey]) != e[hashkey]:
            raise ValueError(f"Changed reference {pathkey}")
    return e


def frozen_probabilities(entry, frame):
    pre = joblib.load(entry["preprocessor"])
    x = pre.transform(frame[list(pre.feature_names_in_)])
    path = Path(entry["model_artifact"])
    if path.suffix == ".joblib":
        model = joblib.load(path)
        if list(model.classes_) != [0,1,2]:
            raise ValueError("Frozen class order differs")
        return model.predict_proba(x)
    model = xgb.Booster(); model.load_model(path)
    return model.predict(xgb.DMatrix(x))


def binary_targets(ratings):
    """Map source labels before duplicate collapse, conflict detection and voting."""
    r = ratings.copy()
    r["binary_label"] = np.where(pd.to_numeric(r.target_tier_num).eq(1), 0, 1)
    per, audit = [], []
    for (pid, agency), group in r.groupby(["match_group_id","agency"], sort=True):
        labels = sorted(group.binary_label.unique())
        audit.append({"project_id":str(pid),"agency":agency,"records":len(group),"labels":labels,
                      "same_agency_conflict":len(labels)>1})
        if len(labels)==1:
            per.append({"project_id":str(pid),"agency":agency,"label":int(labels[0])})
    votes = pd.DataFrame(per)
    conflicts = {a["project_id"] for a in audit if a["same_agency_conflict"]}
    rows=[]
    for pid, group in votes.groupby("project_id"):
        counts=group.label.value_counts()
        resolved = pid not in conflicts and (len(counts)==1 or counts.iloc[0]>counts.iloc[1])
        rows.append({"project_id":pid,"resolved":resolved,"label":int(counts.index[0]) if resolved else None,
                     "votes":len(group),"reason":"resolved" if resolved else "tie_or_same_agency_conflict"})
    return pd.DataFrame(rows), pd.DataFrame(audit)


def prepare(config, spec, seed, output):
    execution = read(ROOT/config["execution_config"])
    human, validation = load_development_frames(ROOT,execution,seed)
    clients={a:load_agency_training_frame(ROOT,execution,seed,a)[0] for a in spec["agencies"]}
    registry=pd.read_csv(ROOT/execution["split_registry"])
    locked=registry.loc[registry.split_seed.eq(seed)&registry.split.eq("test"),"project_group_id"]
    if spec.get("exclude"):
        del clients[spec["exclude"]]
    if spec.get("match_removed"):
        removed=spec["match_removed"]
        total=sum(len(f) for f in clients.values())
        remaining=total-len(clients[removed])
        # Exactly match the reduced row budget; distribute draws proportionally.
        allocations={a:int(len(f)*remaining/total) for a,f in clients.items()}
        for a in sorted(clients)[:remaining-sum(allocations.values())]: allocations[a]+=1
        clients={a:f.sample(n=allocations[a],random_state=seed).copy() for a,f in clients.items()}
    if spec.get("resolved"):
        # One resolved project, one client, deterministic allocation among its agencies.
        eligible={str(pid):sorted(a for a,f in clients.items() if pid in set(f.project_group_id)) for pid in human.project_group_id}
        loads={a:0 for a in clients}; rows={a:[] for a in clients}
        for _,row in human.sort_values("project_group_id").iterrows():
            choices=eligible[str(row.project_group_id)]
            if not choices: raise ValueError("Resolved training project has no eligible agency")
            chosen=min(choices,key=lambda a:(loads[a],a)); rows[chosen].append(row);loads[chosen]+=1
        clients={a:pd.DataFrame(v).reset_index(drop=True) for a,v in rows.items()}
    classes=3
    if spec["target"] == "upper_vs_rest":
        targets,audit=binary_targets(pd.read_csv(ROOT/config["ratings"],low_memory=False))
        targets.to_csv(output/"binary_consensus.csv",index=False);audit.to_csv(output/"binary_source_audit.csv",index=False)
        mapping=targets.loc[targets.resolved].set_index("project_id").label.astype(int).to_dict()
        original_ids=set(human.project_group_id.astype(str))|set(validation.project_group_id.astype(str))|set(locked.astype(str))
        write(output/"mapping_population.json",{"original_split_cohort":len(original_ids),
              "newly_resolved_outside_original_cohort":sum(str(p) not in original_ids for p in mapping),
              "policy":"Upper original tier versus original tiers 2/3; remap before voting. Fixed original cohort only.",
              "class_order":["upper","other"],"six_class_supported":False})
        def resolved_frame(f):
            f=f.loc[f.project_group_id.astype(str).isin(mapping)].copy()
            f["y_encoded"]=f.project_group_id.astype(str).map(mapping).astype(int)
            return f
        validation=resolved_frame(validation); human=resolved_frame(human)
        # Preserve agency labels after collapse; consensus governs evaluation inclusion.
        for a,f in clients.items():
            f=f.loc[f.project_group_id.astype(str).isin(mapping)].copy()
            f["y_encoded"]=np.where(f.y_encoded.eq(0),0,1);clients[a]=f
        classes=2
    assert_isolation(clients,validation,locked)
    for f in clients.values(): f["sample_weight"]=balanced(f)
    reference=human
    if spec.get("scope")=="included_training_refit": reference=pd.concat(list(clients.values()),ignore_index=True)
    schema=read(ROOT/execution["feature_schema"])
    numeric=[c for c in schema["included_numeric"] if c not in spec["drop"]]
    categorical=[c for c in schema["included_categorical"] if c not in spec["drop"]]
    if spec["preprocessing"]=="reference":
        prep=joblib.load(ROOT/execution["preprocessing_root"]/f"seed_{seed}"/"preprocessor.joblib")
        local={a:prep for a in clients}
    else:
        local,prep=encoders(clients,reference,numeric,categorical,spec["preprocessing"],config["hash_bins"])
    if spec.get("cadt") and spec["cadt"]!="human":
        clients=augment(config,spec,seed,clients,validation,output)
    # Central union retains the already-computed per-agency weights and repeated rows.
    if spec["strategy"]=="central":
        combined=pd.concat(list(clients.values()),ignore_index=True)
        if spec["preprocessing"]=="hash_local":
            # One centralized participant fits its own imputer; shared evaluation uses zero fallback.
            local,_=encoders({"union":combined},reference,numeric,categorical,"hash_local",config["hash_bins"])
        else: local={"union":prep}
        clients={"union":combined}
    rows=[]
    for a,f in clients.items():
        aux=f.project_group_id.astype(str).str.startswith("cadt::")
        rows.append({"client":a,"rows":len(f),"unique_projects":f.project_group_id.nunique(),
            "human_rows":int((~aux).sum()),"auxiliary_rows":int(aux.sum()),
            "human_weight":float(f.loc[~aux,"sample_weight"].sum()),"auxiliary_weight":float(f.loc[aux,"sample_weight"].sum()),
            **{f"class_{c}_rows":int(f.y_encoded.eq(c).sum()) for c in range(classes)}})
        f[["project_group_id","y_encoded","split","sample_weight"]].to_csv(output/f"training_{a}.csv",index=False)
    allrows=pd.concat(list(clients.values()),ignore_index=True)
    write(output/"training_summary.json",{"clients":rows,"rows":len(allrows),"unique_projects":int(allrows.project_group_id.nunique()),
          "repeated_project_rows":len(allrows)-int(allrows.project_group_id.nunique()),
          "conflicting_project_labels":int(allrows.groupby("project_group_id").y_encoded.nunique().gt(1).sum()),
          "preprocessing":spec["preprocessing"],"preparation_scope":spec.get("scope","reference_training"),
          "global_identity_and_target_registry_retained":True,
          "evaluation_imputation":"fixed_zero" if spec["preprocessing"]=="hash_local" else "shared_training",
          "classes":classes,"validation_rows":len(validation)})
    return clients,validation,local,prep,classes


def augment(config,spec,seed,clients,validation,output):
    ref=ROOT/config["reference_run"]
    raw=pd.read_csv(ref/f"cadt_predictions/seed_{seed}/cadt_federated_teacher_predictions.csv",low_memory=False)
    if config.get("smoke_mode"): raw=raw.head(config["smoke"]["cadt_rows"]).copy()
    cadt=build_cadt_feature_frame(raw).reset_index(drop=True)
    for col in raw:
        if col not in cadt: cadt[col]=raw[col].reset_index(drop=True)
    teacher_hash=str(raw.pseudo_label_teacher_model_sha256.iloc[0])
    raw_teacher_prob=raw[[f"federated_raw_probability_tier_{c}" for c in [1,2,3]]].to_numpy(float)
    if spec["cadt"]=="central_teacher":
        e=reference_entry(config,seed,"centralized","xgboost");teacher_hash=e["model_sha256"]
        valprob=frozen_probabilities(e,validation);cp=frozen_probabilities(e,cadt);raw_teacher_prob=cp.copy()
        policy=read(ROOT/"configs/cadt_federated_teacher_v4.json")["calibration"]
        cp,report=select_calibration(valprob,validation.y_encoded.to_numpy(),cp,policy)
        write(output/"central_teacher_scaling.json",report)
        adjusted_val=apply_class_scaling(valprob,report["selected_candidate"]["class_factors"])
        write(output/"augmentation_teacher_quality.json",{"validation_raw":metrics(validation.y_encoded,valprob.argmax(1),3),
              "validation_scaled":metrics(validation.y_encoded,adjusted_val.argmax(1),3),"teacher_hash":teacher_hash,
              "teacher_type":"centralized_human_only","cadt_label_accuracy_known":False})
        cadt["pseudo_label"]=[f"Tier {x+1}" for x in cp.argmax(1)]
        cadt["pseudo_label_confidence"]=cp.max(1)
        sortedp=np.sort(cp,axis=1);cadt["pseudo_label_margin"]=sortedp[:,-1]-sortedp[:,-2]
        for c in range(3):cadt[f"pseudo_probability_tier_{c+1}"]=cp[:,c]
        cadt["pseudo_label_teacher_model_sha256"]=teacher_hash
        cadt["pseudo_label_source"]="diagnostic_centralized_teacher"
        cadt["label_source_type"]="centralized_teacher_pseudo_label"
        cadt=cadt.drop(columns=[c for c in cadt if c.startswith("federated_raw_probability_")])
    selected_prob=cadt[[f"pseudo_probability_tier_{c}" for c in [1,2,3]]].to_numpy(float)
    for c in range(3):cadt[f"teacher_raw_probability_tier_{c+1}"]=raw_teacher_prob[:,c]
    for name,prob in [("teacher_raw",raw_teacher_prob),("teacher_scaled",selected_prob)]:
        cadt[name+"_entropy"]=-np.sum(prob*np.log(np.maximum(prob,1e-15)),axis=1)
        cadt[name+"_confidence"]=prob.max(1)
        ordered=np.sort(prob,axis=1);cadt[name+"_margin"]=ordered[:,-1]-ordered[:,-2]
    pooled=pd.concat(list(clients.values()),ignore_index=True)
    domain=_domain_audit_from_model_features(pooled,cadt)
    for col in domain:cadt[col]=domain[col].to_numpy()
    methods={normalize_methodology(v) for v in pooled.methodology}-{MISSING_TOKEN}
    normalized=cadt.methodology.map(normalize_methodology)
    cadt["methodology_ordinal"]=np.where(normalized.eq(MISSING_TOKEN),0,np.where(normalized.isin(methods),1,-1))
    reliability=load_cadt_reliability_config()
    if spec["cadt"]=="equal":
        for v in reliability["components"].values():v["coefficient"]=0.2
        reliability["policy_id"]="diagnostic_equal_coefficients"
    audit=compute_cadt_reliability_audit(cadt,reliability)
    for col in audit:cadt[col]=audit[col].to_numpy()
    policy=copy.deepcopy(read(ref/"frozen_policies/resolved_final_cadt_policy.json"))
    if spec["cadt"] in {"raw","confidence"}:
        for k in policy["filtering_config"]["thresholds"]:policy["filtering_config"]["thresholds"][k]=None
        if spec["cadt"]=="confidence":policy["filtering_config"]["thresholds"]["minimum_teacher_confidence"]=0.6
        w=policy["weighting_config"]["cadt"];w["global_influence_factor"]=1.0
        for k in ["class_distribution_adjustment","domain_similarity","teacher_confidence","reliability"]:w[k]["enabled"]=False
    kept,filter_audit,summary=filter_cadt_rows(cadt,policy["filtering_config"])
    filter_audit.to_csv(output/"cadt_filter_audit.csv",index=False)
    write(output/"cadt_policy.json",{"filter":policy["filtering_config"],"weights":policy["weighting_config"],
          "reliability":reliability,"teacher_hash":teacher_hash,"summary":summary,
          "fraction":spec.get("fraction",1.0),"mass_policy":spec.get("mass","natural")})
    kept["y_encoded"]=kept.pseudo_label.str.extract(r"(\d+)")[0].astype(int)-1
    kept["project_group_id"]="cadt::"+kept.cadt_record_id.astype(str)
    kept["split"]="train"
    def allocate(aux):
        loads={a:0 for a in clients};indices={a:[] for a in clients}
        for idx,row in aux.sort_values("cadt_record_id").iterrows():
            eligible=[a for a,f in clients.items() if row.y_encoded in set(f.y_encoded)]
            if not eligible:raise ValueError("Unsupported auxiliary class")
            chosen=min(eligible,key=lambda a:(loads[a],list(clients).index(a)))
            indices[chosen].append(idx);loads[chosen]+=1
        result={}
        for a,h in clients.items():
            combined=pd.concat([h,aux.loc[indices[a]]],ignore_index=True,sort=False)
            mask=~combined.project_group_id.astype(str).str.startswith("cadt::")
            result[a]=apply_explicit_sample_weights(combined,human_mask=mask,cadt_mask=~mask,config=policy["weighting_config"])[0]
        return result
    full=allocate(kept)
    fraction=spec.get("fraction",1.0)
    if fraction<1:
        kept=kept.sort_values("cadt_record_id").sample(frac=fraction,random_state=seed).copy()
        result=allocate(kept)
        if spec.get("mass")=="fixed_mass":
            # Fixed global auxiliary mass; intentionally outside the original per-row cap.
            def mass(d):return sum(f.loc[f.project_group_id.str.startswith("cadt::"),"sample_weight"].sum() for f in d.values())
            before,after=mass(full),mass(result)
            if after==0 and before>0:raise ValueError("Cannot preserve auxiliary mass with zero sampled rows")
            factor=before/after if after else 1.0
            for f in result.values():f.loc[f.project_group_id.str.startswith("cadt::"),"sample_weight"]*=factor
            write(output/"mass_override.json",{"factor":factor,"original_auxiliary_mass":float(before),
                  "cap_override":True,"reason":"Volume sensitivity holding global auxiliary mass fixed; not original policy."})
    else:result=full
    retained=set(kept.cadt_record_id.astype(str))
    cadt["retained"]=cadt.cadt_record_id.astype(str).isin(retained)
    cadt.to_csv(output/"cadt_diagnostics.csv",index=False)
    allocations=[]
    for a,f in result.items():
        aux=f.loc[f.project_group_id.str.startswith("cadt::")]
        allocations.extend({"client":a,"project_id":r.project_group_id,"label":int(r.y_encoded),"sample_weight":float(r.sample_weight)} for r in aux.itertuples())
    pd.DataFrame(allocations,columns=["client","project_id","label","sample_weight"]).to_csv(output/"cadt_allocation.csv",index=False)
    return result
