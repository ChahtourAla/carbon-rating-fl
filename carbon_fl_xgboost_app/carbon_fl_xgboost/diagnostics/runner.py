from __future__ import annotations

import argparse
import copy
import json
import os
import re
import sys
import textwrap
from importlib.metadata import version
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import xgboost as xgb

from ..final_evaluation_v2 import load_locked_test_frame
from ..output_layout import git_provenance
from .common import (ROOT, APP, NOTE, read, write, digest, fingerprint, task, completed,
                     predictions, metrics, validate_predictions, verify_task, now)
from .data import prepare, reference_entry, frozen_probabilities
from .modeling import train
from .analysis import agreement, source_inventory, search_budgets, teacher_diagnostics, bootstrap, retention_report

GROUPS=["clients","extended_clients","matched","preprocessing","cadt","volume","mapping","features"]
REFERENCE_METHODS=[("centralized","xgboost"),("local","calyx"),("agency_federation","fedxgb_cyclic"),
                   ("agency_federation","fedxgb_bagging"),("cadt_ablation","human_only"),
                   ("cadt","final_confidence_reliability_aware")]


def dependencies(config):
    execution=read(ROOT/config["execution_config"]);ref=ROOT/config["reference_run"]
    paths={ROOT/config["execution_config"],ROOT/config["ratings"],ROOT/execution["human_projects"],
           ROOT/execution["split_registry"],ref/"final_evaluation_manifest_v7.json",
           ref/"reports/final_test_mean_std.csv",ref/"frozen_policies/resolved_final_cadt_policy.json"}
    # Configurations and implementation sources, never secrets or arbitrary workspace files.
    paths.update((ROOT/"configs").glob("*.json"))
    paths.update((APP/"carbon_fl_xgboost").rglob("*.py"))
    paths.update((ROOT/"Full_process").glob("*.py"))
    for seed in config["seeds"]:
        paths.add(ROOT/execution["preprocessing_root"]/f"seed_{seed}"/"preprocessor.joblib")
        paths.update((ROOT/execution["agency_partition_root"]/f"seed_{seed}"/"clients").glob("*.csv"))
        pred=ref/f"cadt_predictions/seed_{seed}"
        paths.update(pred.glob("*.json"));paths.add(pred/"cadt_federated_teacher_predictions.csv")
        paths.add(ref/f"bundles/cadt/final_confidence_reliability_aware/seed_{seed}/cadt_filter_audit.csv")
    for entry in read(ref/"final_evaluation_manifest_v7.json")["configurations"]:
        if entry["seed"] in config["seeds"]:
            paths.add(Path(entry["frozen_configuration"]))
            paths.add(Path(entry["model_artifact"]))
    missing=[str(p) for p in paths if not p.is_file()]
    if missing:raise FileNotFoundError("Missing source dependencies: "+"; ".join(missing))
    return {str(p.resolve()):digest(p) for p in sorted(paths)}


def initialize(config,path):
    manifest=path/"manifest.json"
    environment={"python":sys.version,"packages":{name:version(name) for name in
        ["xgboost","pandas","numpy","scipy","scikit-learn","joblib","matplotlib","flwr"]}}
    if manifest.exists():
        m=read(manifest)
        if m["configuration"]!=config:raise ValueError("Configuration changed. Use a new run name.")
        if m["environment"]!=environment:raise ValueError("Python/package versions changed. Restore the run environment or use a new run.")
        for p,h in m["source_hashes"].items():
            if not Path(p).is_file() or digest(p)!=h:raise ValueError(f"Source changed since run preparation: {p}; use a new run")
        return m
    hashes=dependencies(config)
    m={"created_utc":now(),"configuration":config,"source_hashes":hashes,
       "signature":fingerprint({"config":config,"inputs":hashes}),"scope":NOTE,
       "environment":environment,"git_provenance":git_provenance(ROOT)}
    write(manifest,m)
    return m


def selected(config,group="all",experiments=None):
    specs={s["id"]:s for s in config["experiments"]}
    names=set(experiments.split(",")) if experiments else {s["id"] for s in specs.values() if group=="all" or s["group"]==group}
    if not names or not names<=set(specs):raise ValueError("Unknown or empty experiment selection")
    # Include baselines recursively so paired diagnostics cannot silently disappear.
    def visit(name,seen,ordered):
        if name in seen:return
        seen.add(name)
        base=specs[name].get("baseline")
        if base:visit(base,seen,ordered)
        for comparator in specs[name].get("comparators",[]):visit(comparator,seen,ordered)
        ordered.append(specs[name])
    out=[];seen=set()
    for name in sorted(names):visit(name,seen,out)
    return out


def train_one(config,manifest,run,spec,seed):
    directory=run/"models"/spec["id"]/f"seed_{seed}"
    with task(directory,fingerprint([manifest["signature"],spec,seed,"train"])) as out:
        if out is None:return
        clients,val,local,encoder,classes=prepare(config,spec,seed,out)
        if (out/"cadt_diagnostics.csv").exists():
            retention_report(pd.read_csv(out/"cadt_diagnostics.csv",low_memory=False),out)
        policy=copy.deepcopy(config["training"])
        if spec["strategy"]=="central":
            policy["local_rounds"]=config["central_rounds_per_cycle"]
        if config.get("smoke_mode"):
            policy.update(cycles=config["smoke"]["cycles"],minimum_cycles=1,patience=2)
        model,history=train(clients,val,local,encoder,policy,seed,spec["strategy"],classes)
        model.save_model(out/"model.json");joblib.dump(encoder,out/"encoder.joblib")
        pd.DataFrame(history).to_csv(out/"history.csv",index=False)
        lineage={"experiment":spec,"seed":seed,"policy":policy,"classes":classes,
                 "model_sha256":digest(out/"model.json"),"encoder_sha256":digest(out/"encoder.joblib"),
                 "manifest_signature":manifest["signature"],"selection":"maximum human-validation Macro-F1; first tie",
                 "candidate_count":1,"test_used_for_selection":False,"scope":NOTE,
                 "human_weighting":"per-client balanced on human training only; central union preserves these weights",
                 "maximum_client_updates":policy["cycles"]*len(clients),
                 "maximum_boosting_steps":policy["cycles"]*len(clients)*policy["local_rounds"],
                 "budget_note":"Central uses configured rounds/cycle (default three); three-client federation uses one/client. Same maximum steps for these controls, but update ordering and selected early-stop rounds differ."}
        write(out/"frozen.json",lineage)
        prob=model.predict(xgb.DMatrix(encoder.transform(val)))
        pred=predictions(val,prob,seed=seed,experiment=spec["id"],split="validation",lineage=fingerprint(lineage),target_policy=spec["target"])
        pred.to_csv(out/"validation_predictions.csv",index=False)
        write(out/"validation_metrics.json",metrics(val.y_encoded,prob.argmax(1),classes))
        print(f"TRAIN complete {spec['id']} seed {seed}",flush=True)


def evaluate_one(config,manifest,run,spec,seed):
    src=completed(run/"models"/spec["id"]/f"seed_{seed}")
    frozen=read(src/"frozen.json")
    directory=run/"evaluation"/spec["id"]/f"seed_{seed}"
    with task(directory,fingerprint([manifest["signature"],digest(src/"frozen.json"),"test"])) as out:
        if out is None:return
        write(out/"test_access.json",{"started_utc":now(),"scope":"exploratory follow-up; previously examined holdout",
              "frozen_sha256":digest(src/"frozen.json"),"no_model_selection":True})
        test=load_locked_test_frame(ROOT,read(ROOT/config["execution_config"]),seed)
        if spec["target"]=="upper_vs_rest":
            mapping=pd.read_csv(src/"binary_consensus.csv");mapping=mapping.loc[mapping.resolved].set_index("project_id").label.to_dict()
            test=test.loc[test.project_group_id.astype(str).isin(mapping)].copy()
            test["y_encoded"]=test.project_group_id.astype(str).map(mapping).astype(int)
        encoder=joblib.load(src/"encoder.joblib");model=xgb.Booster();model.load_model(src/"model.json")
        prob=model.predict(xgb.DMatrix(encoder.transform(test)))
        predictions(test,prob,seed=seed,experiment=spec["id"],split="test",lineage=digest(src/"frozen.json"),target_policy=spec["target"]).to_csv(out/"test_predictions.csv",index=False)
        write(out/"test_metrics.json",metrics(test.y_encoded,prob.argmax(1),frozen["classes"]))
        print(f"EVALUATE complete {spec['id']} seed {seed}",flush=True)


def audit(config,manifest,run):
    with task(run/"audit",fingerprint([manifest["signature"],"audit"])) as out:
        if out is None:return
        agreement(pd.read_csv(ROOT/config["ratings"],low_memory=False),out)
        source_inventory(config,out);search_budgets(config,out)
        report=pd.read_csv(ROOT/config["reference_run"]/"reports/final_test_mean_std.csv")
        report[["experiment_family","method","macro_f1_mean","macro_f1_std"]].to_csv(out/"verified_reference_means.csv",index=False)
    for seed in config["seeds"]:
        with task(run/"teachers"/f"seed_{seed}",fingerprint([manifest["signature"],seed,"teacher"])) as out:
            if out is not None:teacher_diagnostics(config,seed,out)


def export_reference(config,manifest,run):
    # Separate user-triggered stage: regenerate predictions only, never alter the old test logs.
    entries=read(ROOT/config["reference_run"]/"final_evaluation_manifest_v7.json")["configurations"]
    keep=lambda e:(e["experiment_family"]=="centralized" and e["method"]=="xgboost") or e["experiment_family"] in {"local","agency_federation","cadt","cadt_ablations","cadt_ablation"}
    for e in entries:
        if e["seed"] not in config["seeds"] or not keep(e):continue
        name="reference__"+e["experiment_family"]+"__"+e["method"]
        directory=run/"reference"/name/f"seed_{e['seed']}"
        with task(directory,fingerprint([manifest["signature"],e,"reference_export"])) as out:
            if out is None:continue
            verified=reference_entry(config,e["seed"],e["experiment_family"],e["method"])
            write(out/"test_access.json",{"started_utc":now(),"purpose":"regenerate missing predictions from frozen reference model",
                  "reference_entry":verified,"scope":NOTE})
            test=load_locked_test_frame(ROOT,read(ROOT/config["execution_config"]),e["seed"])
            prob=frozen_probabilities(verified,test)
            predictions(test,prob,seed=e["seed"],experiment=name,split="test",lineage=e["model_sha256"]).to_csv(out/"test_predictions.csv",index=False)
            score=metrics(test.y_encoded,prob.argmax(1),3)
            original=ROOT/config["reference_run"]/"final"/e["experiment_family"]/e["method"]/e["partition"]/f"seed_{e['seed']}"/"final_test_result.json"
            expected=read(original)["metrics"]["metrics"]["macro_f1"]
            if not np.isclose(score["macro_f1"],expected,atol=1e-10):raise ValueError("Regenerated reference score disagrees with original")
            write(out/"test_metrics.json",score)


def available(run,split):
    result={}
    roots=[run/"models"] if split=="validation" else [run/"evaluation",run/"reference"]
    for root in roots:
        for status in root.glob("*/seed_*/status.json"):
            if not verify_task(status):continue
            out=Path(read(status)["attempt"]);p=out/f"{split}_predictions.csv"
            if p.exists():result[(status.parent.parent.name,int(status.parent.name.removeprefix("seed_")))]=p
    return result


def analyze(config,manifest,run,split):
    paths=available(run,split)
    if not paths:raise ValueError("No completed predictions available")
    sig=fingerprint([manifest["signature"],split,{str(k):digest(v) for k,v in paths.items()}])
    directory=run/"analyses"/split/sig[:16]
    with task(directory,sig) as out:
        if out is None:return
        summaries=[];intervals=[];pairs=[];missing_pairs=[]
        baselines={s["id"]:s.get("baseline") for s in config["experiments"]}
        comparators={s["id"]:s.get("comparators",[]) for s in config["experiments"]}
        refs=[k[0] for k in paths if "reference__" in k[0]]
        human=next((n for n in refs if n.endswith("__human_only")),None)
        final=next((n for n in refs if n.endswith("__final_confidence_reliability_aware")),None)
        if human and final:baselines[final]=human
        calyx=next((n for n in refs if "calyx" in n),None)
        for n in refs:
            if "agency_federation" in n and calyx:baselines[n]=calyx
        reps=config["smoke"]["bootstrap_repetitions"] if config.get("smoke_mode") else config["bootstrap_repetitions"]
        for (name,seed),path in sorted(paths.items()):
            f=pd.read_csv(path);classes=validate_predictions(f)
            summaries.append({"experiment":name,"seed":seed,"split":split,"target_policy":f.target_policy.iloc[0],
                 **{k:v for k,v in metrics(f.true_label,f.predicted_label,classes).items() if k!="confusion_matrix"}})
            for row in bootstrap(f,repetitions=reps,seed=config["bootstrap_seed"]+seed):intervals.append(dict(row,experiment=name,seed=seed,split=split))
            bases=list(dict.fromkeys([baselines.get(name)]+comparators.get(name,[])))
            for base in bases:
                if base and (base,seed) not in paths:
                    missing_pairs.append({"experiment":name,"baseline":base,"seed":seed,"reason":"baseline predictions missing"})
                if base and (base,seed) in paths:
                    b=pd.read_csv(paths[(base,seed)])
                    for row in bootstrap(f,b,repetitions=reps,seed=config["bootstrap_seed"]+seed):pairs.append(dict(row,experiment=name,baseline=base,seed=seed,split=split))
        pd.DataFrame(summaries).to_csv(out/"per_seed_metrics.csv",index=False)
        pd.DataFrame(intervals).to_csv(out/"confidence_intervals.csv",index=False)
        pd.DataFrame(pairs).to_csv(out/"paired_differences.csv",index=False)
        pd.DataFrame(missing_pairs,columns=["experiment","baseline","seed","reason"]).to_csv(out/"missing_pairings.csv",index=False)
        aggregates=[]
        for name,g in pd.DataFrame(summaries).groupby("experiment"):
            complete=set(g.seed)==set(config["seeds"])
            aggregates.append({"experiment":name,"observed_seeds":len(g),"expected_seeds":len(config["seeds"]),"complete":complete,
                "target_policy":g.target_policy.iloc[0],
                "macro_f1_mean":float(g.macro_f1.mean()) if complete else None,
                "macro_f1_sample_sd":float(g.macro_f1.std()) if complete and len(g)>1 else None,
                "split":split})
        pd.DataFrame(aggregates).to_csv(out/"aggregate_metrics.csv",index=False)
        paired=[]
        if pairs:
            for (name,base,metric),g in pd.DataFrame(pairs).groupby(["experiment","baseline","metric"]):
                complete=set(g.seed)==set(config["seeds"])
                paired.append({"experiment":name,"baseline":base,"metric":metric,"complete":complete,"seeds":len(g),
                    "mean_difference":float(g.estimate.mean()) if complete else None,
                    "positive":int(g.estimate.gt(0).sum()),"negative":int(g.estimate.lt(0).sum()),"zero":int(g.estimate.eq(0).sum())})
        pd.DataFrame(paired).to_csv(out/"paired_summary.csv",index=False)
        write(out/"analysis_scope.json",{"split":split,"scope":NOTE,"repetitions":reps,"aggregate_confidence_interval":None,
             "reason":"Only per-seed project-bootstrap intervals; no independence assumption across overlapping splits."})


def status_rows(config,run):
    rows=[]
    for s in config["experiments"]:
        for seed in config["seeds"]:
            row={"experiment":s["id"],"group":s["group"],"seed":seed}
            for stage in ["models","evaluation"]:
                p=run/stage/s["id"]/f"seed_{seed}"/"status.json"
                state=read(p)["status"] if p.exists() else "missing"
                if state=="complete":verify_task(p)
                row[stage]=state
            rows.append(row)
    return rows


def report(config,run):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    def display_name(value):
        for old,new in [("reference__",""),("final_confidence_reliability_aware","final CADT"),
                        ("agency_federation","agency"),("fedxgb_",""),("local_xgboost","local")]:
            value=value.replace(old,new)
        return value.replace("__"," / ").replace("_"," ")
    out=run/"reports"/str(pd.Timestamp.now().value);out.mkdir(parents=True)
    coverage=pd.DataFrame(status_rows(config,run));coverage.to_csv(out/"coverage.csv",index=False)
    lines=["# Diagnostic report", "SMOKE ONLY — not scientific results" if config.get("smoke_mode") else "Full diagnostic run",NOTE,
           "## Coverage (missing/failed tasks remain visible)",coverage.to_markdown(index=False)]
    auxiliary_states=[]
    for directory in [run/"audit"]+[run/"teachers"/f"seed_{seed}" for seed in config["seeds"]]:
        p=directory/"status.json"
        auxiliary_states.append({"task":str(directory.relative_to(run)),"status":read(p)["status"] if p.exists() else "missing"})
    lines += ["## Audit/teacher coverage",pd.DataFrame(auxiliary_states).to_markdown(index=False)]
    if (run/"audit/status.json").exists() and read(run/"audit/status.json")["status"]=="complete":
        source=completed(run/"audit")
        for name in ["agreement.csv","agreement.json","feature_inventory.csv","all_feature_missingness.csv","search_candidates.csv","reference_selected_settings.csv","exact_search_catalogues.json","verified_reference_means.csv"]:
            (out/name).write_bytes((source/name).read_bytes())
        lines += ["## Pre-consensus agreement",pd.read_csv(source/"agreement.csv").to_markdown(index=False)]
        for matrix in source.glob("agreement_*_*.csv"):
            m=pd.read_csv(matrix,index_col=0)
            fig,ax=plt.subplots(figsize=(4,3));im=ax.imshow(m.to_numpy(),cmap="Blues")
            for i in range(3):
                for j in range(3):ax.text(j,i,str(m.iloc[i,j]),ha="center",va="center")
            ax.set_xticks(range(3),[1,2,3]);ax.set_yticks(range(3),[1,2,3]);ax.set_title(matrix.stem)
            fig.tight_layout();fig.savefig(out/(matrix.stem+".png"),dpi=160);plt.close(fig)
    teacher_rows=[]
    for seed in config["seeds"]:
        p=run/"teachers"/f"seed_{seed}"/"status.json"
        if not p.exists() or read(p)["status"]!="complete":continue
        d=completed(p.parent);q=read(d/"teacher_quality.json")
        teacher_rows.append({"seed":seed,"validation_raw_f1":q["validation_raw"]["macro_f1"],
             "validation_scaled_f1":q["validation_scaled"]["macro_f1"],"raw_tier_counts":q["raw_tier_counts"],"scaled_tier_counts":q["scaled_tier_counts"]})
        for name in ["teacher_quality.json","teacher_quantiles.csv","reference_retention_groups.csv","reference_rejection_reasons.csv"]:
            if (d/name).exists():(out/f"seed_{seed}_{name}").write_bytes((d/name).read_bytes())
    if teacher_rows:
        pd.DataFrame(teacher_rows).to_csv(out/"teacher_summary.csv",index=False)
        lines += ["## Teacher validation and unlabeled CADT coverage",pd.DataFrame(teacher_rows).to_markdown(index=False)]
    budget_rows=[];training_rows=[];retention_rows=[]
    for p in (run/"models").glob("*/seed_*/status.json"):
        if read(p)["status"]!="complete":continue
        d=completed(p.parent);f=read(d/"frozen.json");s=read(d/"training_summary.json")
        name=f["experiment"]["id"];seed=f["seed"]
        budget_rows.append({"experiment":name,"seed":seed,"elapsed_seconds":read(p)["elapsed_seconds"],
              "policy":json.dumps(f["policy"],sort_keys=True),"candidate_count":1,"selection":f["selection"],
              "maximum_boosting_steps":f["maximum_boosting_steps"],"budget_note":f["budget_note"]})
        for row in s["clients"]:training_rows.append(dict(row,experiment=name,seed=seed))
        for filename in ["cadt_retention_groups.csv","cadt_policy.json","mapping_population.json","augmentation_teacher_quality.json","central_teacher_scaling.json"]:
            if (d/filename).exists():(out/f"{name}_seed_{seed}_{filename}").write_bytes((d/filename).read_bytes())
        if (d/"cadt_retention_groups.csv").exists():
            g=pd.read_csv(d/"cadt_retention_groups.csv");g["experiment"]=name;g["seed"]=seed;retention_rows.extend(g.to_dict("records"))
    pd.DataFrame(budget_rows).to_csv(out/"diagnostic_search_budgets.csv",index=False)
    pd.DataFrame(training_rows).to_csv(out/"training_counts_and_weights.csv",index=False)
    pd.DataFrame(retention_rows).to_csv(out/"cadt_retention_groups.csv",index=False)
    for split in ["validation","test"]:
        dirs=sorted((run/"analyses"/split).glob("*/status.json"),key=lambda p:p.stat().st_mtime)
        if not dirs:lines.append(f"No {split} analysis has completed.");continue
        latest=completed(dirs[-1].parent)
        # Do not present an earlier analysis as current after additional predictions arrive.
        current=available(run,split)
        expected=fingerprint([read(run/"manifest.json")["signature"],split,{str(k):digest(v) for k,v in current.items()}])
        if read(dirs[-1])["signature"]!=expected:
            lines.append(f"STALE {split} analysis: rerun analyze before interpreting its tables.")
            continue
        agg=pd.read_csv(latest/"aggregate_metrics.csv")
        agg.to_csv(out/f"{split}_aggregate.csv",index=False)
        lines.extend([f"## {split} metrics",f"Analysis source: {latest}",agg.to_markdown(index=False)])
        good=agg.loc[agg.complete & agg.macro_f1_mean.notna()]
        for target,g in good.groupby("target_policy"):
            fig,ax=plt.subplots(figsize=(10,max(3,len(g)*.3)))
            ax.barh([display_name(v) for v in g.experiment],g.macro_f1_mean,xerr=g.macro_f1_sample_sd.fillna(0))
            ax.tick_params(axis="y",labelsize=8)
            ax.set_xlabel(f"{split} Macro-F1 ({target})\nError bars: across-seed sample SD, not CI",fontsize=9);fig.tight_layout()
            fig.savefig(out/f"{split}_{target}_macro_f1.png",dpi=160);fig.savefig(out/f"{split}_{target}_macro_f1.pdf");plt.close(fig)
        pairs_path=latest/"paired_differences.csv"
        if pairs_path.stat().st_size>3:
            pairs=pd.read_csv(pairs_path);pairs=pairs.loc[pairs.metric.eq("macro_f1")]
            if len(pairs):
                fig,ax=plt.subplots(figsize=(10,max(3,len(pairs)*.55)))
                for i,row in enumerate(pairs.itertuples()):
                    ax.plot([row.ci_low,row.ci_high],[i,i],color="steelblue");ax.plot(row.estimate,i,"o",color="black")
                ax.set_yticks(range(len(pairs)),[textwrap.fill(f"{display_name(r.experiment)} vs {display_name(r.baseline)}; seed {r.seed}",48) for r in pairs.itertuples()],fontsize=8)
                ax.axvline(0,color="grey",linestyle="--");ax.set_xlabel("Macro-F1 difference\nPer-seed 95% paired bootstrap CI",fontsize=9)
                fig.tight_layout();fig.savefig(out/f"{split}_paired_intervals.png",dpi=160);plt.close(fig)
        for name in ["per_seed_metrics.csv","confidence_intervals.csv","paired_differences.csv","paired_summary.csv","missing_pairings.csv"]:
            (out/f"{split}_{name}").write_bytes((latest/name).read_bytes())
    lines += ["## Interpretation limits","Binary and three-tier scores describe different tasks. Missing experiments are not evidence of a null effect.",
              "Client refit excludes the removed agency from fitted preprocessing, not from the historical global identity/target registry.",
              "Hash-local deployment uses client medians in training and a fixed-zero evaluation fallback. Hash collisions and this imputation policy must be considered.",
              "Six-class harmonization is unsupported by the supplied Calyx labels. No new cohort or formal privacy guarantee is established."]
    (out/"report.md").write_text("\n\n".join(lines),encoding="utf-8")
    write(out/"report.json",{"scope":NOTE,"coverage":coverage.to_dict("records"),"smoke":config.get("smoke_mode",False)})
    write(run/"latest_report.json",{"directory":str(out)})
    print(f"Report: {out/'report.md'}")


def main(argv=None):
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage",choices=["list","plan","prepare","audit","train","export-reference","evaluate","analyze","report","status","smoke"])
    parser.add_argument("--config",type=Path,default=ROOT/"configs/diagnostics_v1.json")
    parser.add_argument("--run",required=True)
    parser.add_argument("--group",choices=["all"]+GROUPS,default="all")
    parser.add_argument("--experiments",help="Comma-separated IDs; baselines are included automatically")
    parser.add_argument("--split",choices=["validation","test"],default="validation")
    parser.add_argument("--smoke-mode",action="store_true")
    parser.add_argument("--allow-followup-test",action="store_true")
    parser.add_argument("--require-complete",action="store_true")
    args=parser.parse_args(argv)
    if not re.fullmatch(r"diag_[A-Za-z0-9_-]+",args.run):raise ValueError("Run must start diag_ and contain only letters/numbers/_/-")
    cfg=read(args.config)
    if cfg["bootstrap_repetitions"]<1000:raise ValueError("Full analysis requires at least 1000 bootstrap repetitions")
    if len({s['id'] for s in cfg['experiments']})!=len(cfg['experiments']):raise ValueError("Duplicate experiment IDs")
    if args.stage=="smoke" or args.smoke_mode:
        cfg["smoke_mode"]=True;cfg["seeds"]=cfg["smoke"]["seeds"]
    specs=selected(cfg,args.group,args.experiments)
    run=APP/"artifacts"/"diagnostics"/args.run
    if args.stage in {"list","plan"}:
        for s in specs:print(s["id"],s["group"],"baseline="+str(s.get("baseline")))
        print(f"{len(specs)*len(cfg['seeds'])} training jobs; stages: prepare -> audit -> train -> analyze(validation) -> explicit test -> analyze(test) -> report")
        return
    run.mkdir(parents=True,exist_ok=True)
    lock=run/".running"
    try:fd=os.open(lock,os.O_CREAT|os.O_EXCL|os.O_WRONLY)
    except FileExistsError:raise RuntimeError(f"Run is locked: {lock}. Check its PID; remove only if no process owns the run.")
    os.write(fd,str(os.getpid()).encode());os.close(fd)
    try:
        manifest=initialize(cfg,run)
        if args.stage=="prepare":print(f"Prepared {run}; {len(manifest['source_hashes'])} hashed dependencies")
        elif args.stage=="audit":audit(cfg,manifest,run)
        elif args.stage=="train":
            for s in specs:
                for seed in cfg["seeds"]:train_one(cfg,manifest,run,s,seed)
        elif args.stage in {"evaluate","export-reference"}:
            if not args.allow_followup_test:raise PermissionError("Use --allow-followup-test for explicitly separated exploratory test access")
            if args.stage=="export-reference":export_reference(cfg,manifest,run)
            else:
                # Require all selected models frozen before any selected test access.
                for s in specs:
                    for seed in cfg["seeds"]:completed(run/"models"/s["id"]/f"seed_{seed}")
                for s in specs:
                    for seed in cfg["seeds"]:evaluate_one(cfg,manifest,run,s,seed)
        elif args.stage=="analyze":analyze(cfg,manifest,run,args.split)
        elif args.stage=="report":report(cfg,run)
        elif args.stage=="status":
            frame=pd.DataFrame(status_rows(cfg,run));print(frame.to_string(index=False))
            chosen=frame.loc[frame.experiment.isin([s["id"] for s in specs])]
            if args.require_complete and not chosen[["models","evaluation"]].eq("complete").all().all():raise RuntimeError("Selected suite is incomplete")
        elif args.stage=="smoke":
            audit(cfg,manifest,run)
            for s in specs:
                for seed in cfg["seeds"]:train_one(cfg,manifest,run,s,seed)
            analyze(cfg,manifest,run,"validation");report(cfg,run)
    finally:lock.unlink(missing_ok=True)


if __name__=="__main__":main()
