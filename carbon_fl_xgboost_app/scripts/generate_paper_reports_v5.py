#!/usr/bin/env python
"""Generate paper-ready validation tables and plots for a complete v5 run."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

GLOBAL = ["accuracy", "balanced_accuracy", "macro_precision", "macro_recall", "macro_f1", "weighted_f1"]
TIERS = ["Tier 1", "Tier 2", "Tier 3"]
TIER_METRICS = ["precision", "recall", "f1"]


def js(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def evaluation_row(evaluation: dict[str, Any], **identity: Any) -> dict[str, Any]:
    row = dict(identity); row.update({name: evaluation["metrics"][name] for name in GLOBAL})
    for tier in TIERS:
        slug = tier.lower().replace(" ", "_")
        for metric in (*TIER_METRICS, "support"):
            row[f"{slug}_{metric}"] = evaluation["per_tier"][tier][metric]
    row["confusion_matrix"] = json.dumps(evaluation["confusion_matrix"]["matrix"])
    row["warnings"] = " | ".join(evaluation.get("conditions", {}).get("warnings", []))
    return row


def selected_central_or_local(path: Path, family: str) -> dict[str, Any]:
    selected = js(path); trial = int(selected["selected_trial_id"])
    result = js(path.parent / f"trial_{trial:04d}" / "experiment_result.json")
    label = selected.get("model", "xgboost") if family == "centralized" else selected["agency"]
    return evaluation_row(result["validation_metrics"], family=family, method=label,
                          seed=int(selected["seed"]), candidate=selected["candidate_id"])


def best_federated_evaluation(run: Path, best_round: int) -> dict[str, Any]:
    history = js(run / "validation_metrics_history.json")
    matches = [item["evaluation"] for item in history if int(item["round"]) == int(best_round)]
    if len(matches) != 1: raise ValueError(f"Cannot resolve selected round {best_round} in {run}")
    return matches[0]


def collect(run: Path) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    for path in run.glob("selection/centralized/*/seed_*/selected_configuration.json"):
        rows.append(selected_central_or_local(path, "centralized"))
    for path in run.glob("selection/local/*/seed_*/selected_configuration.json"):
        rows.append(selected_central_or_local(path, "local"))
    for path in run.glob("selection/federated_search/agency/*/seed_*/selected_federated_policy.json"):
        data = js(path); winner = data["selected_candidate"]; frozen = Path(winner["frozen_artifact"])
        evaluation = best_federated_evaluation(frozen.parent.parent, int(winner["best_round"]))
        rows.append(evaluation_row(evaluation, family="agency_federated", method=data["strategy"],
                    seed=int(data["seed"]), candidate=winner["candidate_id"]))
    for path in run.glob("selection/federated_controlled/**/seed_*/selected_configuration.json"):
        data = js(path); config = data["resolved_run_config"]; part = config["partition-type"]
        alpha = config.get("partition-alpha"); partition = "IID" if part == "iid" else f"Dirichlet α={alpha:g}"
        evaluation = best_federated_evaluation(path.parent, int(data["best_round"]))
        rows.append(evaluation_row(evaluation, family="controlled_federated",
                    method=config["federated-strategy"], partition=partition,
                    seed=int(config["seed"]), candidate="fixed_policy"))
    patterns = [("selection/cadt_ablations/*/seed_*/selected_configuration.json", "cadt_ablation"),
                ("selection/cadt_threshold_candidates/*/seed_*/selected_configuration.json", "cadt_threshold"),
                ("selection/cadt/final_confidence_reliability_aware/seed_*/selected_configuration.json", "cadt_final")]
    for pattern, family in patterns:
        for path in run.glob(pattern):
            data = js(path); config = data["resolved_run_config"]
            evaluation = best_federated_evaluation(path.parent, int(data["best_round"]))
            if family == "cadt_ablation": method = path.parents[1].name
            elif family == "cadt_threshold": method = path.parents[1].name
            else: method = "final_reliability_aware"
            rows.append(evaluation_row(evaluation, family=family, method=method,
                        seed=int(config["seed"]), candidate=method))
    if not rows: raise ValueError(f"No selected validation results found under {run}")
    return pd.DataFrame(rows)


def summarize(raw: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    keys = [key for key in ["family", "method", "partition"] if key in raw and not raw[key].isna().all()]
    numeric = GLOBAL + [f"tier_{tier}_{metric}" for tier in (1,2,3) for metric in TIER_METRICS]
    summary = raw.groupby(keys, dropna=False)[numeric].agg(["mean", "std", "min", "max"]).reset_index()
    summary.columns = ["_".join(str(x) for x in col if str(x)) if isinstance(col, tuple) else col for col in summary.columns]
    paper = raw.groupby(keys, dropna=False)[numeric].agg(["mean", "std"]).reset_index()
    out = paper[keys].copy()
    for metric in numeric:
        out[metric] = [f"{m:.3f} ± {s:.3f}" for m, s in zip(paper[(metric,"mean")], paper[(metric,"std")].fillna(0))]
    return summary, out


def save_table(frame: pd.DataFrame, path: Path) -> None:
    frame.to_csv(path.with_suffix(".csv"), index=False)
    path.with_suffix(".md").write_text(frame.to_markdown(index=False) + "\n", encoding="utf-8")


def grouped_plot(frame: pd.DataFrame, category: str, metrics: list[str], output: Path, title: str,
                 hue: str | None = None) -> None:
    groups = [category] + ([hue] if hue else [])
    stats = frame.groupby(groups, dropna=False)[metrics].agg(["mean", "std"])
    labels = [" / ".join(map(str, idx if isinstance(idx, tuple) else (idx,))) for idx in stats.index]
    x = np.arange(len(labels)); width = .8 / len(metrics)
    fig, ax = plt.subplots(figsize=(max(10, len(labels)*1.35), 6))
    for i, metric in enumerate(metrics):
        mean = stats[(metric,"mean")].to_numpy(); std = stats[(metric,"std")].fillna(0).to_numpy()
        ax.bar(x-.4+width/2+i*width, mean, width, yerr=std, capsize=2, label=metric.replace("_"," "))
    ax.set_xticks(x, labels, rotation=25, ha="right"); ax.set_ylim(0,1); ax.set_ylabel("Validation score")
    ax.set_title(title); ax.legend(ncol=min(3,len(metrics)), fontsize=8); ax.grid(axis="y",alpha=.25)
    fig.tight_layout(); fig.savefig(output,dpi=300); plt.close(fig)


def per_tier_plot(frame: pd.DataFrame, category: str, metric: str, output: Path, title: str,
                  hue: str | None = None) -> None:
    grouped_plot(frame, category, [f"tier_{i}_{metric}" for i in (1,2,3)], output, title, hue)


def tier_metric_panel(frame: pd.DataFrame, category: str, output: Path, title: str) -> None:
    methods=list(frame[category].dropna().unique()); x=np.arange(len(methods)); width=.24
    fig,axes=plt.subplots(1,3,figsize=(max(13,len(methods)*2.2),4.8),sharey=True)
    for ax,tier in zip(axes,(1,2,3)):
        for i,metric in enumerate(TIER_METRICS):
            grouped=frame.groupby(category)[f"tier_{tier}_{metric}"]
            mean=grouped.mean().reindex(methods);std=grouped.std().fillna(0).reindex(methods)
            ax.bar(x+(i-1)*width,mean,width,yerr=std,capsize=2,label=metric.title())
        ax.set_xticks(x,methods,rotation=28,ha="right");ax.set_title(f"Tier {tier}");ax.set_ylim(0,1);ax.grid(axis="y",alpha=.25)
    axes[0].set_ylabel("Validation score");axes[-1].legend(fontsize=8);fig.suptitle(title);fig.tight_layout();fig.savefig(output,dpi=300);plt.close(fig)


def seed_heatmap(frame: pd.DataFrame, category: str, output: Path, title: str) -> None:
    pivot=frame.pivot_table(index=category,columns="seed",values="macro_f1",aggfunc="mean")
    fig,ax=plt.subplots(figsize=(9,max(4,.55*len(pivot))));image=ax.imshow(pivot.to_numpy(),vmin=0,vmax=1,cmap="viridis",aspect="auto")
    ax.set_xticks(range(len(pivot.columns)),pivot.columns);ax.set_yticks(range(len(pivot.index)),pivot.index)
    for i in range(len(pivot)):
        for j in range(len(pivot.columns)):
            value=pivot.iloc[i,j]
            if pd.notna(value):ax.text(j,i,f"{value:.3f}",ha="center",va="center",color="white" if value<.65 else "black",fontsize=8)
    ax.set_xlabel("Seed");ax.set_title(title);fig.colorbar(image,ax=ax,label="Validation Macro-F1");fig.tight_layout();fig.savefig(output,dpi=300);plt.close(fig)


def learning_curves(run: Path, output: Path) -> None:
    fig,ax=plt.subplots(figsize=(10,6));found=0
    for policy_path in run.glob("selection/federated_search/agency/*/seed_*/selected_federated_policy.json"):
        data=js(policy_path);winner=data["selected_candidate"];history=Path(winner["frozen_artifact"]).parent.parent/"metrics_history.csv"
        if not history.is_file():continue
        values=pd.read_csv(history);ax.plot(values["round"],values["val_f1_macro"],alpha=.55,
            label=f"{data['strategy']} seed {data['seed']}");found+=1
    if not found:plt.close(fig);return
    ax.set_xlabel("Comparison cycle");ax.set_ylabel("Validation Macro-F1");ax.set_title("Selected real-agency federated learning curves")
    ax.legend(fontsize=7,ncol=2);ax.grid(alpha=.25);fig.tight_layout();fig.savefig(output,dpi=300);plt.close(fig)


def collaboration(raw: pd.DataFrame) -> pd.DataFrame:
    central = raw[(raw.family=="centralized") & (raw.method=="xgboost")].copy(); central["comparison"]="Centralized XGBoost"
    local = raw[raw.family=="local"].copy(); local["comparison"]="Local " + local.method.str.title()
    fed = raw[raw.family=="agency_federated"].copy(); fed["comparison"]="Agency FL " + fed.method
    return pd.concat([central,local,fed],ignore_index=True)


def normalized_confusions(frame: pd.DataFrame, output: Path) -> None:
    methods = list(frame["comparison"].unique()); cols=min(3,len(methods)); rows=int(np.ceil(len(methods)/cols))
    fig, axes=plt.subplots(rows,cols,figsize=(4.2*cols,3.8*rows),squeeze=False)
    for ax, method in zip(axes.flat,methods):
        matrix=sum((np.asarray(json.loads(x),dtype=float) for x in frame.loc[frame.comparison==method,"confusion_matrix"]),np.zeros((3,3)))
        norm=np.divide(matrix,matrix.sum(1,keepdims=True),out=np.zeros_like(matrix),where=matrix.sum(1,keepdims=True)>0)
        im=ax.imshow(norm,vmin=0,vmax=1,cmap="Blues")
        for i in range(3):
            for j in range(3): ax.text(j,i,f"{norm[i,j]:.2f}",ha="center",va="center")
        ax.set_xticks(range(3),TIERS,rotation=25); ax.set_yticks(range(3),TIERS); ax.set_title(method)
        ax.set_xlabel("Predicted"); ax.set_ylabel("True")
    for ax in axes.flat[len(methods):]: ax.axis("off")
    fig.colorbar(im,ax=axes.ravel().tolist(),shrink=.7,label="Row-normalized proportion")
    fig.suptitle("Aggregated validation confusion matrices"); fig.savefig(output,dpi=300,bbox_inches="tight"); plt.close(fig)


def calibration_tables(run: Path, tables: Path, plots: Path) -> None:
    rows=[]
    for path in run.glob("cadt_predictions/seed_*/prediction_summary.json"):
        data=js(path); rows.append({"seed":int(path.parent.name.split("_")[-1]),"calibration":data.get("calibration_candidate"),
            "tier_1":data["tier_counts"].get("Tier 1", 0),"tier_2":data["tier_counts"].get("Tier 2", 0),"tier_3":data["tier_counts"].get("Tier 3", 0),
            "mean_confidence":data["mean_confidence"],"mean_margin":data["mean_margin"]})
    if not rows:return
    frame=pd.DataFrame(rows).sort_values("seed"); save_table(frame,tables/"cadt_calibration_and_distribution")
    fig,ax=plt.subplots(figsize=(9,5)); bottom=np.zeros(len(frame)); x=np.arange(len(frame))
    for tier,color in zip(("tier_1","tier_2","tier_3"),("#4C78A8","#F2CF5B","#E45756")):
        ax.bar(x,frame[tier],bottom=bottom,label=tier.replace("_"," ").title(),color=color); bottom+=frame[tier].to_numpy()
    ax.set_xticks(x,frame.seed);ax.set_xlabel("Seed");ax.set_ylabel("CADT pseudo-label count");ax.set_title("Federated-only calibrated CADT label distribution")
    ax.legend();fig.tight_layout();fig.savefig(plots/"13_cadt_label_distribution.png",dpi=300);plt.close(fig)


def main() -> None:
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("--run-root",type=Path,required=True);p.add_argument("--output-dir",type=Path,required=True)
    p.add_argument("--report-label", default="V5", choices=["V5", "V6", "V7"])
    a=p.parse_args();run=a.run_root.resolve();out=a.output_dir.resolve()
    if out.exists():raise FileExistsError(f"Refusing to overwrite report directory: {out}")
    tables=out/"tables";plots=out/"plots";tables.mkdir(parents=True);plots.mkdir()
    raw=collect(run);summary,paper=summarize(raw);save_table(raw,tables/"all_selected_validation_metrics");save_table(summary,tables/"all_metrics_summary");save_table(paper,tables/"paper_mean_std")
    global_metrics=GLOBAL
    central=raw[raw.family=="centralized"];local=raw[raw.family=="local"];agency=raw[raw.family=="agency_federated"]
    controlled=raw[raw.family=="controlled_federated"];collab=collaboration(raw)
    grouped_plot(central,"method",global_metrics,plots/"01_centralized_all_global_metrics.png","Centralized model comparison: all global metrics")
    per_tier_plot(central,"method","f1",plots/"02_centralized_per_tier_f1.png","Centralized models: per-tier F1")
    grouped_plot(local,"method",global_metrics,plots/"03_local_all_global_metrics.png","Local agency models: all global metrics")
    per_tier_plot(local,"method","f1",plots/"04_local_per_tier_f1.png","Local agency models: per-tier F1")
    grouped_plot(collab,"comparison",global_metrics,plots/"05_central_local_federated_comparison.png","Centralized vs local vs agency federation")
    per_tier_plot(collab,"comparison","f1",plots/"06_collaboration_per_tier_f1.png","Centralized vs local vs federation: per-tier F1")
    grouped_plot(controlled,"partition",global_metrics,plots/"07_iid_non_iid_all_metrics.png","IID and non-IID federation",hue="method")
    per_tier_plot(controlled,"partition","f1",plots/"08_iid_non_iid_per_tier_f1.png","IID and non-IID: per-tier F1",hue="method")
    grouped_plot(agency,"method",global_metrics,plots/"09_federated_strategy_all_metrics.png","FedXgbBagging vs FedXgbCyclic")
    cadt=raw[raw.family.isin(["cadt_ablation","cadt_final"])]
    if not cadt.empty:
        grouped_plot(cadt,"method",global_metrics,plots/"10_cadt_ablation_all_metrics.png","CADT ablations: all global metrics")
        per_tier_plot(cadt,"method","f1",plots/"11_cadt_ablation_per_tier_f1.png","CADT ablations: per-tier F1")
    thresholds=raw[raw.family=="cadt_threshold"]
    if not thresholds.empty: grouped_plot(thresholds,"method",["macro_f1","accuracy","balanced_accuracy"],plots/"12_cadt_threshold_candidates.png","CADT threshold candidates")
    calibration_tables(run,tables,plots); normalized_confusions(collab,plots/"14_collaboration_confusion_matrices.png")
    tier_metric_panel(central,"method",plots/"15_centralized_per_tier_precision_recall_f1.png","Centralized models: complete per-tier metrics")
    tier_metric_panel(collab,"comparison",plots/"16_collaboration_per_tier_precision_recall_f1.png","Centralized, local and federated: complete per-tier metrics")
    if not cadt.empty:tier_metric_panel(cadt,"method",plots/"17_cadt_per_tier_precision_recall_f1.png","CADT ablations: complete per-tier metrics")
    seed_heatmap(central,"method",plots/"18_centralized_seed_stability.png","Centralized model stability across seeds")
    learning_curves(run,plots/"19_agency_federated_learning_curves.png")
    manifest={"scope":"human_validation_only","final_test_accessed":False,"run_root":str(run),"rows":len(raw),
              "tables":sorted(x.name for x in tables.iterdir()),"plots":sorted(x.name for x in plots.iterdir())}
    (out/"report_manifest.json").write_text(json.dumps(manifest,indent=2)+"\n",encoding="utf-8")
    (out/"README.md").write_text(f"# {a.report_label} paper report\n\nValidation-only results. This report reads no final-test data.\n\n"+"\n".join(f"- `{x}`" for x in manifest["plots"])+"\n",encoding="utf-8")
    print(json.dumps(manifest,indent=2))


if __name__=="__main__":main()
