"""Aggregate v2 final results and generate deterministic tables and plots."""
from __future__ import annotations
import json
from pathlib import Path
from typing import Any
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


class ReportingV2Error(ValueError): pass


def collect_final_results(search_root: Path) -> tuple[pd.DataFrame, list[dict[str, Any]]]:
    payloads, rows = [], []
    for path in sorted(search_root.rglob("final_test_result.json")):
        payload = json.loads(path.read_text(encoding="utf-8"))
        if payload.get("schema_version") != "final_evaluation_v2" or not payload.get("final_test_authorized"):
            raise ReportingV2Error(f"Invalid final result: {path}")
        evaluation = payload["metrics"]
        metrics = evaluation["metrics"]
        per_tier = {f"tier_{index}_f1": evaluation["per_tier"][f"Tier {index}"]["f1"]
                    for index in (1, 2, 3)}
        row = {"experiment_id": payload["experiment_id"], "seed": int(payload["seed"]),
               "model_family": payload["model_family"], "scenario": payload["scenario"],
               "source_path": str(path.resolve()), **metrics, **per_tier}
        rows.append(row); payloads.append(payload)
    if not rows:
        raise ReportingV2Error(f"No final_test_result.json files under {search_root}")
    frame = pd.DataFrame(rows).sort_values(["scenario", "model_family", "seed", "experiment_id"])
    if frame.duplicated(["experiment_id", "seed"]).any():
        raise ReportingV2Error("Duplicate experiment/seed final results")
    return frame, payloads


def generate_reports(search_root: Path, output_directory: Path) -> dict[str, Path]:
    if output_directory.exists():
        raise FileExistsError(f"Refusing to overwrite report directory: {output_directory}")
    raw, payloads = collect_final_results(search_root)
    output_directory.mkdir(parents=True, exist_ok=False)
    metric_names = ["accuracy", "balanced_accuracy", "macro_precision", "macro_recall",
                    "macro_f1", "weighted_f1", "tier_1_f1", "tier_2_f1", "tier_3_f1"]
    grouped = raw.groupby(["experiment_id", "scenario", "model_family"], dropna=False)[metric_names]
    summary = grouped.agg(["mean", "std", "min", "max"]).reset_index()
    summary.columns = ["_".join(str(x) for x in column if x) for column in summary.columns]
    raw_path = output_directory / "all_seed_results.csv"; raw.to_csv(raw_path, index=False)
    summary_path = output_directory / "aggregate_statistics.csv"; summary.to_csv(summary_path, index=False)
    json_path = output_directory / "aggregate_statistics.json"
    json_path.write_text(json.dumps(summary.to_dict(orient="records"), indent=2, allow_nan=False) + "\n", encoding="utf-8")
    md_path = output_directory / "results_table.md"
    display = summary[["experiment_id", "scenario", "model_family", "macro_f1_mean", "macro_f1_std",
                       "macro_f1_min", "macro_f1_max"]].copy()
    display["Macro-F1 (mean ± std)"] = display.apply(
        lambda row: f"{row.macro_f1_mean:.4f} ± {0.0 if pd.isna(row.macro_f1_std) else row.macro_f1_std:.4f}", axis=1)
    md_path.write_text(display[["experiment_id", "scenario", "model_family", "Macro-F1 (mean ± std)",
        "macro_f1_min", "macro_f1_max"]].to_markdown(index=False) + "\n", encoding="utf-8")
    labels = summary["experiment_id"].tolist()
    means = summary["macro_f1_mean"].to_numpy(); stds = summary["macro_f1_std"].fillna(0).to_numpy()
    fig, ax = plt.subplots(figsize=(max(8, len(labels) * 1.1), 5))
    ax.bar(np.arange(len(labels)), means, yerr=stds, capsize=4)
    ax.set_ylabel("Macro-F1"); ax.set_title("Final human-only test Macro-F1 across seeds")
    ax.set_xticks(np.arange(len(labels)), labels, rotation=35, ha="right"); ax.set_ylim(0, 1)
    fig.tight_layout(); macro_plot = output_directory / "macro_f1_mean_std.png"; fig.savefig(macro_plot, dpi=200); plt.close(fig)
    fig, ax = plt.subplots(figsize=(max(8, len(labels) * 1.1), 5))
    groups = [group["macro_f1"].to_numpy() for _, group in raw.groupby("experiment_id", sort=True)]
    ax.boxplot(groups, tick_labels=labels, showmeans=True); ax.set_ylim(0, 1)
    ax.set_ylabel("Macro-F1"); ax.set_title("Seed-to-seed variation")
    ax.tick_params(axis="x", rotation=35); fig.tight_layout()
    variation_plot = output_directory / "macro_f1_seed_variation.png"; fig.savefig(variation_plot, dpi=200); plt.close(fig)
    metrics_plot = output_directory / "primary_metrics_comparison.png"
    x = np.arange(len(labels)); width = 0.24
    fig, ax = plt.subplots(figsize=(max(9, len(labels) * 1.25), 5))
    for offset, metric in zip((-width, 0, width), ("accuracy", "balanced_accuracy", "macro_f1")):
        ax.bar(x + offset, summary[f"{metric}_mean"], width, label=metric.replace("_", " ").title())
    ax.set_xticks(x, labels, rotation=35, ha="right"); ax.set_ylim(0, 1)
    ax.set_ylabel("Score"); ax.set_title("Final-test metric comparison"); ax.legend()
    fig.tight_layout(); fig.savefig(metrics_plot, dpi=200); plt.close(fig)
    tier_plot = output_directory / "per_tier_f1_comparison.png"
    fig, ax = plt.subplots(figsize=(max(9, len(labels) * 1.25), 5))
    for offset, tier in zip((-width, 0, width), (1, 2, 3)):
        ax.bar(x + offset, summary[f"tier_{tier}_f1_mean"], width, label=f"Tier {tier}")
    ax.set_xticks(x, labels, rotation=35, ha="right"); ax.set_ylim(0, 1)
    ax.set_ylabel("F1"); ax.set_title("Per-tier F1 comparison"); ax.legend()
    fig.tight_layout(); fig.savefig(tier_plot, dpi=200); plt.close(fig)
    confusion_paths = []
    for experiment_id in sorted({payload["experiment_id"] for payload in payloads}):
        selected = [p for p in payloads if p["experiment_id"] == experiment_id]
        matrix = np.asarray([p["metrics"]["confusion_matrix"]["matrix"] for p in selected], dtype=float).sum(axis=0)
        normalized = np.divide(matrix, matrix.sum(axis=1, keepdims=True), out=np.zeros_like(matrix),
                               where=matrix.sum(axis=1, keepdims=True) != 0)
        fig, ax = plt.subplots(figsize=(5, 4)); image = ax.imshow(normalized, vmin=0, vmax=1, cmap="Blues")
        for row in range(3):
            for column in range(3): ax.text(column, row, f"{normalized[row, column]:.2f}", ha="center", va="center")
        ax.set_xticks(range(3), ["Tier 1", "Tier 2", "Tier 3"]); ax.set_yticks(range(3), ["Tier 1", "Tier 2", "Tier 3"])
        ax.set_xlabel("Predicted"); ax.set_ylabel("True"); ax.set_title(f"Normalized confusion matrix\n{experiment_id}")
        fig.colorbar(image, ax=ax); fig.tight_layout()
        path = output_directory / f"confusion_matrix_{experiment_id}.png"; fig.savefig(path, dpi=200); plt.close(fig)
        confusion_paths.append(str(path))
    index_path = output_directory / "plot_index.json"
    index_path.write_text(json.dumps({"macro_f1": str(macro_plot), "seed_variation": str(variation_plot),
        "primary_metrics": str(metrics_plot), "per_tier_f1": str(tier_plot),
        "confusion_matrices": confusion_paths}, indent=2) + "\n", encoding="utf-8")
    return {"raw_csv": raw_path, "summary_csv": summary_path, "summary_json": json_path,
            "markdown": md_path, "macro_f1_plot": macro_plot, "variation_plot": variation_plot,
            "primary_metrics_plot": metrics_plot, "per_tier_plot": tier_plot, "plot_index": index_path}
