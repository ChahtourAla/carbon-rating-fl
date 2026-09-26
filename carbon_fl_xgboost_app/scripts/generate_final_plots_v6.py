"""Generate paper-only v6 comparison tables and figures from structured results.

This script never loads datasets, preprocessors, models, validation records, or
test records. It consumes only previously generated aggregate result tables.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


def _write_table(frame: pd.DataFrame, stem: Path) -> None:
    frame.to_csv(stem.with_suffix(".csv"), index=False, lineterminator="\n")
    stem.with_suffix(".md").write_text(frame.to_markdown(index=False) + "\n", encoding="utf-8")


def _plot(frame: pd.DataFrame, label: str, output: Path, title: str) -> None:
    values = frame["macro_f1_mean"].astype(float).to_numpy()
    errors = frame["macro_f1_std"].astype(float).fillna(0).to_numpy()
    fig, ax = plt.subplots(figsize=(8.2, 4.8))
    x = np.arange(len(frame))
    ax.bar(x, values, yerr=errors, capsize=4, color="#3B6EA8", edgecolor="black", linewidth=.5)
    ax.set_xticks(x, frame[label], rotation=25, ha="right")
    ax.set_ylabel("Macro-F1")
    ax.set_title(title)
    ax.set_ylim(0, min(1.0, max(values + errors) + .12))
    ax.grid(axis="y", alpha=.25)
    fig.tight_layout()
    fig.savefig(output, dpi=300, bbox_inches="tight")
    fig.savefig(output.with_suffix(".pdf"), bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-root", type=Path, required=True)
    args = parser.parse_args()
    root = args.run_root.resolve()
    reports = root / "reports"
    package = root / "paper_results_v6"
    tables = package / "comparison_tables"
    figures = package / "figures"
    if tables.exists() or figures.exists():
        raise FileExistsError("Paper comparison tables or figures already exist; refusing overwrite")
    tables.mkdir(parents=True)
    figures.mkdir(parents=True)

    final = pd.read_csv(reports / "final_test_mean_std.csv")
    keep = ["experiment_family", "method", "partition", "accuracy_mean", "accuracy_std",
            "balanced_accuracy_mean", "balanced_accuracy_std", "macro_precision_mean",
            "macro_precision_std", "macro_recall_mean", "macro_recall_std", "macro_f1_mean",
            "macro_f1_std", "weighted_f1_mean", "weighted_f1_std"]
    final = final[keep].copy()
    final["macro_f1_mean_std"] = final.apply(
        lambda r: f"{r.macro_f1_mean:.4f} ± {r.macro_f1_std:.4f}", axis=1)

    centralized = final[final.experiment_family.eq("centralized")].copy()
    local = final[final.experiment_family.eq("local")].copy()
    agency = final[final.experiment_family.eq("agency_federation")].copy()
    controlled = final[final.experiment_family.eq("controlled_federation")].copy()
    cadt = final[final.experiment_family.eq("cadt")].copy()

    _write_table(centralized, tables / "centralized_baseline_table")
    _write_table(local, tables / "local_baseline_table")
    _write_table(pd.concat([local, agency], ignore_index=True), tables / "local_vs_agency_federated_table")
    _write_table(pd.concat([centralized[centralized.method.eq("xgboost")], agency], ignore_index=True),
                 tables / "centralized_vs_agency_federated_table")
    _write_table(pd.concat([controlled, agency], ignore_index=True), tables / "controlled_heterogeneity_table")
    _write_table(pd.concat([agency, controlled], ignore_index=True), tables / "fedxgb_strategy_table")
    _write_table(cadt, tables / "cadt_ablation_table")
    _write_table(cadt[cadt.method.isin(["human_only", "final_confidence_reliability_aware"])],
                 tables / "human_only_vs_final_reliability_table")

    display = {
        "logistic_regression": "Logistic Regression", "random_forest": "Random Forest",
        "lightgbm": "LightGBM", "catboost": "CatBoost", "xgboost": "XGBoost",
        "calyx_local_xgboost": "Calyx Local", "bezero_local_xgboost": "BeZero Local",
        "sylvera_local_xgboost": "Sylvera Local", "fedxgb_bagging": "FedXgbBagging",
        "fedxgb_cyclic": "FedXgbCyclic", "human_only": "Human only",
        "human_raw_cadt": "Raw CADT", "human_filtered_cadt": "Filtered CADT",
        "human_weighted_cadt": "Weighted CADT",
        "human_filtered_weighted_cadt": "Filtered + weighted",
        "final_confidence_reliability_aware": "Final reliability-aware",
    }
    centralized["display"] = centralized.method.map(display)
    _plot(centralized, "display", figures / "centralized_macro_f1.png",
          "Centralized Baselines on the Held-Out Test Set")
    lf = pd.concat([local, agency], ignore_index=True); lf["display"] = lf.method.map(display)
    _plot(lf, "display", figures / "local_vs_federated_macro_f1.png",
          "Agency-Local versus Agency-Federated XGBoost")
    cadt["display"] = cadt.method.map(display)
    _plot(cadt, "display", figures / "cadt_ablation_macro_f1.png",
          "CADT Ablations on the Held-Out Test Set")

    order = ["iid", "dirichlet_alpha_1_0", "dirichlet_alpha_0_5", "dirichlet_alpha_0_1"]
    labels = ["IID", "Dirichlet 1.0", "Dirichlet 0.5", "Dirichlet 0.1"]
    fig, ax = plt.subplots(figsize=(7.6, 4.8))
    for strategy, marker in [("fedxgb_bagging", "o"), ("fedxgb_cyclic", "s")]:
        part = controlled[controlled.method.eq(strategy)].set_index("partition").loc[order]
        ax.errorbar(np.arange(4), part.macro_f1_mean, yerr=part.macro_f1_std,
                    marker=marker, capsize=4, linewidth=2, label=display[strategy])
    ax.set_xticks(np.arange(4), labels); ax.set_ylabel("Macro-F1")
    ax.set_title("Federated Performance under Increasing Heterogeneity")
    ax.grid(alpha=.25); ax.legend(); fig.tight_layout()
    fig.savefig(figures / "heterogeneity_macro_f1.png", dpi=300, bbox_inches="tight")
    fig.savefig(figures / "heterogeneity_macro_f1.pdf", bbox_inches="tight"); plt.close(fig)

    reliability = pd.read_csv(reports / "reliability_component_ablations_mean_std.csv")
    reliability["display"] = reliability.variant_id.str.replace("_", " ").str.title()
    _plot(reliability, "display", figures / "reliability_component_ablation_macro_f1.png",
          "Reliability-Component Ablations (Validation Only)")

    coefficients = pd.read_csv(reports / "coefficient_sensitivity_mean_std.csv")
    coefficients["display"] = coefficients.candidate_id.str.replace("_", " ").str.title()
    _plot(coefficients, "display", figures / "coefficient_sensitivity_macro_f1.png",
          "Coefficient Sensitivity (Validation Only)")

    from generate_paper_reports_v5 import grouped_plot, tier_metric_panel, GLOBAL
    raw = pd.read_csv(reports / "final_test_all_seed_results.csv")
    raw["comparison"] = raw["method"] + " / " + raw["partition"]
    for family, frame in raw.groupby("experiment_family"):
        grouped_plot(frame, "comparison", GLOBAL, figures / f"{family}_all_test_metrics.png",
                     f"{family.replace('_', ' ').title()}: held-out test metrics")
        tier_metric_panel(frame, "comparison", figures / f"{family}_test_per_tier.png",
                          f"{family.replace('_', ' ').title()}: held-out per-tier metrics")

    readme = """# README for paper writing

All final-test tables come from frozen configurations evaluated exactly once. Reliability-component and coefficient-sensitivity outputs are validation-only.

## Data and Problem Definition
Use the repository's versioned dataset manifest, label-mapping report, feature report, and agency-heterogeneity analysis. This package does not duplicate raw data.

## Experimental Protocol
Use `final_evaluation_manifest_v6.json`, `final_test_access_manifest.json`, and the completion report to document seeds, frozen configurations, hashes, and one-time test access.

## Methods
Use the comparison-table method names together with the maintained repository configurations. Do not infer methodology from metric tables alone.

## CADT Method
Use `reliability_component_ablations_*`, `coefficient_sensitivity_*`, and `comparison_tables/cadt_ablation_table.*`. Reliability studies are validation-only.

## Experimental Results
Use `final_test_mean_std.csv` as the authoritative aggregate table, `final_test_all_seed_results.csv` for raw seed results, and the files in `comparison_tables/` and `figures/` for paper presentation.

## Discussion
Interpret the actual v6 tables, uncertainty across seeds, and tier-coverage warnings. Do not assume a method improves performance before examining these results.

## Limitations
State that five seeds are used, final-test access is complete, small mean differences must not be overstated, agency labels are not environmental ground truth, and the reliability indicators are metadata heuristics.
"""
    (package / "README_FOR_PAPER_WRITING.md").write_text(readme, encoding="utf-8")
    print(f"Generated {len(list(tables.glob('*')))} table files and {len(list(figures.glob('*')))} figure files")


if __name__ == "__main__":
    main()
