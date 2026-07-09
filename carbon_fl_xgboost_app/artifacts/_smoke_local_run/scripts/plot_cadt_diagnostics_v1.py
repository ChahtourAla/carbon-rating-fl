"""Generate deeper CADT-lite diagnostic plots and summaries."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Iterable

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


ANALYSIS_DIR = Path("artifacts/analysis_v1")
DATA_DIR = Path("data")


def _load_csv(path: Path) -> pd.DataFrame:
    if not path.exists():
        raise FileNotFoundError(f"Missing required file: {path}")
    return pd.read_csv(path)


def _load_json(path: Path) -> dict:
    if not path.exists():
        return {}
    return json.loads(path.read_text(encoding="utf-8"))


def _to_bool(series: pd.Series) -> pd.Series:
    if pd.api.types.is_bool_dtype(series):
        return series.fillna(False)
    return series.astype(str).str.strip().str.lower().map({"true": True, "false": False}).fillna(False)


def _coerce_numeric(df: pd.DataFrame, columns: Iterable[str]) -> pd.DataFrame:
    df = df.copy()
    for column in columns:
        if column in df.columns:
            df[column] = pd.to_numeric(df[column], errors="coerce")
    return df


def _apply_style() -> None:
    plt.style.use("seaborn-v0_8-whitegrid")
    plt.rcParams.update(
        {
            "figure.dpi": 150,
            "savefig.dpi": 220,
            "axes.titlesize": 14,
            "axes.titleweight": "bold",
            "axes.labelsize": 11,
            "legend.frameon": False,
            "axes.spines.top": False,
            "axes.spines.right": False,
        }
    )


def _save(fig: plt.Figure, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)


def _extract_cadt_trials(combined_trials: pd.DataFrame) -> pd.DataFrame:
    df = combined_trials.copy()
    for bool_col in ["cadt_lite_used", "refinement_used", "is_smoke_run"]:
        if bool_col in df.columns:
            df[bool_col] = _to_bool(df[bool_col])

    numeric_cols = [
        "trial_id",
        "node_count",
        "best_val_f1_macro",
        "final_test_f1_macro",
        "val_test_gap_f1_macro",
        "cfg_data.max-cadt-rows",
        "cfg_data.min-domain-score",
        "cfg_data.cadt-weight",
        "cfg_data.domain-weight-floor",
        "cfg_data.cadt-participation-rate",
    ]
    df = _coerce_numeric(df, numeric_cols)

    mask = (
        df.get("mode", "").astype(str).str.lower().eq("agency")
        & df.get("cadt_lite_used", False)
        & ~df.get("is_smoke_run", False)
    )
    if "status" in df.columns:
        mask &= df["status"].astype(str).str.lower().eq("ok")
    df = df.loc[mask].copy()

    rename_map = {
        "cfg_data.max-cadt-rows": "max_cadt_rows",
        "cfg_data.min-domain-score": "min_domain_score",
        "cfg_data.cadt-weight": "cadt_weight",
        "cfg_data.domain-weight-floor": "domain_weight_floor",
        "cfg_data.cadt-participation-rate": "cadt_participation_rate",
    }
    df = df.rename(columns=rename_map)

    keep = [
        "run_name",
        "trial_id",
        "node_count",
        "refinement_used",
        "best_val_f1_macro",
        "final_test_f1_macro",
        "val_test_gap_f1_macro",
        "cadt_participation_rate",
        "cadt_weight",
        "min_domain_score",
        "max_cadt_rows",
        "domain_weight_floor",
    ]
    available = [column for column in keep if column in df.columns]
    return df.loc[:, available].copy()


def _cadt_reliability_rows(train_df: pd.DataFrame) -> pd.Series:
    if "cadt_reliability_score" not in train_df.columns:
        return pd.Series(dtype=float)

    mask = pd.Series(False, index=train_df.index)
    if "source_group" in train_df.columns:
        mask |= train_df["source_group"].astype(str).str.lower().eq("cadt")
    if "agency_name" in train_df.columns:
        mask |= train_df["agency_name"].astype(str).str.lower().eq("cadt")
    if "label_source_type" in train_df.columns:
        mask |= train_df["label_source_type"].astype(str).str.lower().str.contains("cadt", na=False)
    if {"has_human_rating", "has_cadt_predicted"}.issubset(train_df.columns):
        human = pd.to_numeric(train_df["has_human_rating"], errors="coerce").fillna(0)
        cadt = pd.to_numeric(train_df["has_cadt_predicted"], errors="coerce").fillna(0)
        mask |= (human.eq(0) & cadt.eq(1))

    scores = pd.to_numeric(train_df.loc[mask, "cadt_reliability_score"], errors="coerce").dropna()
    return scores[(scores >= 0.0) & (scores <= 1.0)]


def _plot_reliability_distribution(
    reliability_scores: pd.Series,
    summary_json: dict,
    out_path: Path,
) -> bool:
    if reliability_scores.empty:
        return False

    fig, ax = plt.subplots(figsize=(8.6, 5.0))
    ax.hist(reliability_scores, bins=18, color="#6a4c93", alpha=0.82, edgecolor="white")
    ax.set_title("CADT Reliability Score Distribution")
    ax.set_xlabel("CADT Reliability Score")
    ax.set_ylabel("Training Rows")

    stats = summary_json.get("cadt_reliability_score", {})
    for key, color in [("min", "#bc6c25"), ("mean", "#1d3557"), ("max", "#c1121f")]:
        value = stats.get(key)
        if value is not None:
            ax.axvline(value, linestyle="--", linewidth=1.4, color=color, label=f"{key}: {value:.3f}")

    if stats:
        ax.legend(loc="best")

    _save(fig, out_path)
    return True


def _plot_parameter_vs_metric(
    df: pd.DataFrame,
    x_col: str,
    y_col: str,
    title: str,
    xlabel: str,
    ylabel: str,
    out_path: Path,
) -> bool:
    subset = df[[x_col, y_col, "refinement_used"]].copy()
    subset = subset.dropna(subset=[x_col, y_col])
    if subset.empty:
        return False

    subset["refinement_used"] = _to_bool(subset["refinement_used"])

    fig, ax = plt.subplots(figsize=(8.4, 5.0))
    colors = {False: "#6a4c93", True: "#c1121f"}
    labels = {False: "Broad CADT-lite search", True: "CADT-lite refinement"}
    for refinement, group in subset.groupby("refinement_used"):
        ax.scatter(
            group[x_col],
            group[y_col],
            s=30,
            alpha=0.72,
            color=colors[bool(refinement)],
            label=labels[bool(refinement)],
            edgecolors="none",
        )

    unique_x = subset[x_col].nunique(dropna=True)
    if unique_x >= 3:
        fit = np.polyfit(subset[x_col], subset[y_col], deg=1)
        x_vals = np.linspace(subset[x_col].min(), subset[x_col].max(), 120)
        y_vals = np.poly1d(fit)(x_vals)
        ax.plot(x_vals, y_vals, color="#222222", linestyle="--", linewidth=1.3, label="Linear trend")

    ax.set_title(title)
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    ax.legend(loc="best", fontsize=8)
    _save(fig, out_path)
    return True


def _build_explanation(
    diagnostics_df: pd.DataFrame,
    reliability_scores: pd.Series,
    agency_summary: dict,
    out_path: Path,
) -> None:
    lines = [
        "# CADT Diagnostics",
        "",
        "## What These Diagnostics Show",
        "",
        "- The reliability plot shows how strong or weak the current CADT training rows look after the reliability scoring step.",
        "- The parameter plots show how the main CADT-lite controls move with validation and final human-only test performance.",
        "- The CSV file stores the extracted trial-level CADT-lite parameter and performance values so the relationships can be checked directly.",
        "",
    ]

    if not reliability_scores.empty:
        lines.extend(
            [
                "## Reliability Distribution",
                "",
                f"- CADT row-level reliability scores were available from `data/agency_global_train.csv`.",
                f"- Current CADT training rows used for the plot: `{len(reliability_scores)}`.",
                f"- Observed row-level mean reliability: `{reliability_scores.mean():.4f}`.",
            ]
        )
        stats = agency_summary.get("cadt_reliability_score", {})
        if stats:
            lines.append(
                f"- Current materialized agency split summary reports min/mean/max of `{stats.get('min', 'n/a')}`, `{stats.get('mean', 'n/a')}`, `{stats.get('max', 'n/a')}`."
            )
        lines.append("")

    numeric_params = [
        "cadt_participation_rate",
        "cadt_weight",
        "min_domain_score",
        "max_cadt_rows",
        "domain_weight_floor",
    ]
    correlations: list[tuple[str, float]] = []
    for param in numeric_params:
        if param not in diagnostics_df.columns:
            continue
        subset = diagnostics_df[[param, "final_test_f1_macro"]].dropna()
        if subset[param].nunique() < 2:
            continue
        corr = subset[param].corr(subset["final_test_f1_macro"], method="spearman")
        if pd.notna(corr):
            correlations.append((param, float(corr)))

    lines.extend(
        [
            "## Which CADT-lite Parameters Look Most Important",
            "",
        ]
    )

    if correlations:
        ranked = sorted(correlations, key=lambda item: abs(item[1]), reverse=True)
        for name, corr in ranked[:3]:
            direction = "positive" if corr > 0 else "negative"
            pretty = name.replace("_", " ")
            lines.append(f"- `{pretty}` shows one of the strongest monotonic relationships with final test F1 in the current CADT-lite trials. Its Spearman correlation is `{corr:.3f}` ({direction}).")
        lines.append("")
        lines.append("This does not prove causation, but it shows which knobs are moving together with better or worse human-only test performance in the current search space.")
    else:
        lines.append("- There were not enough varying CADT-lite parameter values to rank parameter importance reliably.")

    lines.extend(
        [
            "",
            "## Simple Reading Guide",
            "",
            "- If a point is high on the final test axis, that CADT-lite setting generalized better to human-only test data.",
            "- If lower participation rates or stronger domain filtering sit higher than the others, that means stricter CADT control is helping.",
            "- If larger CADT weights sit lower, that usually means CADT is pushing the model too hard and hurting human-only generalization.",
        ]
    )

    out_path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def generate_diagnostics(analysis_dir: Path, data_dir: Path) -> dict[str, list[Path] | Path]:
    _apply_style()

    diagnostics_dir = analysis_dir / "plots" / "cadt_diagnostics"
    diagnostics_dir.mkdir(parents=True, exist_ok=True)

    combined_trials = _load_csv(analysis_dir / "combined_trial_runs.csv")
    cadt_trials = _extract_cadt_trials(combined_trials)

    diagnostics_csv = analysis_dir / "cadt_parameter_diagnostics.csv"
    cadt_trials.to_csv(diagnostics_csv, index=False)

    agency_train = _load_csv(data_dir / "agency_global_train.csv")
    agency_summary = _load_json(data_dir / "agency_split_summary.json")
    reliability_scores = _cadt_reliability_rows(agency_train)

    created_plots: list[Path] = []

    reliability_plot = diagnostics_dir / "cadt_reliability_score_distribution.png"
    if _plot_reliability_distribution(reliability_scores, agency_summary, reliability_plot):
        created_plots.append(reliability_plot)

    plot_specs = [
        (
            "cadt_participation_rate",
            "best_val_f1_macro",
            "CADT Participation Rate vs Best Validation F1-Macro",
            "CADT Participation Rate",
            "Best Validation F1-Macro",
            diagnostics_dir / "cadt_participation_rate_vs_best_validation_f1_macro.png",
        ),
        (
            "cadt_participation_rate",
            "final_test_f1_macro",
            "CADT Participation Rate vs Final Test F1-Macro",
            "CADT Participation Rate",
            "Final Test F1-Macro",
            diagnostics_dir / "cadt_participation_rate_vs_final_test_f1_macro.png",
        ),
        (
            "cadt_weight",
            "final_test_f1_macro",
            "CADT Weight vs Final Test F1-Macro",
            "CADT Weight",
            "Final Test F1-Macro",
            diagnostics_dir / "cadt_weight_vs_final_test_f1_macro.png",
        ),
        (
            "min_domain_score",
            "final_test_f1_macro",
            "Min Domain Score vs Final Test F1-Macro",
            "Minimum Domain Score",
            "Final Test F1-Macro",
            diagnostics_dir / "min_domain_score_vs_final_test_f1_macro.png",
        ),
        (
            "max_cadt_rows",
            "final_test_f1_macro",
            "Max CADT Rows vs Final Test F1-Macro",
            "Maximum CADT Rows",
            "Final Test F1-Macro",
            diagnostics_dir / "max_cadt_rows_vs_final_test_f1_macro.png",
        ),
    ]

    for x_col, y_col, title, xlabel, ylabel, out_path in plot_specs:
        if _plot_parameter_vs_metric(cadt_trials, x_col, y_col, title, xlabel, ylabel, out_path):
            created_plots.append(out_path)

    explanation_path = analysis_dir / "cadt_diagnostics_explained.md"
    _build_explanation(cadt_trials, reliability_scores, agency_summary, explanation_path)

    return {
        "diagnostics_csv": diagnostics_csv,
        "explanation_path": explanation_path,
        "plots": created_plots,
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--analysis-dir", type=Path, default=ANALYSIS_DIR)
    parser.add_argument("--data-dir", type=Path, default=DATA_DIR)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    outputs = generate_diagnostics(args.analysis_dir, args.data_dir)
    print(outputs["diagnostics_csv"].as_posix())
    print(outputs["explanation_path"].as_posix())
    for plot_path in outputs["plots"]:
        print(plot_path.as_posix())


if __name__ == "__main__":
    main()
