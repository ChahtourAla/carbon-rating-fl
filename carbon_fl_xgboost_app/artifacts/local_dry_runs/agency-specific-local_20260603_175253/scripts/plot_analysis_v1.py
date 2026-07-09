"""Generate core analysis plots for the CADT-aware fixed-plan FL results."""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd


ANALYSIS_DIR = Path("artifacts/analysis_v1")
PLOTS_DIR = ANALYSIS_DIR / "plots"


def _load_csv(path: Path) -> pd.DataFrame:
    if not path.exists():
        raise FileNotFoundError(f"Missing required input file: {path}")
    return pd.read_csv(path)


def _coerce_numeric(df: pd.DataFrame, columns: list[str]) -> pd.DataFrame:
    df = df.copy()
    for column in columns:
        if column in df.columns:
            df[column] = pd.to_numeric(df[column], errors="coerce")
    return df


def _to_bool(series: pd.Series) -> pd.Series:
    if pd.api.types.is_bool_dtype(series):
        return series.fillna(False)
    return series.astype(str).str.lower().map({"true": True, "false": False}).fillna(False)


def _apply_style() -> None:
    plt.style.use("seaborn-v0_8-whitegrid")
    plt.rcParams.update(
        {
            "figure.dpi": 150,
            "savefig.dpi": 200,
            "axes.titlesize": 14,
            "axes.labelsize": 11,
            "axes.titleweight": "bold",
            "axes.spines.top": False,
            "axes.spines.right": False,
            "legend.frameon": False,
        }
    )


def _save(fig: plt.Figure, out_path: Path) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def _line_plot(
    df: pd.DataFrame,
    y_col: str,
    title: str,
    ylabel: str,
    out_path: Path,
    color: str,
) -> None:
    plot_df = df.sort_values("node_count").copy()
    fig, ax = plt.subplots(figsize=(8.5, 4.8))
    ax.plot(
        plot_df["node_count"],
        plot_df[y_col],
        color=color,
        marker="o",
        linewidth=2.2,
        markersize=7,
    )
    ax.set_title(title)
    ax.set_xlabel("Node Count")
    ax.set_ylabel(ylabel)
    ax.set_xticks(sorted(plot_df["node_count"].dropna().unique()))
    for row in plot_df.itertuples(index=False):
        if pd.notna(getattr(row, y_col)):
            ax.annotate(
                f"{getattr(row, y_col):.3f}",
                (row.node_count, getattr(row, y_col)),
                textcoords="offset points",
                xytext=(0, 7),
                ha="center",
                fontsize=8,
            )
    _save(fig, out_path)


def _family_label(row: pd.Series) -> str:
    mode = str(row.get("mode", "")).lower()
    if mode == "iid":
        return "IID"
    if mode == "dirichlet":
        return "Dirichlet"

    if _to_bool(pd.Series([row.get("is_smoke_run", False)])).iloc[0]:
        return "Smoke"
    if _to_bool(pd.Series([row.get("refinement_used", False)])).iloc[0]:
        return "Agency: CADT-lite refinement"
    if _to_bool(pd.Series([row.get("cadt_lite_used", False)])).iloc[0]:
        return "Agency: CADT-lite"

    active = str(row.get("active_agencies", "")).lower()
    cadt_used = _to_bool(pd.Series([row.get("cadt_used", False)])).iloc[0]
    if active == "calyx,bezero,sylvera" and not cadt_used:
        return "Agency: human-only"
    if active == "calyx,bezero,sylvera,cadt" and cadt_used:
        return "Agency: human + raw CADT"
    if cadt_used:
        return "Agency: partial + CADT"
    return "Agency: partial human-only"


def _plot_trial_distribution(combined_trials: pd.DataFrame, out_path: Path) -> None:
    df = combined_trials.copy()
    df["family"] = df.apply(_family_label, axis=1)
    df = df[df["family"].isin(
        [
            "IID",
            "Dirichlet",
            "Agency: human-only",
            "Agency: human + raw CADT",
            "Agency: CADT-lite",
            "Agency: CADT-lite refinement",
        ]
    )].copy()

    order = [
        "IID",
        "Dirichlet",
        "Agency: human-only",
        "Agency: human + raw CADT",
        "Agency: CADT-lite",
        "Agency: CADT-lite refinement",
    ]
    data = [df.loc[df["family"] == label, "final_test_f1_macro"].dropna() for label in order]

    fig, ax = plt.subplots(figsize=(10.5, 5.4))
    box = ax.boxplot(data, patch_artist=True, tick_labels=order, showfliers=False)
    colors = ["#2a6f97", "#7f5539", "#386641", "#bc6c25", "#6a4c93", "#c1121f"]
    for patch, color in zip(box["boxes"], colors):
        patch.set_facecolor(color)
        patch.set_alpha(0.75)
    for median in box["medians"]:
        median.set_color("#111111")
        median.set_linewidth(1.4)
    ax.set_title("Trial Distribution by Run Family")
    ax.set_ylabel("Final Test F1-Macro")
    ax.set_xlabel("Run Family")
    ax.tick_params(axis="x", rotation=18)
    _save(fig, out_path)


def _plot_val_test_scatter(combined_trials: pd.DataFrame, out_path: Path) -> None:
    df = combined_trials.copy()
    df["family"] = df.apply(_family_label, axis=1)
    df = df[df["family"] != "Smoke"].copy()

    palette = {
        "IID": "#2a6f97",
        "Dirichlet": "#7f5539",
        "Agency: human-only": "#386641",
        "Agency: human + raw CADT": "#bc6c25",
        "Agency: CADT-lite": "#6a4c93",
        "Agency: CADT-lite refinement": "#c1121f",
        "Agency: partial + CADT": "#9c6644",
        "Agency: partial human-only": "#5f6f52",
    }

    fig, ax = plt.subplots(figsize=(8.3, 6.5))
    for family, group in df.groupby("family"):
        ax.scatter(
            group["best_val_f1_macro"],
            group["final_test_f1_macro"],
            s=22,
            alpha=0.65,
            label=family,
            color=palette.get(family, "#4c566a"),
            edgecolors="none",
        )

    min_val = min(df["best_val_f1_macro"].min(), df["final_test_f1_macro"].min())
    max_val = max(df["best_val_f1_macro"].max(), df["final_test_f1_macro"].max())
    ax.plot([min_val, max_val], [min_val, max_val], linestyle="--", linewidth=1.1, color="#444444")
    ax.set_title("Validation vs Final Test F1-Macro")
    ax.set_xlabel("Best Validation F1-Macro")
    ax.set_ylabel("Final Test F1-Macro")
    ax.legend(loc="best", fontsize=8)
    _save(fig, out_path)


def _agency_label(row: pd.Series) -> str:
    scenario = str(row.get("scenario_type", "agency"))
    agencies = str(row.get("active_agencies", ""))
    nodes = int(row.get("node_count", 0)) if pd.notna(row.get("node_count")) else 0
    return f"{scenario} | {agencies} | {nodes} nodes"


def _plot_agency_scenarios(agency_df: pd.DataFrame, out_path: Path) -> None:
    plot_df = agency_df.copy()
    plot_df["label"] = plot_df.apply(_agency_label, axis=1)
    plot_df = plot_df.sort_values("final_test_f1_macro", ascending=True)
    colors = {
        "human-only agency": "#386641",
        "partial human-only agency": "#5f6f52",
        "human + raw CADT": "#bc6c25",
        "partial agency + raw CADT": "#dda15e",
        "human + CADT-lite": "#6a4c93",
        "human + CADT-lite reliability-participation": "#7b2cbf",
        "human + CADT-lite refinement": "#c1121f",
    }
    bar_colors = [colors.get(scenario, "#4c566a") for scenario in plot_df["scenario_type"]]

    fig, ax = plt.subplots(figsize=(12.5, 7.6))
    ax.barh(plot_df["label"], plot_df["final_test_f1_macro"], color=bar_colors)
    ax.set_title("Agency Scenario Comparison")
    ax.set_xlabel("Final Test F1-Macro")
    ax.set_ylabel("Scenario")
    _save(fig, out_path)


def _plot_cadt_ablation(cadt_df: pd.DataFrame, out_path: Path) -> None:
    plot_df = cadt_df.copy()
    plot_df = plot_df.sort_values("final_test_f1_macro", ascending=False)
    fig, ax = plt.subplots(figsize=(8.8, 5.2))
    colors = ["#386641", "#bc6c25", "#6a4c93", "#c1121f"]
    ax.bar(plot_df["comparison_group"], plot_df["final_test_f1_macro"], color=colors[: len(plot_df)])
    ax.set_title("CADT Ablation Comparison")
    ax.set_xlabel("Comparison Group")
    ax.set_ylabel("Final Test F1-Macro")
    ax.tick_params(axis="x", rotation=15)
    for row in plot_df.itertuples(index=False):
        ax.annotate(
            f"{row.final_test_f1_macro:.3f}",
            (row.comparison_group, row.final_test_f1_macro),
            textcoords="offset points",
            xytext=(0, 6),
            ha="center",
            fontsize=8,
        )
    _save(fig, out_path)


def generate_plots(analysis_dir: Path) -> list[Path]:
    _apply_style()

    plots_dir = analysis_dir / "plots"
    plots_dir.mkdir(parents=True, exist_ok=True)

    iid_df = _coerce_numeric(
        _load_csv(analysis_dir / "table_iid_node_comparison.csv"),
        ["node_count", "best_val_f1_macro", "final_test_f1_macro", "val_test_gap_f1_macro"],
    )
    dirichlet_df = _coerce_numeric(
        _load_csv(analysis_dir / "table_dirichlet_node_comparison.csv"),
        ["node_count", "best_val_f1_macro", "final_test_f1_macro", "val_test_gap_f1_macro"],
    )
    agency_df = _coerce_numeric(
        _load_csv(analysis_dir / "table_agency_scenarios.csv"),
        ["node_count", "best_val_f1_macro", "final_test_f1_macro", "val_test_gap_f1_macro"],
    )
    cadt_df = _coerce_numeric(
        _load_csv(analysis_dir / "table_cadt_ablation.csv"),
        ["node_count", "best_val_f1_macro", "final_test_f1_macro", "val_test_gap_f1_macro"],
    )
    combined_trials = _coerce_numeric(
        _load_csv(analysis_dir / "combined_trial_runs.csv"),
        ["best_val_f1_macro", "final_test_f1_macro", "node_count"],
    )

    created: list[Path] = []

    iid_val = plots_dir / "iid_node_count_vs_best_validation_f1_macro.png"
    _line_plot(iid_df, "best_val_f1_macro", "IID: Node Count vs Best Validation F1-Macro", "Best Validation F1-Macro", iid_val, "#2a6f97")
    created.append(iid_val)

    iid_test = plots_dir / "iid_node_count_vs_final_test_f1_macro.png"
    _line_plot(iid_df, "final_test_f1_macro", "IID: Node Count vs Final Test F1-Macro", "Final Test F1-Macro", iid_test, "#1d3557")
    created.append(iid_test)

    iid_gap = plots_dir / "iid_node_count_vs_validation_test_gap_f1_macro.png"
    _line_plot(iid_df, "val_test_gap_f1_macro", "IID: Node Count vs Validation-Test Gap", "Validation-Test Gap (F1-Macro)", iid_gap, "#e76f51")
    created.append(iid_gap)

    dir_val = plots_dir / "dirichlet_node_count_vs_best_validation_f1_macro.png"
    _line_plot(dirichlet_df, "best_val_f1_macro", "Dirichlet: Node Count vs Best Validation F1-Macro", "Best Validation F1-Macro", dir_val, "#7f5539")
    created.append(dir_val)

    dir_test = plots_dir / "dirichlet_node_count_vs_final_test_f1_macro.png"
    _line_plot(dirichlet_df, "final_test_f1_macro", "Dirichlet: Node Count vs Final Test F1-Macro", "Final Test F1-Macro", dir_test, "#6d597a")
    created.append(dir_test)

    dir_gap = plots_dir / "dirichlet_node_count_vs_validation_test_gap_f1_macro.png"
    _line_plot(dirichlet_df, "val_test_gap_f1_macro", "Dirichlet: Node Count vs Validation-Test Gap", "Validation-Test Gap (F1-Macro)", dir_gap, "#d62828")
    created.append(dir_gap)

    trial_dist = plots_dir / "trial_distribution_by_family.png"
    _plot_trial_distribution(combined_trials, trial_dist)
    created.append(trial_dist)

    scatter = plots_dir / "validation_vs_test_f1_macro_scatter.png"
    _plot_val_test_scatter(combined_trials, scatter)
    created.append(scatter)

    agency_plot = plots_dir / "agency_scenario_comparison.png"
    _plot_agency_scenarios(agency_df, agency_plot)
    created.append(agency_plot)

    cadt_plot = plots_dir / "cadt_ablation_comparison.png"
    _plot_cadt_ablation(cadt_df, cadt_plot)
    created.append(cadt_plot)

    return created


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--analysis-dir",
        type=Path,
        default=ANALYSIS_DIR,
        help="Directory containing the analysis CSV tables.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    created = generate_plots(args.analysis_dir)
    print(f"Generated {len(created)} plots in {args.analysis_dir / 'plots'}")
    for path in created:
        print(path.as_posix())


if __name__ == "__main__":
    main()
