"""Generate round-by-round learning-curve plots for the representative best runs."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import pandas as pd


ANALYSIS_DIR = Path("artifacts/analysis_v1")
TRIAL_RUNS_DIR = Path("artifacts/trial_plan_runs")

TARGET_GROUPS = [
    "best iid",
    "best dirichlet",
    "best human-only agency",
    "best human + raw CADT",
    "best human + CADT-lite",
    "best human + CADT-lite refinement",
]


def _load_csv(path: Path) -> pd.DataFrame:
    if not path.exists():
        raise FileNotFoundError(f"Missing required file: {path}")
    return pd.read_csv(path)


def _load_json(path: Path) -> dict:
    if not path.exists():
        raise FileNotFoundError(f"Missing required file: {path}")
    return json.loads(path.read_text(encoding="utf-8"))


def _apply_style() -> None:
    plt.style.use("seaborn-v0_8-whitegrid")
    plt.rcParams.update(
        {
            "figure.dpi": 150,
            "savefig.dpi": 220,
            "axes.titlesize": 12,
            "axes.titleweight": "bold",
            "axes.labelsize": 10,
            "legend.frameon": False,
            "axes.spines.top": False,
            "axes.spines.right": False,
        }
    )


def _slug(text: str) -> str:
    allowed = []
    for char in text.lower():
        if char.isalnum():
            allowed.append(char)
        else:
            allowed.append("_")
    slug = "".join(allowed)
    while "__" in slug:
        slug = slug.replace("__", "_")
    return slug.strip("_")


def _plot_run_curves(
    metrics_df: pd.DataFrame,
    run_name: str,
    group_name: str,
    best_round: float | int | None,
    out_path: Path,
) -> None:
    numeric_cols = ["round", "val_accuracy", "val_f1_macro", "val_f1_weighted"]
    for column in numeric_cols:
        if column in metrics_df.columns:
            metrics_df[column] = pd.to_numeric(metrics_df[column], errors="coerce")

    metrics_df = metrics_df.dropna(subset=["round"]).sort_values("round").copy()

    fig, axes = plt.subplots(3, 1, figsize=(10.2, 9.0), sharex=True)
    series_specs = [
        ("val_accuracy", "Validation Accuracy", "#1d3557"),
        ("val_f1_macro", "Validation F1-Macro", "#6a4c93"),
        ("val_f1_weighted", "Validation F1-Weighted", "#2a9d8f"),
    ]

    for ax, (column, title, color) in zip(axes, series_specs):
        if column not in metrics_df.columns:
            ax.text(0.5, 0.5, f"{column} not available", ha="center", va="center", transform=ax.transAxes)
            ax.set_title(title)
            continue

        ax.plot(
            metrics_df["round"],
            metrics_df[column],
            color=color,
            linewidth=2.2,
            marker="o",
            markersize=4.5,
        )
        ax.set_title(title)
        ax.set_ylabel("Score")

        best_idx = metrics_df[column].idxmax()
        best_row = metrics_df.loc[best_idx]
        ax.scatter(best_row["round"], best_row[column], color="#c1121f", s=28, zorder=3)
        ax.annotate(
            f"{best_row[column]:.3f}",
            (best_row["round"], best_row[column]),
            xytext=(6, 6),
            textcoords="offset points",
            fontsize=8,
        )

        if best_round is not None and pd.notna(best_round):
            ax.axvline(float(best_round), color="#444444", linestyle="--", linewidth=1.0)

    axes[-1].set_xlabel("Federated Round")
    if "round" in metrics_df.columns:
        axes[-1].set_xticks(metrics_df["round"].astype(int).tolist())
    fig.suptitle(f"{group_name}: {run_name}", fontsize=14, fontweight="bold")

    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def generate_learning_curves(analysis_dir: Path, trial_runs_dir: Path) -> dict[str, Path | list[Path]]:
    _apply_style()

    recommended = _load_csv(analysis_dir / "table_final_recommended_runs.csv")
    selected = recommended[recommended["comparison_group"].isin(TARGET_GROUPS)].copy()
    selected = selected.drop_duplicates(subset=["comparison_group"], keep="first")
    selected = selected.set_index("comparison_group").loc[TARGET_GROUPS].reset_index()

    learning_dir = analysis_dir / "plots" / "learning_curves"
    learning_dir.mkdir(parents=True, exist_ok=True)

    index_rows: list[dict[str, object]] = []
    created_plots: list[Path] = []

    for row in selected.itertuples(index=False):
        run_folder_relative = Path(str(row.run_folder_relative))
        run_dir = trial_runs_dir / run_folder_relative.name
        if not run_dir.exists():
            raise FileNotFoundError(f"Run directory does not exist: {run_dir}")

        best_run = _load_json(run_dir / "best_run.json")
        trial_id = int(best_run["trial_id"])
        trial_dir = run_dir / f"trial_{trial_id:04d}"
        metrics_path = trial_dir / "metrics_history.csv"
        metrics_df = _load_csv(metrics_path)

        plot_name = f"{_slug(str(row.comparison_group))}__{_slug(str(row.run_name))}_learning_curve.png"
        plot_path = learning_dir / plot_name
        _plot_run_curves(
            metrics_df=metrics_df,
            run_name=str(row.run_name),
            group_name=str(row.comparison_group),
            best_round=best_run.get("best_round"),
            out_path=plot_path,
        )
        created_plots.append(plot_path)

        index_rows.append(
            {
                "comparison_group": row.comparison_group,
                "run_name": row.run_name,
                "mode": row.mode,
                "node_count": row.node_count,
                "trial_id": trial_id,
                "best_round": best_run.get("best_round"),
                "best_val_accuracy": best_run.get("best_val_accuracy"),
                "best_val_f1_macro": best_run.get("best_val_f1_macro"),
                "best_val_f1_weighted": best_run.get("best_val_f1_weighted"),
                "final_test_accuracy": best_run.get("final_test_accuracy"),
                "final_test_f1_macro": best_run.get("final_test_f1_macro"),
                "final_test_f1_weighted": best_run.get("final_test_f1_weighted"),
                "run_folder_relative": run_folder_relative.as_posix(),
                "trial_folder_relative": Path(run_folder_relative, f"trial_{trial_id:04d}").as_posix(),
                "metrics_history_relative": Path(run_folder_relative, f"trial_{trial_id:04d}", "metrics_history.csv").as_posix(),
                "plot_relative": Path("plots", "learning_curves", plot_name).as_posix(),
            }
        )

    index_df = pd.DataFrame(index_rows)
    index_path = analysis_dir / "learning_curve_index.csv"
    index_df.to_csv(index_path, index=False)

    return {"index_path": index_path, "plots": created_plots}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--analysis-dir", type=Path, default=ANALYSIS_DIR)
    parser.add_argument("--trial-runs-dir", type=Path, default=TRIAL_RUNS_DIR)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    outputs = generate_learning_curves(args.analysis_dir, args.trial_runs_dir)
    print(outputs["index_path"].as_posix())
    for plot_path in outputs["plots"]:
        print(plot_path.as_posix())


if __name__ == "__main__":
    main()
