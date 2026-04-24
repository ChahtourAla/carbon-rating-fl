"""Plot server-side metrics history from one or many CSV files."""

import json
import shutil

import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

PLOT_SPECS = [
    ("test_accuracy", "Test Accuracy", "Server Test Accuracy vs Round", "test_accuracy.png"),
    ("test_f1_macro", "Test F1 (Macro)", "Server Test F1 Macro vs Round", "test_f1_macro.png"),
    ("test_f1_weighted", "Test F1 (Weighted)", "Server Test F1 Weighted vs Round", "test_f1_weighted.png"),
]


def _save_plot(
    df: pd.DataFrame,
    y_col: str,
    y_label: str,
    title: str,
    output_path: Path,
) -> None:
    """Save a single line plot for the given metric."""
    fig, ax = plt.subplots()
    ax.plot(df["round"], df[y_col])
    ax.set_xlabel("Round")
    ax.set_ylabel(y_label)
    ax.set_title(title)
    ax.grid(True)
    fig.savefig(output_path, dpi=200, bbox_inches="tight")
    plt.close(fig)

def _plot_single_csv(csv_path: Path, out_dir: Path) -> None:
    """Generate plots for a single metrics CSV."""
    df = pd.read_csv(csv_path).sort_values("round")
    out_dir.mkdir(parents=True, exist_ok=True)
    for y_col, y_label, title, filename in PLOT_SPECS:
        _save_plot(df, y_col, y_label, title, out_dir / filename)


def _parse_group_and_label(csv_path: Path) -> tuple[str, str]:
    """Extract a group name and label from a metrics CSV path.

    For FL HPO runs, use folder structure:
    <client-group>/trial_<id>/metrics_history.csv
    so we group by client count and label by trial id.
    """
    stem = csv_path.stem
    parent = csv_path.parent

    # New HPO layout: artifacts/auto_hpo/<n>_clients/trial_XXXX/metrics_history.csv
    if parent.name.startswith("trial_"):
        label = parent.name
        group = parent.parent.name
        return group, label

    # Backward compatible naming: metrics_r50_e10.csv etc.
    name = stem
    if name.startswith("metrics_"):
        name = name[len("metrics_") :]
    if "_" in name:
        group, label = name.split("_", 1)
    else:
        group, label = "run", name
    return group, label


def _sort_key(label: str):
    """Sort labels numerically when possible, otherwise lexicographically."""
    try:
        return float(label)
    except ValueError:
        return label


def _trial_id_from_path(csv_path: str | Path) -> str:
    """Extract a trial folder name like ``trial_0001`` from a file path."""
    path = Path(csv_path)
    for part in path.parts:
        if part.startswith("trial_"):
            return part
    if path.parent.name.startswith("trial_"):
        return path.parent.name
    return path.stem


def _load_top_trials_for_group(
    hpo_log_path: Path,
    candidates: list[tuple[str, Path]],
    top_k: int,
    top_metric: str,
) -> list[tuple[str, Path]]:
    """Return best-k trial CSVs for a client group using a run log."""
    if top_k <= 0 or not hpo_log_path.exists():
        return candidates

    trial_lookup = {label: path for label, path in candidates}
    best_by_trial: dict[str, float] = {}
    try:
        trials = json.loads(hpo_log_path.read_text(encoding="utf-8"))
    except Exception:
        return candidates

    for trial in trials:
        trial_id = _trial_id_from_path(trial.get("metrics_file", ""))
        if trial_id not in trial_lookup:
            continue
        metric_value = trial.get(top_metric)
        if not isinstance(metric_value, (int, float)):
            continue
        current_best = best_by_trial.get(trial_id)
        metric_value = float(metric_value)
        if current_best is None or metric_value > current_best:
            best_by_trial[trial_id] = metric_value

    if not best_by_trial:
        return []

    selected = sorted(
        best_by_trial.items(),
        key=lambda item: (-item[1], item[0]),
    )
    top_labels = [label for label, _metric in selected[:top_k]]

    return [(label, trial_lookup[label]) for label in top_labels if label in trial_lookup]


def _sorted_labels(items: list[tuple[str, Path]]) -> list[str]:
    """Sort run labels numerically when possible."""
    return [label for label, _ in sorted(items, key=lambda x: _sort_key(x[0]))]


def _plot_comparison(group: str, items: list[tuple[str, Path]], out_dir: Path) -> None:
    """Generate comparison plots for a group of runs."""
    out_dir.mkdir(parents=True, exist_ok=True)
    for y_col, y_label, title, filename in PLOT_SPECS:
        fig, ax = plt.subplots()
        for label, csv_path in sorted(items, key=lambda x: _sort_key(x[0])):
            df = pd.read_csv(csv_path).sort_values("round")
            ax.plot(df["round"], df[y_col], label=label)
        ax.set_xlabel("Round")
        ax.set_ylabel(y_label)
        ax.set_title(f"{title} ({group})")
        ax.grid(True)
        ax.legend(title=group)
        fig.savefig(out_dir / f"compare_{group}_{filename}", dpi=200, bbox_inches="tight")
        plt.close(fig)


def _cleanup_stale_run_dirs(
    out_dir: Path,
    grouped: dict[str, list[tuple[str, Path]]],
) -> None:
    """Remove stale per-run directories for the groups being regenerated."""
    if not out_dir.exists():
        return

    expected = {
        f"{group}_{label}"
        for group, items in grouped.items()
        for label, _path in items
    }
    active_groups = set(grouped)

    for child in out_dir.iterdir():
        if not child.is_dir():
            continue
        name = child.name
        if not any(name.startswith(f"{group}_") for group in active_groups):
            continue
        if name in expected:
            continue
        shutil.rmtree(child, ignore_errors=True)


def main():
    """Generate plots for accuracy and F1 metrics."""
    p = argparse.ArgumentParser(description="Plot metrics history CSVs.")
    p.add_argument(
        "--csv",
        default="artifacts/metrics_history.csv",
        help="Single metrics CSV to plot (default: artifacts/metrics_history.csv).",
    )
    p.add_argument(
        "--glob",
        default="",
        help="Glob pattern for multiple CSVs (e.g., artifacts/metrics_*.csv).",
    )
    p.add_argument(
        "--per-run",
        action="store_true",
        help="When using --glob, generate per-run plots.",
    )
    p.add_argument(
        "--compare",
        action="store_true",
        help="When using --glob, generate comparison plots by group.",
    )
    p.add_argument(
        "--top-k",
        type=int,
        default=0,
        help=(
            "When provided with --glob and client-group hpo_log.json, keep only this "
            "many best trials per client."
        ),
    )
    p.add_argument(
        "--top-metric",
        default="best_accuracy",
        help="Metric used to rank top-k trials from hpo_log.json (default: best_accuracy).",
    )
    p.add_argument(
        "--out-dir",
        default="artifacts/plots",
        help="Output directory for plots.",
    )
    args = p.parse_args()

    plots_dir = Path(args.out_dir)

    if args.glob:
        paths = sorted(Path().glob(args.glob))
        if not paths:
            raise FileNotFoundError(f"No files matched pattern: {args.glob}")

        if not args.per_run and not args.compare:
            args.per_run = True
            args.compare = True

        grouped: dict[str, list[tuple[str, Path]]] = {}
        for csv_path in paths:
            group, label = _parse_group_and_label(csv_path)
            grouped.setdefault(group, []).append((label, csv_path))

        if args.top_k > 0:
            best_paths: list[tuple[str, Path]] = []
            for group, items in grouped.items():
                group_dir = list(Path().glob(f"artifacts/auto_hpo/{group}"))[0] if Path(
                    "artifacts/auto_hpo", group
                ).exists() else None
                if group_dir is None and Path("artifacts/auto_hpo").exists():
                    group_dir = Path("artifacts/auto_hpo") / group

                hpo_log = Path("artifacts/auto_hpo") / f"{group}_log.json"
                if group_dir is not None:
                    group_log = group_dir / "hpo_log.json"
                    if group_log.exists():
                        hpo_log = group_log

                selected = _load_top_trials_for_group(
                    hpo_log_path=hpo_log,
                    candidates=items,
                    top_k=args.top_k,
                    top_metric=args.top_metric,
                )
                best_paths.extend(selected)
            paths = [path for _, path in best_paths]
            if not paths:
                raise RuntimeError("Top-k filter produced no matches. Check --top-metric.")
            # Rebuild groups to ensure deterministic labels/order.
            grouped = {}
            for csv_path in paths:
                group, label = _parse_group_and_label(csv_path)
                grouped.setdefault(group, []).append((label, csv_path))

        if args.per_run:
            _cleanup_stale_run_dirs(plots_dir, grouped)
            for csv_path in paths:
                group, label = _parse_group_and_label(csv_path)
                run_dir = plots_dir / f"{group}_{label}"
                _plot_single_csv(csv_path, run_dir)

        if args.compare:
            for group, items in grouped.items():
                _plot_comparison(group, items, plots_dir)
    else:
        csv_path = Path(args.csv)
        if not csv_path.exists():
            raise FileNotFoundError(
                "Run 'flwr run .' first so artifacts/metrics_history.csv exists."
            )
        _plot_single_csv(csv_path, plots_dir)

    print("Saved plots to:", plots_dir.resolve())

if __name__ == "__main__":
    main()
