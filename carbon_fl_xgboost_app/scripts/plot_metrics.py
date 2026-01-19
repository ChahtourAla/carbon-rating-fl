"""Plot server-side metrics history from one or many CSV files."""

import argparse
from pathlib import Path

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


def _parse_group_and_label(stem: str) -> tuple[str, str]:
    """Extract a group name and label from a metrics filename stem."""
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

        if args.per_run:
            for csv_path in paths:
                group, label = _parse_group_and_label(csv_path.stem)
                run_dir = plots_dir / f"{group}_{label}"
                _plot_single_csv(csv_path, run_dir)

        if args.compare:
            grouped: dict[str, list[tuple[str, Path]]] = {}
            for csv_path in paths:
                group, label = _parse_group_and_label(csv_path.stem)
                grouped.setdefault(group, []).append((label, csv_path))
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
