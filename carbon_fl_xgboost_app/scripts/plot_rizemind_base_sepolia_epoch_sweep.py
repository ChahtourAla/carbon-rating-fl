"""Generate simple comparison plots for a RizeMind public-network epoch sweep."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns


def _repo_root() -> Path:
    return Path(__file__).resolve().parents[1]


def _slug_to_label(slug: str) -> str:
    return slug.replace("-", " ").title()


def _default_input_dir(network_slug: str) -> Path:
    return _repo_root() / "artifacts" / "rizemind_local_chain" / "exports" / f"rizemind-{network_slug}"


def _default_output_dir(network_slug: str) -> Path:
    return _repo_root() / "artifacts" / "rizemind_local_chain" / "plots" / f"rizemind-{network_slug}"


def _read_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def _to_float(value: Any) -> float | None:
    if value is None:
        return None
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def _to_int(value: Any) -> int | None:
    if value is None:
        return None
    try:
        return int(value)
    except (TypeError, ValueError):
        return None


def _discover_run_dirs(input_dir: Path) -> list[Path]:
    run_dirs: list[tuple[int, Path]] = []
    for child in input_dir.iterdir():
        if not child.is_dir():
            continue
        training_config_path = child / "training_config.json"
        run_summary_path = child / "run_summary.json"
        if not training_config_path.exists() or not run_summary_path.exists():
            continue
        config = _read_json(training_config_path)
        local_epochs = _to_int(config.get("local_epochs"))
        if local_epochs is None:
            continue
        run_dirs.append((local_epochs, child))
    return [run_dir for _epochs, run_dir in sorted(run_dirs, key=lambda item: item[0])]


def _load_run_row(run_dir: Path) -> dict[str, Any]:
    config = _read_json(run_dir / "training_config.json")
    summary = _read_json(run_dir / "run_summary.json")

    final_test = summary.get("final_test")
    if not isinstance(final_test, dict):
        final_test_path = run_dir / "final_test_metrics.json"
        final_test = _read_json(final_test_path) if final_test_path.exists() else {}

    latest_validation = summary.get("latest_validation")
    if not isinstance(latest_validation, dict):
        latest_validation = {}

    best_val_f1_macro = _to_float(summary.get("best_val_f1_macro"))
    best_val_accuracy = _to_float(summary.get("best_val_accuracy"))
    test_f1_macro = _to_float(final_test.get("test_f1_macro"))
    test_accuracy = _to_float(final_test.get("test_accuracy"))

    return {
        "run_name": run_dir.name,
        "run_dir": str(run_dir),
        "local_epochs": _to_int(config.get("local_epochs")),
        "num_rounds_configured": _to_int(summary.get("num_rounds_configured")),
        "best_round": _to_int(summary.get("best_round")),
        "rounds_completed": _to_int(summary.get("rounds_completed")),
        "stopped_early": bool(summary.get("stopped_early", False)),
        "best_val_accuracy": best_val_accuracy,
        "best_val_f1_macro": best_val_f1_macro,
        "latest_val_accuracy": _to_float(latest_validation.get("val_accuracy")),
        "latest_val_f1_macro": _to_float(latest_validation.get("val_f1_macro")),
        "test_accuracy": test_accuracy,
        "test_f1_macro": test_f1_macro,
        "test_f1_weighted": _to_float(final_test.get("test_f1_weighted")),
        "val_test_gap_accuracy": (
            best_val_accuracy - test_accuracy
            if best_val_accuracy is not None and test_accuracy is not None
            else None
        ),
        "val_test_gap_f1_macro": (
            best_val_f1_macro - test_f1_macro
            if best_val_f1_macro is not None and test_f1_macro is not None
            else None
        ),
    }


def _load_round_history(run_dir: Path) -> pd.DataFrame:
    history_path = run_dir / "metrics_history.csv"
    if not history_path.exists():
        return pd.DataFrame()
    df = pd.read_csv(history_path)
    if df.empty:
        return df
    config = _read_json(run_dir / "training_config.json")
    df["local_epochs"] = _to_int(config.get("local_epochs"))
    df["run_name"] = run_dir.name
    return df.sort_values("round").reset_index(drop=True)


def _save_figure(fig: plt.Figure, output_path: Path) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=220, bbox_inches="tight")
    plt.close(fig)


def _annotate_best(ax: plt.Axes, x_value: float, y_value: float, label: str) -> None:
    ax.scatter([x_value], [y_value], color="#111827", s=42, zorder=4)
    ax.annotate(
        label,
        xy=(x_value, y_value),
        xytext=(8, 8),
        textcoords="offset points",
        fontsize=10,
        color="#111827",
        bbox={"boxstyle": "round,pad=0.25", "facecolor": "white", "edgecolor": "#cbd5e1"},
    )


def plot_final_test_metrics(summary_df: pd.DataFrame, output_dir: Path, network_label: str) -> None:
    fig, ax = plt.subplots(figsize=(10, 6))
    metric_columns = [
        ("test_accuracy", "Test Accuracy"),
        ("test_f1_macro", "Test F1 Macro"),
        ("test_f1_weighted", "Test F1 Weighted"),
    ]
    for column, label in metric_columns:
        ax.plot(summary_df["local_epochs"], summary_df[column], marker="o", linewidth=2.2, label=label)

    best_row = summary_df.loc[summary_df["test_f1_macro"].idxmax()]
    _annotate_best(
        ax,
        float(best_row["local_epochs"]),
        float(best_row["test_f1_macro"]),
        f"Best macro F1: epoch {int(best_row['local_epochs'])}",
    )

    ax.set_title(f"{network_label}: Final Test Metrics vs Local Epochs")
    ax.set_xlabel("Local Epochs")
    ax.set_ylabel("Score")
    ax.set_xticks(summary_df["local_epochs"])
    ax.set_ylim(0.0, 1.0)
    ax.legend()
    ax.grid(True, alpha=0.3)
    _save_figure(fig, output_dir / "01_final_test_metrics_vs_local_epochs.png")


def plot_best_validation_metrics(summary_df: pd.DataFrame, output_dir: Path, network_label: str) -> None:
    fig, ax = plt.subplots(figsize=(10, 6))
    metric_columns = [
        ("best_val_accuracy", "Best Validation Accuracy"),
        ("best_val_f1_macro", "Best Validation F1 Macro"),
    ]
    for column, label in metric_columns:
        ax.plot(summary_df["local_epochs"], summary_df[column], marker="o", linewidth=2.2, label=label)

    best_row = summary_df.loc[summary_df["best_val_f1_macro"].idxmax()]
    _annotate_best(
        ax,
        float(best_row["local_epochs"]),
        float(best_row["best_val_f1_macro"]),
        f"Best validation macro F1: epoch {int(best_row['local_epochs'])}",
    )

    ax.set_title(f"{network_label}: Best Validation Metrics vs Local Epochs")
    ax.set_xlabel("Local Epochs")
    ax.set_ylabel("Score")
    ax.set_xticks(summary_df["local_epochs"])
    ax.set_ylim(0.0, 1.0)
    ax.legend()
    ax.grid(True, alpha=0.3)
    _save_figure(fig, output_dir / "02_best_validation_metrics_vs_local_epochs.png")


def plot_round_usage(summary_df: pd.DataFrame, output_dir: Path, network_label: str) -> None:
    fig, ax = plt.subplots(figsize=(10, 6))
    x_values = summary_df["local_epochs"].tolist()
    width = 0.36

    best_round_bars = ax.bar(
        [value - width / 2 for value in x_values],
        summary_df["best_round"],
        width=width,
        label="Best Round",
    )
    completed_round_bars = ax.bar(
        [value + width / 2 for value in x_values],
        summary_df["rounds_completed"],
        width=width,
        label="Rounds Completed",
    )

    for bars in [best_round_bars, completed_round_bars]:
        for bar in bars:
            height = bar.get_height()
            ax.annotate(
                f"{int(height)}",
                xy=(bar.get_x() + bar.get_width() / 2, height),
                xytext=(0, 4),
                textcoords="offset points",
                ha="center",
                va="bottom",
                fontsize=9,
            )

    ax.set_title(f"{network_label}: Early Stopping and Training Length")
    ax.set_xlabel("Local Epochs")
    ax.set_ylabel("Round")
    ax.set_xticks(x_values)
    ax.legend()
    ax.grid(True, axis="y", alpha=0.3)
    _save_figure(fig, output_dir / "03_round_usage_vs_local_epochs.png")


def plot_validation_vs_test(summary_df: pd.DataFrame, output_dir: Path, network_label: str) -> None:
    fig, ax = plt.subplots(figsize=(10, 6))
    x_values = summary_df["local_epochs"].tolist()
    width = 0.36

    val_bars = ax.bar(
        [value - width / 2 for value in x_values],
        summary_df["best_val_f1_macro"],
        width=width,
        label="Best Validation F1 Macro",
    )
    test_bars = ax.bar(
        [value + width / 2 for value in x_values],
        summary_df["test_f1_macro"],
        width=width,
        label="Final Test F1 Macro",
    )

    for bars in [val_bars, test_bars]:
        for bar in bars:
            height = bar.get_height()
            ax.annotate(
                f"{height:.3f}",
                xy=(bar.get_x() + bar.get_width() / 2, height),
                xytext=(0, 4),
                textcoords="offset points",
                ha="center",
                va="bottom",
                fontsize=8,
                rotation=90,
            )

    ax.set_title(f"{network_label}: Validation vs Final Test Macro F1")
    ax.set_xlabel("Local Epochs")
    ax.set_ylabel("F1 Macro")
    ax.set_xticks(x_values)
    ax.set_ylim(0.0, 1.0)
    ax.legend()
    ax.grid(True, axis="y", alpha=0.3)
    _save_figure(fig, output_dir / "04_validation_vs_test_macro_f1.png")


def plot_validation_curves_per_epoch(
    history_df: pd.DataFrame,
    output_dir: Path,
    network_label: str,
) -> None:
    per_epoch_dir = output_dir / "05_per_epoch_validation_curves"
    legacy_plot_path = output_dir / "05_validation_macro_f1_by_round.png"
    if legacy_plot_path.exists():
        legacy_plot_path.unlink()
    if per_epoch_dir.exists():
        for png_file in per_epoch_dir.glob("*.png"):
            png_file.unlink()
    per_epoch_dir.mkdir(parents=True, exist_ok=True)

    for local_epochs, epoch_df in history_df.groupby("local_epochs"):
        epoch_df = epoch_df.sort_values("round").reset_index(drop=True)
        fig, axes = plt.subplots(
            nrows=2,
            ncols=1,
            figsize=(11, 9),
            sharex=True,
            gridspec_kw={"height_ratios": [3, 1.3]},
        )
        metrics_ax, loss_ax = axes

        metrics_ax.plot(
            epoch_df["round"],
            epoch_df["val_accuracy"],
            linewidth=2.2,
            marker="o",
            markersize=4,
            label="Validation Accuracy",
        )
        metrics_ax.plot(
            epoch_df["round"],
            epoch_df["val_f1_macro"],
            linewidth=2.2,
            marker="o",
            markersize=4,
            label="Validation F1 Macro",
        )
        metrics_ax.plot(
            epoch_df["round"],
            epoch_df["val_f1_weighted"],
            linewidth=2.2,
            marker="o",
            markersize=4,
            label="Validation F1 Weighted",
        )
        metrics_ax.set_title(
            f"{network_label}: Validation Metrics by Round (Local Epochs = {int(local_epochs)})"
        )
        metrics_ax.set_ylabel("Score")
        metrics_ax.set_ylim(0.0, 1.0)
        metrics_ax.legend()
        metrics_ax.grid(True, alpha=0.3)

        if "loss_aggregated" in epoch_df.columns:
            loss_ax.plot(
                epoch_df["round"],
                epoch_df["loss_aggregated"],
                linewidth=2.0,
                marker="o",
                markersize=3,
                color="#c2410c",
                label="Aggregated Loss",
            )
            loss_ax.set_ylabel("Loss")
            loss_ax.legend()
            loss_ax.grid(True, alpha=0.3)

        loss_ax.set_xlabel("Round")
        _save_figure(
            fig,
            per_epoch_dir / f"validation_metrics_by_round_epoch_{int(local_epochs)}.png",
        )


def write_best_epoch_summary(summary_df: pd.DataFrame, output_dir: Path) -> None:
    best_test_row = summary_df.sort_values(
        ["test_f1_macro", "test_accuracy", "best_val_f1_macro"],
        ascending=[False, False, False],
        na_position="last",
    ).iloc[0]
    best_validation_row = summary_df.sort_values(
        ["best_val_f1_macro", "best_val_accuracy", "test_f1_macro"],
        ascending=[False, False, False],
        na_position="last",
    ).iloc[0]

    payload = {
        "best_final_test_run": {
            "run_name": best_test_row["run_name"],
            "local_epochs": int(best_test_row["local_epochs"]),
            "test_accuracy": float(best_test_row["test_accuracy"]),
            "test_f1_macro": float(best_test_row["test_f1_macro"]),
            "test_f1_weighted": float(best_test_row["test_f1_weighted"]),
            "best_val_f1_macro": float(best_test_row["best_val_f1_macro"]),
        },
        "best_validation_run": {
            "run_name": best_validation_row["run_name"],
            "local_epochs": int(best_validation_row["local_epochs"]),
            "best_val_accuracy": float(best_validation_row["best_val_accuracy"]),
            "best_val_f1_macro": float(best_validation_row["best_val_f1_macro"]),
            "test_f1_macro": float(best_validation_row["test_f1_macro"]),
        },
    }
    (output_dir / "best_epoch_summary.json").write_text(
        json.dumps(payload, indent=2),
        encoding="utf-8",
    )


def build_outputs(input_dir: Path, output_dir: Path, network_label: str) -> None:
    run_dirs = _discover_run_dirs(input_dir)
    if not run_dirs:
        raise FileNotFoundError(f"No valid run folders were found under: {input_dir}")

    summary_df = pd.DataFrame([_load_run_row(run_dir) for run_dir in run_dirs]).sort_values("local_epochs")
    history_frames = [_load_round_history(run_dir) for run_dir in run_dirs]
    history_df = pd.concat([frame for frame in history_frames if not frame.empty], ignore_index=True)

    output_dir.mkdir(parents=True, exist_ok=True)
    summary_df.to_csv(output_dir / "epoch_sweep_summary.csv", index=False)
    summary_df.sort_values(
        ["test_f1_macro", "test_accuracy", "best_val_f1_macro"],
        ascending=[False, False, False],
        na_position="last",
    ).to_csv(output_dir / "epoch_ranking_by_test_f1_macro.csv", index=False)
    write_best_epoch_summary(summary_df, output_dir)

    plot_final_test_metrics(summary_df, output_dir, network_label)
    plot_best_validation_metrics(summary_df, output_dir, network_label)
    plot_round_usage(summary_df, output_dir, network_label)
    plot_validation_vs_test(summary_df, output_dir, network_label)
    if not history_df.empty and "val_f1_macro" in history_df.columns:
        plot_validation_curves_per_epoch(history_df, output_dir, network_label)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Plot a RizeMind public-network epoch sweep.",
    )
    parser.add_argument(
        "--network-slug",
        default="base-sepolia",
        help="Network folder slug used under artifacts, for example base-sepolia or arc-testnet.",
    )
    parser.add_argument(
        "--network-label",
        default="",
        help="Readable label used in plot titles. Defaults to a title-cased version of --network-slug.",
    )
    parser.add_argument(
        "--input-dir",
        default="",
        help="Directory that contains the epoch sweep run folders.",
    )
    parser.add_argument(
        "--output-dir",
        default="",
        help="Directory where plots and summary files will be written.",
    )
    return parser.parse_args()


def main() -> None:
    sns.set_theme(style="whitegrid", context="talk")
    args = parse_args()
    network_label = args.network_label or _slug_to_label(args.network_slug)
    input_dir = Path(args.input_dir) if args.input_dir else _default_input_dir(args.network_slug)
    output_dir = Path(args.output_dir) if args.output_dir else _default_output_dir(args.network_slug)
    build_outputs(input_dir, output_dir, network_label)
    print(f"Plots and summary files were written to: {output_dir.resolve()}")


if __name__ == "__main__":
    main()
