"""Summarize FL sweep results from metrics_history CSV files."""

from __future__ import annotations

import argparse
import re
from pathlib import Path

import pandas as pd


def parse_run_metadata(stem: str) -> tuple[int | None, int | None]:
    """Extract rounds/epochs from filename like metrics_r20_e5."""
    m = re.search(r"_r(\d+)_e(\d+)", stem)
    if not m:
        return None, None
    return int(m.group(1)), int(m.group(2))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--glob",
        default="artifacts/metrics_r*_e*.csv",
        help="Glob pattern for metrics CSVs",
    )
    args = parser.parse_args()

    paths = sorted(Path().glob(args.glob))
    if not paths:
        raise SystemExit(f"No files match: {args.glob}")

    rows: list[dict[str, object]] = []
    for path in paths:
        df = pd.read_csv(path)
        if df.empty:
            continue

        best_idx = df["test_f1_macro"].idxmax()
        best = df.loc[best_idx]
        final = df.iloc[-1]

        rounds, epochs = parse_run_metadata(path.stem)
        rows.append(
            {
                "run": path.stem,
                "rounds": rounds,
                "epochs": epochs,
                "best_round": int(best["round"]),
                "best_f1_macro": float(best["test_f1_macro"]),
                "best_accuracy": float(best["test_accuracy"]),
                "best_f1_weighted": float(best["test_f1_weighted"]),
                "final_round": int(final["round"]),
                "final_f1_macro": float(final["test_f1_macro"]),
                "final_accuracy": float(final["test_accuracy"]),
            }
        )

    summary = pd.DataFrame(rows)
    summary = summary.sort_values(["best_f1_macro", "best_accuracy"], ascending=False)
    pd.set_option("display.max_columns", None)
    pd.set_option("display.width", 200)
    print(summary.to_string(index=False))


if __name__ == "__main__":
    main()
