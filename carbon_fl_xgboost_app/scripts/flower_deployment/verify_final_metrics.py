"""Compare gate-produced aggregate scores with the saved reference scores."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd

METRICS = ("accuracy", "macro_f1", "weighted_f1", "balanced_accuracy")


def verify(final_csv: Path, reference_csv: Path, seed: int, scenario: str) -> dict:
    actual = pd.read_csv(final_csv)
    if len(actual) != 1 or int(actual.iloc[0]["seed"]) != seed:
        raise ValueError("Final gate result has the wrong seed or row count")
    reference = pd.read_csv(reference_csv)
    if scenario == "A":
        matching = reference.loc[(reference.experiment_family == "agency_federation") &
                                 (reference.method == "fedxgb_bagging") & (reference.seed == seed)]
    else:
        matching = reference.loc[(reference.experiment == "cadt_equal") &
                                 (reference["split"] == "test") & (reference.seed == seed)]
    if len(matching) != 1:
        raise ValueError("Reference metrics have missing or duplicate seed")
    differences = {name: abs(float(actual.iloc[0][name]) - float(matching.iloc[0][name])) for name in METRICS}
    return {"status": "PASS" if all(value <= 1e-9 for value in differences.values()) else "FAIL",
            "seed": seed, "scenario": scenario, "absolute_differences": differences}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--final-csv", type=Path, required=True)
    parser.add_argument("--reference-csv", type=Path, required=True)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--scenario", choices=["A", "B"], required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    report = verify(args.final_csv, args.reference_csv, args.seed, args.scenario)
    with args.output.open("x", encoding="utf-8") as handle:
        json.dump(report, handle, indent=2, allow_nan=False)
        handle.write("\n")
    if report["status"] != "PASS":
        raise SystemExit(1)


if __name__ == "__main__":
    main()
