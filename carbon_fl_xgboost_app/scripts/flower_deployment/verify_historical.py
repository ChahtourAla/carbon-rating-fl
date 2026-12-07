"""Compare an instrumented emulation replay with saved historical validation evidence."""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import numpy as np
import pandas as pd
import xgboost as xgb

from carbon_fl_xgboost.scenario_a import load_scenario_a_validation


def verify(replay: Path, historical: Path, bundle: Path, scenario: str) -> dict:
    current = list(csv.DictReader((replay / "metrics_history.csv").open(encoding="utf-8", newline="")))
    original_name = "metrics_history.csv" if scenario == "A" else "history.csv"
    previous = list(csv.DictReader((historical / original_name).open(encoding="utf-8", newline="")))
    if len(current) != len(previous) or not current:
        raise ValueError("Historical and replay round counts differ")
    original_round, original_score = ("round", "val_f1_macro") if scenario == "A" else ("cycle", "validation_macro_f1")
    if any(int(a["round"]) != int(b[original_round]) for a, b in zip(current, previous)):
        raise ValueError("Historical and replay round numbering differs")
    max_difference = max(abs(float(a["val_f1_macro"]) - float(b[original_score])) for a, b in zip(current, previous))
    replay_frozen = json.loads((replay / "frozen" / "frozen_configuration.json").read_text(encoding="utf-8"))
    if scenario == "A":
        historical_frozen = json.loads((historical / "frozen" / "frozen_configuration.json").read_text(encoding="utf-8"))
        best_round = historical_frozen["best_round"]
        model = xgb.Booster(); model.load_model(historical / "candidate_model.json")
        reference_probabilities = model.predict(load_scenario_a_validation(bundle))
    else:
        # The diagnostic tracks the first strict improvement, rather than the
        # highest-accuracy tie. Its history records no separate best-round field.
        best_round, best_score = 0, -1.0
        for row in previous:
            score = float(row[original_score])
            if score > best_score + 1e-12:
                best_score, best_round = score, int(row[original_round])
        saved = pd.read_csv(historical / "validation_predictions.csv", low_memory=False)
        validation = pd.read_csv(bundle / "shared_human_validation.csv", usecols=["project_group_id"])
        merged = validation.merge(saved, left_on="project_group_id", right_on="project_id", how="left", validate="one_to_one", sort=False)
        if merged["predicted_label"].isna().any():
            raise ValueError("Saved diagnostic predictions do not cover validation rows")
        reference_probabilities = merged[["probability_0", "probability_1", "probability_2"]].to_numpy()
    probabilities = np.load(replay / "validation_probabilities.npy", allow_pickle=False)
    if probabilities.shape != reference_probabilities.shape:
        raise ValueError("Historical and replay probability shapes differ")
    max_probability_difference = float(np.max(np.abs(probabilities - reference_probabilities)))
    checks = {"validation_history": max_difference <= 1e-9,
              "best_round": int(replay_frozen["best_round"]) == int(best_round),
              "probabilities": max_probability_difference <= 1e-6,
              "labels": bool(np.array_equal(probabilities.argmax(axis=1), reference_probabilities.argmax(axis=1)))}
    return {"status": "PASS" if all(checks.values()) else "FAIL", "checks": checks,
            "rounds": len(current), "max_validation_f1_difference": max_difference,
            "max_probability_difference": max_probability_difference,
            "historical_round_hashes": "unavailable; original history does not record per-round hashes"}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    for option in ("replay", "historical", "bundle"):
        parser.add_argument(f"--{option}", type=Path, required=True)
    parser.add_argument("--scenario", choices=["A", "B"], required=True)
    args = parser.parse_args()
    try:
        report = verify(args.replay, args.historical, args.bundle, args.scenario)
    except (OSError, ValueError, KeyError, TypeError) as exc:
        report = {"status": "FAIL", "error": str(exc)}
    path = args.replay / "historical_parity_report.json"
    if path.exists():
        raise FileExistsError(path)
    path.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    if report["status"] != "PASS":
        raise SystemExit(1)


if __name__ == "__main__":
    main()
