"""Compare complete deployment and independently recorded emulation runs."""
from __future__ import annotations

import argparse
import hashlib
import json
from decimal import Decimal
from pathlib import Path

import numpy as np


def read_run(path: Path) -> tuple[list[dict], dict, np.ndarray]:
    # All three files are required. In particular, the original historical V7
    # histories have no per-round model hashes; they cannot establish hash parity.
    telemetry = json.loads((path / "round_telemetry.json").read_text(encoding="utf-8"))
    frozen = json.loads((path / "frozen" / "frozen_configuration.json").read_text(encoding="utf-8"))
    with (path / "validation_probabilities.npy").open("rb") as handle:
        probabilities = np.load(handle, allow_pickle=False)
    if not telemetry or probabilities.ndim != 2 or probabilities.shape[1] != 3:
        raise ValueError("Incomplete round telemetry or invalid validation probabilities")
    if [int(item["round"]) for item in telemetry] != list(range(1, len(telemetry) + 1)):
        raise ValueError("Round telemetry must be contiguous, unique, and start at one")
    if any(not np.isfinite(float(item["validation_macro_f1"])) for item in telemetry):
        raise ValueError("Non-finite validation score")
    model_dir = path / "round_models"
    if model_dir.is_dir():
        for item in telemetry:
            raw = (model_dir / f"round_{int(item['round']):04d}.json").read_bytes()
            if hashlib.sha256(raw).hexdigest() != item.get("model_sha256"):
                raise ValueError("Round model bytes do not match recorded SHA-256")
    if not np.isfinite(probabilities).all():
        raise ValueError("Non-finite validation probabilities")
    return telemetry, frozen, probabilities


def compare(flower: Path, emulation: Path) -> dict:
    left, left_frozen, left_prob = read_run(flower)
    right, right_frozen, right_prob = read_run(emulation)
    def identity(item):
        run = item.get("trial_config", {}).get("run_config", {})
        return run.get("seed"), item.get("scenario")
    def configuration(item):
        run = item.get("trial_config", {}).get("run_config", {})
        keys = ("parity-params-json", "parity-partition-order", "local-epochs",
                "strategy-comparison-cycles", "early-stop-patience", "early-stop-min-rounds",
                "early-stop-min-delta", "class-weight-enabled")
        if any(key not in run for key in keys):
            return None
        scenario = item.get("scenario")
        bundle_key = ("scenario-a-artifact-root" if scenario == "fully_federated_human_only" else
                      "scenario-b-artifact-root" if scenario == "cadt_augmented_federated" else None)
        if bundle_key is None or not run.get(bundle_key):
            return None
        return ((str(Path(run[bundle_key]).resolve()),) + tuple(run[key] for key in keys) +
                tuple(run.get(f"class-weight-{i}", 1.0) for i in range(3)))
    checks = {"same_seed_and_scenario": identity(left_frozen) == identity(right_frozen),
              "same_round_count": len(left) == len(right),
              "same_best_round": left_frozen.get("best_round") == right_frozen.get("best_round"),
              "same_training_configuration": configuration(left_frozen) is not None and
                  configuration(left_frozen) == configuration(right_frozen)}
    if None in identity(left_frozen) or None in identity(right_frozen):
        checks["same_seed_and_scenario"] = False
    max_score_diff = None
    hashes_match = False
    json_equivalent = False
    if checks["same_round_count"]:
        aligned = all(int(a["round"]) == int(b["round"]) for a, b in zip(left, right))
        checks["same_round_numbers"] = aligned
        if aligned:
            diffs = [abs(float(a["validation_macro_f1"]) - float(b["validation_macro_f1"])) for a, b in zip(left, right)]
            max_score_diff = max(diffs)
            hashes_match = all(a.get("model_sha256") and a.get("model_sha256") == b.get("model_sha256") for a, b in zip(left, right))
            if not hashes_match:
                json_equivalent = True
                for a, b in zip(left, right):
                    if not a.get("model_sha256") or not b.get("model_sha256"):
                        json_equivalent = False
                        break
                    if a["model_sha256"] == b["model_sha256"]:
                        continue
                    name = f"round_{int(a['round']):04d}.json"
                    try:
                        first = json.loads((flower / "round_models" / name).read_text(encoding="utf-8"), parse_float=Decimal)
                        second = json.loads((emulation / "round_models" / name).read_text(encoding="utf-8"), parse_float=Decimal)
                    except (OSError, ValueError):
                        json_equivalent = False
                        break
                    if first != second:
                        json_equivalent = False
                        break
    checks["validation_macro_f1_within_1e-9"] = max_score_diff is not None and max_score_diff <= 1e-9
    checks["per_round_models_equal"] = hashes_match or json_equivalent
    max_probability_diff = None
    checks["same_probability_shape"] = left_prob.shape == right_prob.shape
    if checks["same_probability_shape"]:
        max_probability_diff = float(np.max(np.abs(left_prob - right_prob)))
        checks["same_predicted_labels"] = bool(np.array_equal(left_prob.argmax(axis=1), right_prob.argmax(axis=1)))
    else:
        checks["same_predicted_labels"] = False
    checks["probabilities_within_1e-6"] = max_probability_diff is not None and max_probability_diff <= 1e-6
    return {"status": "PASS" if all(checks.values()) else "FAIL", "checks": checks,
            "max_validation_f1_difference": max_score_diff, "max_probability_difference": max_probability_diff,
            "model_hashes_equal": hashes_match,
            "hash_note": ("Hashes differ, but parsed model JSON structures and exact decimal values match."
                          if json_equivalent else "Hashes are compared byte-for-byte; no formatting-only equivalence is inferred.")}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--flower-run", type=Path, required=True)
    parser.add_argument("--emulation-run", type=Path, required=True)
    args = parser.parse_args()
    try:
        report = compare(args.flower_run, args.emulation_run)
    except (OSError, ValueError, KeyError, TypeError, json.JSONDecodeError) as exc:
        report = {"status": "FAIL", "error": str(exc)}
    output = args.flower_run / "parity_report.json"
    markdown = args.flower_run / "parity_report.md"
    if output.exists() or markdown.exists():
        raise FileExistsError("Refusing to overwrite an existing parity report")
    output.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    markdown.write_text("# Flower parity\n\n```json\n" + json.dumps(report, indent=2) + "\n```\n", encoding="utf-8")
    if report["status"] != "PASS":
        raise SystemExit(1)


if __name__ == "__main__":
    main()
