"""Summarize completed, parity-checked deployment and ensemble final evaluations."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd

SEEDS = (42, 123, 2026, 777, 1001)
METRICS = ("accuracy", "macro_f1", "weighted_f1", "balanced_accuracy")


def summarize(runs: Path, v7: Path, diagnostic_results: Path, study_manifest: Path, output: Path) -> None:
    if output.exists():
        raise FileExistsError(f"Refusing to overwrite {output}")
    records = []
    manifest = json.loads(study_manifest.read_text(encoding="utf-8-sig"))
    for seed in SEEDS:
        for method in ("uniform", "training_size"):
            path = runs / f"ensemble_20261207_seed{seed}_01" / f"final_{method}" / "final_test_metrics.csv"
            row = pd.read_csv(path).iloc[0]
            records.append({"method": f"ensemble_{method}", "seed": seed, **{k: float(row[k]) for k in METRICS}})
        for scenario in ("a", "b"):
            root = Path(manifest[scenario.upper()][str(seed)])
            training = root / "training"
            parity = json.loads((training / "parity_report.json").read_text(encoding="utf-8"))
            history = json.loads((root / "emulation" / "historical_parity_report.json").read_text(encoding="utf-8"))
            if parity.get("status") != "PASS" or history.get("status") != "PASS":
                raise ValueError(f"Unverified parity for {scenario} seed {seed}")
            scores = pd.read_csv(root / "final" / "final_test_metrics.csv").iloc[0]
            telemetry = json.loads((training / "round_telemetry.json").read_text(encoding="utf-8"))
            timing = json.loads((root / "run_timing.json").read_text(encoding="utf-8-sig"))
            round_bytes = [sum(c["protobuf_bytes_sent"] + c["protobuf_bytes_received"] for c in item["clients"])
                           for item in telemetry]
            records.append({"method": f"flower_{scenario.upper()}", "seed": seed,
                **{k: float(scores[k]) for k in METRICS}, "rounds": len(telemetry),
                "wall_seconds": timing["flower_cli_wall_seconds"],
                "protobuf_bytes_per_round": sum(round_bytes) / len(round_bytes)})
    original = pd.read_csv(v7 / "reports" / "final_test_all_seed_results.csv")
    methods = [("agency_federation", "fedxgb_bagging", "emulation_A"),
               ("centralized", "xgboost", "centralized_xgboost"),
               ("local", "calyx_local_xgboost", "local_calyx"),
               ("local", "bezero_local_xgboost", "local_bezero"),
               ("local", "sylvera_local_xgboost", "local_sylvera")]
    for family, method, name in methods:
        rows = original.loc[(original.experiment_family == family) & (original.method == method)]
        if set(rows.seed) != set(SEEDS) or len(rows) != len(SEEDS):
            raise ValueError(f"Incomplete V7 result coverage for {name}")
        for row in rows.to_dict("records"):
            records.append({"method": name, "seed": int(row["seed"]), **{k: float(row[k]) for k in METRICS}})
    diagnostic = pd.read_csv(diagnostic_results)
    rows = diagnostic.loc[(diagnostic.experiment == "cadt_equal") & (diagnostic.split == "test")]
    if set(rows.seed) != set(SEEDS) or len(rows) != len(SEEDS):
        raise ValueError("Incomplete diagnostic reference coverage")
    for row in rows.to_dict("records"):
        records.append({"method": "emulation_B_equal", "seed": int(row["seed"]), **{k: float(row[k]) for k in METRICS}})
    frame = pd.DataFrame(records)
    summary = []
    for method, group in frame.groupby("method", sort=True):
        if set(group.seed) != set(SEEDS) or len(group) != len(SEEDS):
            raise ValueError(f"Incomplete seed coverage for {method}")
        row = {"method": method, "seeds": len(group)}
        for metric in METRICS:
            row[metric + "_mean"] = float(group[metric].mean())
            row[metric + "_sample_sd"] = float(group[metric].std(ddof=1))
        for metric in ("rounds", "wall_seconds", "protobuf_bytes_per_round"):
            row["mean_" + metric] = float(group[metric].mean()) if metric in group and group[metric].notna().all() else None
        summary.append(row)
    output.mkdir(parents=True, exist_ok=False)
    pd.DataFrame(summary).to_csv(output / "flower_deployment_summary.csv", index=False)
    frame.to_csv(output / "per_seed_metrics.csv", index=False)
    text = ("# Flower deployment summary\n\nFive seeds; sample standard deviation. "
            "Byte counts are serialized Flower Message sizes and exclude transport overhead. "
            "Training durations and data partitions differ by method.\n\n" +
            pd.DataFrame(summary).to_markdown(index=False) + "\n")
    (output / "flower_deployment_summary.md").write_text(text, encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    for option in ("runs", "v7", "diagnostic-results", "study-manifest", "output"):
        parser.add_argument(f"--{option}", type=Path, required=True)
    args = parser.parse_args()
    summarize(args.runs, args.v7, args.diagnostic_results, args.study_manifest, args.output)


if __name__ == "__main__":
    main()
