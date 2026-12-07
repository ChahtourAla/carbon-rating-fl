"""Verify a portable summary evidence bundle without data access or ML dependencies.

Hashes detect changes relative to the supplied manifest; they do not authenticate
the publisher or independently establish the correctness of the original models.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
from pathlib import Path, PurePosixPath
import statistics


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def read_csv(path):
    with Path(path).open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def safe_path(root, name):
    relative = PurePosixPath(name)
    if relative.is_absolute() or ".." in relative.parts or "\\" in name or ":" in name:
        raise ValueError(f"Unsafe manifest path: {name}")
    path = (root / name).resolve()
    if not path.is_relative_to(root.resolve()):
        raise ValueError(f"Path escapes bundle: {name}")
    return path


def verify(root):
    root = Path(root).resolve()
    manifest = json.loads((root / "manifest.json").read_text(encoding="utf-8"))
    if manifest["schema"] != 1:
        raise ValueError("Unsupported evidence schema")
    required = {"results/per_seed_metrics.csv", "results/aggregate_metrics.csv",
                "results/student_budgets.json", "results/feature_inventory.csv",
                "label_mapping.json", "TREE_UPDATES.md", "REPRODUCE.md", "README.md"}
    if not required <= manifest["files"].keys():
        raise ValueError("Manifest omits required evidence")
    for name, expected in manifest["files"].items():
        path = safe_path(root, name)
        if not path.is_file() or digest(path) != expected:
            raise ValueError(f"Missing or modified evidence: {name}")
    seeds = set(manifest["seeds"])
    methods = set(manifest["methods"])
    if len(seeds) != len(manifest["seeds"]) or len(seeds) < 2:
        raise ValueError("Invalid seed contract")
    if len(methods) != len(manifest["methods"]) or not methods:
        raise ValueError("Invalid method contract")
    groups = {}
    for row in read_csv(root / "results/per_seed_metrics.csv"):
        name, seed = row["experiment"], int(row["seed"])
        if name.startswith("reference__") or name not in methods or row["split"] != "test":
            raise ValueError("Unexpected method or evaluation split")
        group = groups.setdefault(name, {})
        if seed in group or seed not in seeds:
            raise ValueError("Duplicate or unexpected method/seed")
        score = float(row["macro_f1"])
        if not math.isfinite(score) or not 0 <= score <= 1:
            raise ValueError("Invalid Macro-F1")
        group[seed] = score
    if set(groups) != methods or any(set(g) != seeds for g in groups.values()):
        raise ValueError("Incomplete experiment or seed coverage")
    aggregates = read_csv(root / "results/aggregate_metrics.csv")
    if len(aggregates) != len(methods) or {r["experiment"] for r in aggregates} != methods:
        raise ValueError("Aggregate coverage mismatch")
    for row in aggregates:
        scores = list(groups[row["experiment"]].values())
        if (row["complete"].lower() != "true" or row["split"] != "test"
                or int(row["observed_seeds"]) != len(seeds)
                or int(row["expected_seeds"]) != len(seeds)):
            raise ValueError("Incomplete aggregate")
        for column, actual in (("macro_f1_mean", statistics.mean(scores)),
                               ("macro_f1_sample_sd", statistics.stdev(scores))):
            if not math.isclose(float(row[column]), actual, abs_tol=1e-12, rel_tol=0):
                raise ValueError(f"Aggregate mismatch: {row['experiment']} {column}")
    budgets = json.loads((root / "results/student_budgets.json").read_text(encoding="utf-8"))
    pairs = [(r["experiment"], r["seed"]) for r in budgets]
    if len(set(pairs)) != len(pairs) or set(pairs) != {(m, s) for m in methods for s in seeds}:
        raise ValueError("Model-setting coverage mismatch")
    return {"status": "PASS", "verified_files": len(manifest["files"]),
            "methods": len(methods), "seeds": len(seeds), "per_seed_results": sum(map(len, groups.values())),
            "checks": ["file integrity", "complete seed coverage", "sample mean and SD", "model-setting coverage"],
            "scope": "Summary verification only; no training, prediction access, or causal inference."}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("bundle", type=Path)
    args = parser.parse_args()
    try:
        print(json.dumps(verify(args.bundle), indent=2))
    except (ValueError, KeyError, OSError, TypeError) as error:
        parser.exit(1, f"Evidence verification failed: {error}\n")


if __name__ == "__main__":
    main()
