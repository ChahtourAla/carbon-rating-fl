#!/usr/bin/env python
"""Run and freeze a predefined validation-only federated candidate search."""
from __future__ import annotations

import argparse
import copy
import hashlib
import json
from pathlib import Path

from carbon_fl_xgboost.experiment_execution_v2 import load_execution_config
from carbon_fl_xgboost.feature_schema import REPO_ROOT
from carbon_fl_xgboost.federated_execution_v2 import run_federated_v2


def _load_candidates(path: Path) -> list[dict]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    if payload.get("selection_scope") != "human_validation_only" or payload.get("final_test_access") is not False:
        raise ValueError("Federated candidate search must be validation-only")
    candidates = payload.get("candidates", [])
    ids = [item.get("candidate_id") for item in candidates]
    if not candidates or any(not value for value in ids) or len(ids) != len(set(ids)):
        raise ValueError("Federated candidates require unique non-empty IDs")
    return candidates


def _candidate_config(base: dict, candidate: dict) -> dict:
    resolved = copy.deepcopy(base)
    federated = resolved["federated"]
    for key in ("comparison_cycles", "local_boosting_rounds", "training_weight_policy"):
        federated[key] = candidate[key]
    for key in ("eta", "max_depth", "min_child_weight", "subsample", "colsample_bytree",
                "reg_alpha", "reg_lambda", "gamma", "max_delta_step"):
        if key in candidate:
            federated["parameters"][key] = candidate[key]
    return resolved


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=REPO_ROOT / "configs/experiment_execution_v3.json")
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--strategy", choices=["fedxgb_bagging", "fedxgb_cyclic"], required=True)
    parser.add_argument("--partition", choices=["agency", "iid", "dirichlet"], required=True)
    parser.add_argument("--alpha", type=float, choices=[1.0, 0.5, 0.1])
    parser.add_argument("--scenario-a-bundle", type=Path)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    if (args.partition == "dirichlet") != (args.alpha is not None):
        parser.error("--alpha is required only for a Dirichlet partition")

    config = load_execution_config(args.config.resolve())
    candidate_path = REPO_ROOT / config["federated_candidate_config"]
    candidates = _load_candidates(candidate_path)
    root = args.output_dir.resolve()
    root.mkdir(parents=True, exist_ok=True)
    rows = []
    for candidate in candidates:
        candidate_id = candidate["candidate_id"]
        candidate_dir = root / candidate_id
        selected_path = candidate_dir / "selected_configuration.json"
        if selected_path.is_file():
            selected = json.loads(selected_path.read_text(encoding="utf-8"))
        elif candidate_dir.exists():
            raise FileExistsError(f"Incomplete candidate directory requires investigation: {candidate_dir}")
        else:
            outputs = run_federated_v2(
                REPO_ROOT, _candidate_config(config, candidate), seed=args.seed,
                strategy=args.strategy, partition=args.partition, alpha=args.alpha,
                output=candidate_dir,
                scenario_a_bundle=args.scenario_a_bundle.resolve() if args.scenario_a_bundle else None,
            )
            selected = json.loads(outputs["selected_configuration"].read_text(encoding="utf-8"))
        metrics = selected["selected_validation_metrics"]
        rows.append({"candidate_id": candidate_id, "thresholds": candidate,
                     "validation_macro_f1": float(metrics["val_f1_macro"]),
                     "validation_accuracy": float(metrics["val_accuracy"]),
                     "best_round": int(selected["best_round"]),
                     "frozen_artifact": str((candidate_dir / "frozen/frozen_configuration.json").resolve())})

    rows.sort(key=lambda row: (-row["validation_macro_f1"], -row["validation_accuracy"], row["candidate_id"]))
    winner = rows[0]
    selection_path = root / "selected_federated_policy.json"
    if selection_path.exists():
        raise FileExistsError(f"Refusing to overwrite selection: {selection_path}")
    artifact = Path(winner["frozen_artifact"])
    payload = {
        "schema_version": "1.0", "selection_source": "human_validation_only",
        "final_test_accessed": False, "seed": args.seed, "strategy": args.strategy,
        "partition": args.partition, "dirichlet_alpha": args.alpha,
        "primary_metric": "macro_f1", "tie_breakers": ["accuracy", "candidate_id"],
        "selected_candidate": winner, "ranked_candidates": rows,
        "selected_frozen_artifact_sha256": hashlib.sha256(artifact.read_bytes()).hexdigest(),
    }
    selection_path.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps({"selection": str(selection_path), "winner": winner["candidate_id"]}, indent=2))


if __name__ == "__main__":
    main()
