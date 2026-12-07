"""Replay a resolved parity configuration locally and record round hashes."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import tomli
import xgboost as xgb

from carbon_fl_xgboost.federated_execution_v2 import _validation_metrics
from carbon_fl_xgboost.federated_selection import persist_and_freeze_federated_run
from carbon_fl_xgboost.multiclass_fedxgb_bagging import _aggregate_multiclass_bagging
from carbon_fl_xgboost.scenario_a import load_scenario_a_data, load_scenario_a_validation
from carbon_fl_xgboost.scenario_b import load_scenario_b_data, load_scenario_b_validation
from carbon_fl_xgboost.task import local_boost_and_slice


def replay(deployment: Path, output: Path) -> None:
    config = tomli.loads((deployment / "run_config.toml").read_text(encoding="utf-8"))
    scenario = config["scenario"]
    if scenario not in {"fully_federated_human_only", "cadt_augmented_federated"}:
        raise ValueError("Unsupported scenario")
    if output.exists():
        raise FileExistsError(f"Refusing to overwrite {output}")
    scenario_a = scenario == "fully_federated_human_only"
    bundle = Path(config["scenario-a-artifact-root" if scenario_a else "scenario-b-artifact-root"])
    loader = load_scenario_a_data if scenario_a else load_scenario_b_data
    matrices = {i: loader(bundle, i)[0] for i in range(3)}
    validation = (load_scenario_a_validation if scenario_a else load_scenario_b_validation)(bundle)
    if config["class-weight-enabled"]:
        if not scenario_a:
            raise ValueError("Unexpected class weights in diagnostic scenario")
        for matrix in matrices.values():
            matrix.set_weight(np.asarray([config[f"class-weight-{int(label)}"] for label in matrix.get_label()]))
    params = json.loads(config["parity-params-json"])
    order = tuple(int(value) for value in config["parity-partition-order"].split(","))
    if sorted(order) != [0, 1, 2]:
        raise ValueError("Invalid partition order")
    output.mkdir(parents=True, exist_ok=False)
    round_models = output / "round_models"
    round_models.mkdir()
    history, common_history, telemetry = [], [], []
    raw, best_raw, best_score, best_round, stale = None, None, -1.0, 0, 0
    for cycle in range(1, int(config["strategy-comparison-cycles"]) + 1):
        next_raw = raw
        for partition in order:
            if raw is None:
                update = xgb.train(params, matrices[partition], num_boost_round=config["local-epochs"])
            else:
                model = xgb.Booster(params=params)
                model.load_model(bytearray(raw))
                if not scenario_a:
                    model.set_param(params)
                update = local_boost_and_slice(model, config["local-epochs"], matrices[partition])
            next_raw = _aggregate_multiclass_bagging(next_raw, bytes(update.save_raw("json")))
        raw = next_raw
        with (round_models / f"round_{cycle:04d}.json").open("xb") as handle:
            handle.write(raw)
        model = xgb.Booster(params=params); model.load_model(bytearray(raw))
        common, flat = _validation_metrics(model, validation)
        history.append({"round": cycle, **flat})
        common_history.append({"round": cycle, "evaluation": common})
        telemetry.append({"round": cycle, "validation_macro_f1": flat["val_f1_macro"],
                          "model_sha256": hashlib.sha256(raw).hexdigest()})
        if flat["val_f1_macro"] > best_score + 1e-12:
            best_score, best_round, best_raw, stale = flat["val_f1_macro"], cycle, bytes(raw), 0
        else:
            stale += 1
        if cycle >= config["early-stop-min-rounds"] and stale >= config["early-stop-patience"]:
            break
    if best_raw is None:
        raise ValueError("No best model produced")
    best = xgb.Booster(params=params); best.load_model(bytearray(best_raw))
    resolved = dict(config, seed=config["partition-seed"])
    persist_and_freeze_federated_run(run_directory=output, best_booster=best, history=history,
        resolved_run_config=resolved, best_round=best_round, scenario=scenario,
        common_history=common_history, strict_improvement_delta=1e-12)
    (output / "round_telemetry.json").write_text(json.dumps(telemetry, indent=2) + "\n", encoding="utf-8")
    with (output / "validation_probabilities.npy").open("xb") as handle:
        np.save(handle, best.predict(validation), allow_pickle=False)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--deployment", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    replay(args.deployment, args.output)


if __name__ == "__main__":
    main()
