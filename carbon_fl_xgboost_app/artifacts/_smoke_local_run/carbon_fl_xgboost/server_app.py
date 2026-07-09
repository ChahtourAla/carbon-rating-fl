"""Flower server app for federated XGBoost training with human-only validation/test."""

from __future__ import annotations

import csv
import json
from collections.abc import Callable, Iterable
from pathlib import Path

import numpy as np
import xgboost as xgb
from flwr.common import ArrayRecord, ConfigRecord, Context, Message, MetricRecord
from flwr.server import ServerApp

try:
    from flwr.server.compat.app import Grid
except Exception:  # pragma: no cover
    from flwr.server.superlink.fleet.vce import Grid  # type: ignore

from flwr.serverapp.strategy import FedXgbBagging
from flwr.serverapp.strategy.result import Result

from .multiclass_fedxgb_bagging import MulticlassFedXgbBagging
from .task import (
    ensure_num_class,
    evaluate_booster,
    load_global_test,
    load_global_validation,
    replace_keys,
    resolve_active_agencies,
    unflatten_dict,
)

app = ServerApp()


def _as_bool(value: object, default: bool) -> bool:
    if value is None:
        return default
    if isinstance(value, bool):
        return value
    text = str(value).strip().lower()
    return text not in {"0", "false", "off", "no"}


def _to_float(value: object, default: float) -> float:
    try:
        return float(value)
    except (TypeError, ValueError):
        return default


def _to_int(value: object, default: int) -> int:
    try:
        return int(value)
    except (TypeError, ValueError):
        return default


def _normalize_partition_type(value: object) -> str:
    return str(value).strip().lower().replace("_", "-")


def _clone_arrays(arrays: ArrayRecord) -> ArrayRecord:
    return ArrayRecord([np.array(arrays["0"].numpy(), dtype=np.uint8, copy=True)])


def _metric_from_record(metrics: MetricRecord | None, key: str) -> float | None:
    if metrics is None:
        return None
    value = metrics.get(key)
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def run_fed_with_early_stopping(
    strategy: FedXgbBagging,
    grid: Grid,
    initial_arrays: ArrayRecord,
    num_rounds: int,
    evaluate_fn: Callable[[int, ArrayRecord], MetricRecord | None] | None = None,
    timeout: float = 3600,
    train_config: ConfigRecord | None = None,
    evaluate_config: ConfigRecord | None = None,
    early_stop_metric: str = "val_f1_macro",
    patience: int = 10,
    min_delta: float = 1e-3,
    min_rounds: int = 10,
) -> tuple[Result, ArrayRecord, int, bool]:
    train_config = ConfigRecord() if train_config is None else train_config
    evaluate_config = ConfigRecord() if evaluate_config is None else evaluate_config

    result = Result()
    arrays = initial_arrays
    best_arrays = _clone_arrays(initial_arrays)
    best_score = float("-inf")
    best_round = 0
    no_improve = 0
    stopped_early = False

    if evaluate_fn is not None:
        initial_metrics = evaluate_fn(0, arrays)
        if initial_metrics is not None:
            result.evaluate_metrics_serverapp[0] = initial_metrics
            init_score = _metric_from_record(initial_metrics, early_stop_metric)
            if init_score is not None:
                best_score = init_score

    for current_round in range(1, num_rounds + 1):
        train_replies: Iterable[Message] = grid.send_and_receive(
            messages=strategy.configure_train(current_round, arrays, train_config, grid),
            timeout=timeout,
        )
        agg_arrays, agg_train_metrics = strategy.aggregate_train(current_round, train_replies)
        if agg_arrays is not None:
            arrays = agg_arrays
            result.arrays = agg_arrays
        if agg_train_metrics is not None:
            result.train_metrics_clientapp[current_round] = agg_train_metrics

        evaluate_replies: Iterable[Message] = grid.send_and_receive(
            messages=strategy.configure_evaluate(current_round, arrays, evaluate_config, grid),
            timeout=timeout,
        )
        agg_evaluate_metrics = strategy.aggregate_evaluate(current_round, evaluate_replies)
        if agg_evaluate_metrics is not None:
            result.evaluate_metrics_clientapp[current_round] = agg_evaluate_metrics

        if evaluate_fn is not None:
            server_metrics = evaluate_fn(current_round, arrays)
            if server_metrics is not None:
                result.evaluate_metrics_serverapp[current_round] = server_metrics
                score = _metric_from_record(server_metrics, early_stop_metric)
                if score is not None:
                    if best_score == float("-inf"):
                        best_score = score
                        best_arrays = _clone_arrays(arrays)
                        best_round = current_round
                    elif current_round >= min_rounds and score > best_score + min_delta:
                        best_score = score
                        best_arrays = _clone_arrays(arrays)
                        best_round = current_round
                        no_improve = 0
                    elif current_round >= min_rounds:
                        no_improve += 1
                    if current_round >= min_rounds and no_improve >= patience:
                        stopped_early = True
                        break

    if best_round == 0 and best_score == float("-inf"):
        best_arrays = result.arrays if result.arrays is not None else best_arrays
    result.arrays = best_arrays
    return result, best_arrays, best_round, stopped_early


def make_central_eval(
    params: dict,
    history: list[dict[str, float | int]],
    partition_type: str,
    active_agencies: str,
    agency_test_scope: str,
    agency_data_mode: str,
):
    dval = load_global_validation(
        partition_type=partition_type,
        active_agencies=active_agencies,
        agency_test_scope=agency_test_scope,
        agency_data_mode=agency_data_mode,
    )
    num_class = ensure_num_class(params, partition_type=partition_type, agency_data_mode=agency_data_mode)

    def _evaluate(server_round: int, arrays: ArrayRecord) -> MetricRecord | None:
        raw = arrays["0"].numpy().tobytes()
        if not raw:
            return None
        bst = xgb.Booster(params=params)
        bst.load_model(bytearray(raw))
        scores = evaluate_booster(bst, dval, num_class=num_class)
        history.append(
            {
                "round": server_round,
                "val_accuracy": scores["accuracy"],
                "val_f1_macro": scores["f1_macro"],
                "val_f1_weighted": scores["f1_weighted"],
            }
        )
        return MetricRecord(
            {
                "val_accuracy": scores["accuracy"],
                "val_f1_macro": scores["f1_macro"],
                "val_f1_weighted": scores["f1_weighted"],
            }
        )

    return _evaluate


@app.main()
def main(grid: Grid, context: Context) -> None:
    num_rounds = int(context.run_config["num-server-rounds"])
    fraction_train = float(context.run_config["fraction-train"])
    fraction_evaluate = float(context.run_config["fraction-evaluate"])
    partition_type = str(context.run_config.get("partition-type", "iid"))
    active_agencies = str(context.run_config.get("active-agencies", "all"))
    agency_test_scope = str(context.run_config.get("agency-test-scope", "selected"))
    agency_data_mode = str(context.run_config.get("agency-data-mode", "default"))
    agency_nodes_per_agency = _to_int(context.run_config.get("agency-nodes-per-agency"), 1)

    cfg = replace_keys(unflatten_dict(dict(context.run_config)))
    params = cfg["params"]
    ensure_num_class(params, partition_type=partition_type, agency_data_mode=agency_data_mode)

    arrays = ArrayRecord([np.frombuffer(b"", dtype=np.uint8)])
    history: list[dict[str, float | int]] = []

    early_stop_enabled = _as_bool(context.run_config.get("early-stop-enabled"), True)
    early_stop_metric = str(context.run_config.get("early-stop-metric", "val_f1_macro"))
    early_stop_patience = _to_int(context.run_config.get("early-stop-patience"), 10)
    early_stop_min_delta = _to_float(context.run_config.get("early-stop-min-delta"), 1e-3)
    early_stop_min_rounds = _to_int(context.run_config.get("early-stop-min-rounds"), 10)
    min_train_nodes = _to_int(context.run_config.get("min-train-nodes"), 3)
    min_evaluate_nodes = _to_int(context.run_config.get("min-evaluate-nodes"), 3)
    min_available_nodes = _to_int(context.run_config.get("min-available-nodes"), 3)
    agency_auto_min_nodes = _as_bool(context.run_config.get("agency-auto-min-nodes"), True)

    if _normalize_partition_type(partition_type) == "agency" and agency_auto_min_nodes:
        active_agency_count = len(resolve_active_agencies(active_agencies, agency_data_mode=agency_data_mode))
        total_required_nodes = active_agency_count * max(1, agency_nodes_per_agency)
        min_train_nodes = total_required_nodes
        min_evaluate_nodes = total_required_nodes
        min_available_nodes = total_required_nodes

    strategy = MulticlassFedXgbBagging(
        fraction_train=fraction_train,
        fraction_evaluate=fraction_evaluate,
        min_train_nodes=min_train_nodes,
        min_evaluate_nodes=min_evaluate_nodes,
        min_available_nodes=min_available_nodes,
    )

    evaluate_fn = make_central_eval(
        params,
        history,
        partition_type=partition_type,
        active_agencies=active_agencies,
        agency_test_scope=agency_test_scope,
        agency_data_mode=agency_data_mode,
    )

    if early_stop_enabled:
        result, final_arrays, best_round, stopped_early = run_fed_with_early_stopping(
            strategy=strategy,
            grid=grid,
            initial_arrays=arrays,
            num_rounds=num_rounds,
            evaluate_fn=evaluate_fn,
            early_stop_metric=early_stop_metric,
            patience=early_stop_patience,
            min_delta=early_stop_min_delta,
            min_rounds=early_stop_min_rounds,
        )
        final_rounds = len(history)
    else:
        result = strategy.start(grid=grid, initial_arrays=arrays, num_rounds=num_rounds, evaluate_fn=evaluate_fn)
        final_arrays = result.arrays
        best_round = final_rounds = num_rounds
        stopped_early = False

    bst = xgb.Booster(params=params)
    final_bytes = final_arrays["0"].numpy().tobytes() if isinstance(final_arrays, ArrayRecord) else np.asarray(final_arrays).tobytes()
    bst.load_model(bytearray(final_bytes))
    bst.save_model("final_model.json")

    dtest = load_global_test(
        partition_type=partition_type,
        active_agencies=active_agencies,
        agency_test_scope=agency_test_scope,
        agency_data_mode=agency_data_mode,
    )
    num_class = ensure_num_class(params, partition_type=partition_type, agency_data_mode=agency_data_mode)
    test_scores = evaluate_booster(bst, dtest, num_class=num_class)

    out_dir = Path("artifacts")
    out_dir.mkdir(exist_ok=True)
    csv_path = out_dir / "metrics_history.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=["round", "val_accuracy", "val_f1_macro", "val_f1_weighted"])
        writer.writeheader()
        writer.writerows(history)

    final_test_path = out_dir / "final_test_metrics.json"
    final_test_payload = {
        "test_accuracy": float(test_scores["accuracy"]),
        "test_f1_macro": float(test_scores["f1_macro"]),
        "test_f1_weighted": float(test_scores["f1_weighted"]),
    }
    final_test_path.write_text(json.dumps(final_test_payload, indent=2), encoding="utf-8")

    run_summary = {
        "partition_type": partition_type,
        "active_agencies": active_agencies,
        "agency_test_scope": agency_test_scope,
        "agency_data_mode": agency_data_mode,
        "agency_nodes_per_agency": int(agency_nodes_per_agency),
        "best_round": int(best_round),
        "rounds_completed": int(final_rounds),
        "stopped_early": bool(stopped_early),
        "early_stop_metric": early_stop_metric,
        "best_val_f1_macro": max((float(row["val_f1_macro"]) for row in history), default=float("nan")),
        "best_val_accuracy": max((float(row["val_accuracy"]) for row in history), default=float("nan")),
        "final_test": final_test_payload,
    }
    (out_dir / "run_summary.json").write_text(json.dumps(run_summary, indent=2), encoding="utf-8")

    print(f"Saved final model to final_model.json (trained for {final_rounds} rounds)")
    print(f"Saved validation history to {csv_path}")
    print(f"Saved final human-only test metrics to {final_test_path}")
