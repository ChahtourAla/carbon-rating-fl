"""Flower server app for federated XGBoost training and evaluation."""

from __future__ import annotations

import csv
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

from .task import (
    unflatten_dict,
    replace_keys,
    load_global_test,
    evaluate_booster,
    ensure_num_class,
    resolve_active_agencies,
)

app = ServerApp()


def _as_bool(value: object, default: bool) -> bool:
    """Parse truthy/falsey config values."""
    if value is None:
        return default
    if isinstance(value, bool):
        return value
    text = str(value).strip().lower()
    return text not in {"0", "false", "off", "no"}


def _to_float(value: object, default: float) -> float:
    """Parse float config values with fallback."""
    try:
        return float(value)
    except (TypeError, ValueError):
        return default


def _to_int(value: object, default: int) -> int:
    """Parse int config values with fallback."""
    try:
        return int(value)
    except (TypeError, ValueError):
        return default


def _normalize_partition_type(value: object) -> str:
    """Normalize supported partition mode names."""
    return str(value).strip().lower().replace("_", "-")


def _clone_arrays(arrays: ArrayRecord) -> ArrayRecord:
    """Clone ArrayRecord (single-array case used by this project)."""
    return ArrayRecord([np.array(arrays["0"].numpy(), dtype=np.uint8, copy=True)])


def _metric_from_record(metrics: MetricRecord | None, key: str) -> float | None:
    """Extract a float metric from server evaluation MetricRecord."""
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
    early_stop_metric: str = "test_f1_macro",
    patience: int = 10,
    min_delta: float = 1e-3,
    min_rounds: int = 10,
) -> tuple[Result, ArrayRecord, int, bool]:
    """Run the strategy loop with simple round-level early stopping."""
    train_config = ConfigRecord() if train_config is None else train_config
    evaluate_config = ConfigRecord() if evaluate_config is None else evaluate_config

    result = Result()
    arrays = initial_arrays
    best_arrays = _clone_arrays(initial_arrays)
    best_score = float("-inf")
    best_round = 0
    no_improve = 0
    stopped_early = False

    # Optional initial evaluation (round 0).
    if evaluate_fn is not None:
        initial_metrics = evaluate_fn(0, arrays)
        if initial_metrics is not None:
            result.evaluate_metrics_serverapp[0] = initial_metrics
            init_score = _metric_from_record(initial_metrics, early_stop_metric)
            if init_score is not None:
                best_score = init_score

    for current_round in range(1, num_rounds + 1):
        train_replies: Iterable[Message] = grid.send_and_receive(
            messages=strategy.configure_train(
                current_round,
                arrays,
                train_config,
                grid,
            ),
            timeout=timeout,
        )
        agg_arrays, agg_train_metrics = strategy.aggregate_train(current_round, train_replies)
        if agg_arrays is not None:
            arrays = agg_arrays
            result.arrays = agg_arrays
        if agg_train_metrics is not None:
            result.train_metrics_clientapp[current_round] = agg_train_metrics

        evaluate_replies: Iterable[Message] = grid.send_and_receive(
            messages=strategy.configure_evaluate(
                current_round,
                arrays,
                evaluate_config,
                grid,
            ),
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
                        best_round = 0
                    elif (
                        current_round >= min_rounds
                        and score > best_score + min_delta
                    ):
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

    # Save the best model discovered.
    result.arrays = best_arrays
    return result, best_arrays, best_round, stopped_early


def make_central_eval(
    params: dict,
    history: list[dict[str, float | int]],
    partition_type: str,
    active_agencies: str,
    agency_test_scope: str,
):
    """Build a server-side evaluation function that appends metrics history."""
    dtest = load_global_test(
        partition_type=partition_type,
        active_agencies=active_agencies,
        agency_test_scope=agency_test_scope,
    )
    num_class = ensure_num_class(params, partition_type=partition_type)

    def _evaluate(server_round: int, arrays: ArrayRecord) -> MetricRecord | None:
        raw = arrays["0"].numpy().tobytes()
        if not raw:
            return None

        bst = xgb.Booster(params=params)
        bst.load_model(bytearray(raw))

        scores = evaluate_booster(bst, dtest, num_class=num_class)

        history.append(
            {
                "round": server_round,
                "test_accuracy": scores["accuracy"],
                "test_f1_macro": scores["f1_macro"],
                "test_f1_weighted": scores["f1_weighted"],
            }
        )

        return MetricRecord(
            {
                "test_accuracy": scores["accuracy"],
                "test_f1_macro": scores["f1_macro"],
                "test_f1_weighted": scores["f1_weighted"],
            }
        )

    return _evaluate


@app.main()
def main(grid: Grid, context: Context) -> None:
    """Configure strategy, run federated rounds, and persist artifacts."""
    num_rounds = int(context.run_config["num-server-rounds"])
    fraction_train = float(context.run_config["fraction-train"])
    fraction_evaluate = float(context.run_config["fraction-evaluate"])
    partition_type = str(context.run_config.get("partition-type", "iid"))
    active_agencies = str(context.run_config.get("active-agencies", "all"))
    agency_test_scope = str(context.run_config.get("agency-test-scope", "selected"))

    cfg = replace_keys(unflatten_dict(dict(context.run_config)))
    params = cfg["params"]
    ensure_num_class(params, partition_type=partition_type)

    arrays = ArrayRecord([np.frombuffer(b"", dtype=np.uint8)])
    history: list[dict[str, float | int]] = []

    early_stop_enabled = _as_bool(context.run_config.get("early-stop-enabled"), True)
    early_stop_metric = str(context.run_config.get("early-stop-metric", "test_f1_macro"))
    early_stop_patience = _to_int(context.run_config.get("early-stop-patience"), 10)
    early_stop_min_delta = _to_float(context.run_config.get("early-stop-min-delta"), 1e-3)
    early_stop_min_rounds = _to_int(context.run_config.get("early-stop-min-rounds"), 10)
    min_train_nodes = _to_int(context.run_config.get("min-train-nodes"), 3)
    min_evaluate_nodes = _to_int(context.run_config.get("min-evaluate-nodes"), 3)
    min_available_nodes = _to_int(context.run_config.get("min-available-nodes"), 3)
    agency_auto_min_nodes = _as_bool(context.run_config.get("agency-auto-min-nodes"), True)

    if _normalize_partition_type(partition_type) == "agency" and agency_auto_min_nodes:
        active_agency_count = len(resolve_active_agencies(active_agencies))
        min_train_nodes = active_agency_count
        min_evaluate_nodes = active_agency_count
        min_available_nodes = active_agency_count
        print(
            "Agency auto minimum nodes enabled | "
            f"active_agencies={active_agencies} | "
            f"min_train_nodes={min_train_nodes} | "
            f"min_evaluate_nodes={min_evaluate_nodes} | "
            f"min_available_nodes={min_available_nodes}"
        )

    strategy = FedXgbBagging(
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
        print(
            f"Early stopping: {'triggered' if stopped_early else 'not triggered'} | "
            f"best_round={best_round}, metric='{early_stop_metric}', "
            f"total_client_rounds={final_rounds}"
        )
    else:
        result = strategy.start(
            grid=grid,
            initial_arrays=arrays,
            num_rounds=num_rounds,
            evaluate_fn=evaluate_fn,
        )
        final_arrays = result.arrays["0"]
        final_rounds = num_rounds

    bst = xgb.Booster(params=params)
    if isinstance(final_arrays, ArrayRecord):
        final_bytes = final_arrays["0"].numpy().tobytes()
    else:
        final_bytes = np.asarray(final_arrays).tobytes()
    bst.load_model(bytearray(final_bytes))
    bst.save_model("final_model.json")

    out_dir = Path("artifacts")
    out_dir.mkdir(exist_ok=True)
    csv_path = out_dir / "metrics_history.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(
            f, fieldnames=["round", "test_accuracy", "test_f1_macro", "test_f1_weighted"]
        )
        writer.writeheader()
        writer.writerows(history)

    print(f"\nSaved final model to final_model.json (trained for {final_rounds} rounds)")
    print(f"Saved metrics history to {csv_path}")
