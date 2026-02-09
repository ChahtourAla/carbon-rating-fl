"""Flower server app for federated XGBoost training and evaluation."""

from __future__ import annotations

import csv
from pathlib import Path

import numpy as np
import xgboost as xgb
from flwr.common import ArrayRecord, Context, MetricRecord
from flwr.server import ServerApp

try:
    from flwr.server.compat.app import Grid
except Exception:  # pragma: no cover
    from flwr.server.superlink.fleet.vce import Grid  # type: ignore

from flwr.serverapp.strategy import FedXgbBagging

from .task import unflatten_dict, replace_keys, load_global_test, evaluate_booster, ensure_num_class

app = ServerApp()


def make_central_eval(params: dict, history: list[dict[str, float | int]]):
    """Build a server-side evaluation function that appends metrics history."""
    dtest = load_global_test()
    num_class = ensure_num_class(params)

    def _evaluate(server_round: int, arrays: ArrayRecord) -> MetricRecord | None:
        raw = arrays["0"].numpy().tobytes()
        if not raw:
            return None  # first eval before any model exists

        bst = xgb.Booster(params=params)
        bst.load_model(bytearray(raw))

        scores = evaluate_booster(bst, dtest, num_class=num_class)

        # Save metrics so they can be plotted later.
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

    cfg = replace_keys(unflatten_dict(dict(context.run_config)))
    params = cfg["params"]
    ensure_num_class(params)

    # Start with an empty model; clients build the first round update.
    arrays = ArrayRecord([np.frombuffer(b"", dtype=np.uint8)])

    # Store server-side metrics each round.
    history: list[dict[str, float | int]] = []

    strategy = FedXgbBagging(
        fraction_train=fraction_train,
        fraction_evaluate=fraction_evaluate,
        # Optional but recommended for stability:
        min_train_nodes=3,
        min_evaluate_nodes=3,
        min_available_nodes=3,
    )

    result = strategy.start(
        grid=grid,
        initial_arrays=arrays,
        num_rounds=num_rounds,
        evaluate_fn=make_central_eval(params, history),
    )

    # Save final model.
    bst = xgb.Booster(params=params)
    final_bytes = result.arrays["0"].numpy().tobytes()
    bst.load_model(bytearray(final_bytes))
    bst.save_model("final_model.json")

    # Save metrics history for plotting.
    out_dir = Path("artifacts")
    out_dir.mkdir(exist_ok=True)

    csv_path = out_dir / "metrics_history.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(
            f, fieldnames=["round", "test_accuracy", "test_f1_macro", "test_f1_weighted"]
        )
        writer.writeheader()
        writer.writerows(history)

    print("\nSaved final model to final_model.json")
    print(f"Saved metrics history to {csv_path}")
