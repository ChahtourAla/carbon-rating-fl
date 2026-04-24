"""Generate a fixed FL/XGBoost trial plan for fair node-count comparison.

This version deliberately spreads trials across the search space instead of
sampling many near-duplicate points.
"""

from __future__ import annotations

import argparse
import json
import random
from pathlib import Path


DEFAULT_SPACE = {
    "num-server-rounds": [20, 30, 40, 50, 60, 80],
    "local-epochs": [1, 2, 3, 4, 5, 6],
    "fraction-train": [1.0],
    "fraction-evaluate": [1.0],
    "early-stop-min-rounds": [8, 10, 12, 15],
    "early-stop-patience": [6, 8, 10, 12],
    "params.max_depth": [3, 4, 5, 6, 7, 8, 9, 10],
    "params.min_child_weight": [1, 2, 3, 4, 5, 6, 8, 10, 12],
    "params.max_delta_step": [0, 1, 2, 3, 5, 8],
}

FLOAT_RANGES = {
    "params.eta": (0.003, 0.20, "log"),
    "params.subsample": (0.50, 1.00, "linear"),
    "params.colsample_bytree": (0.50, 1.00, "linear"),
    "params.gamma": (0.0, 5.0, "linear"),
    "params.reg_alpha": (1e-4, 10.0, "log"),
    "params.reg_lambda": (1e-3, 20.0, "log"),
}


def _space_filling_float_values(
    rng: random.Random,
    low: float,
    high: float,
    mode: str,
    n: int,
) -> list[float]:
    if n <= 0:
        return []
    values: list[float] = []
    bin_order = list(range(n))
    rng.shuffle(bin_order)
    for rank in bin_order:
        lo_q = rank / n
        hi_q = (rank + 1) / n
        q = rng.uniform(lo_q, hi_q)
        if mode == "log":
            import math

            log_low = math.log(low)
            log_high = math.log(high)
            value = math.exp(log_low + q * (log_high - log_low))
        else:
            value = low + q * (high - low)
        values.append(round(float(value), 12))
    return values


def _balanced_choice_values(rng: random.Random, values: list[object], n: int) -> list[object]:
    if n <= 0:
        return []
    pool: list[object] = []
    while len(pool) < n:
        chunk = list(values)
        rng.shuffle(chunk)
        pool.extend(chunk)
    return pool[:n]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--trials", type=int, default=50)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--partition-type", choices=["iid", "dirichlet", "agency"], default="iid")
    parser.add_argument("--partition-alpha", type=float, default=1.0)
    parser.add_argument("--active-agencies", default="all")
    parser.add_argument("--agency-test-scope", choices=["selected", "all"], default="all")
    parser.add_argument(
        "--fixed-server-rounds",
        type=int,
        default=None,
        help="Optional fixed FL round count for every generated trial.",
    )
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()

    rng = random.Random(args.seed)
    categorical_sequences = {
        key: _balanced_choice_values(rng, values, args.trials)
        for key, values in DEFAULT_SPACE.items()
    }
    float_sequences = {
        key: _space_filling_float_values(rng, low, high, mode, args.trials)
        for key, (low, high, mode) in FLOAT_RANGES.items()
    }

    trials: list[dict[str, object]] = []
    for trial_id in range(1, args.trials + 1):
        run_config: dict[str, object] = {
            "partition-type": args.partition_type,
            "active-agencies": args.active_agencies,
            "agency-test-scope": args.agency_test_scope,
            "partition-alpha": args.partition_alpha,
        }
        idx = trial_id - 1
        for key, values in categorical_sequences.items():
            run_config[key] = values[idx]
        for key, values in float_sequences.items():
            run_config[key] = values[idx]
        if args.fixed_server_rounds is not None:
            run_config["num-server-rounds"] = int(args.fixed_server_rounds)
        trials.append(
            {
                "trial_id": trial_id,
                "run_config": run_config,
                "federation_config": {},
            }
        )

    payload = {
        "meta": {
            "seed": args.seed,
            "trials": args.trials,
            "purpose": "Fair node-count comparison: identical trial configs reused across node counts.",
            "strategy": "space_filling",
            "fixed_server_rounds": args.fixed_server_rounds,
        },
        "trials": trials,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"Saved fixed trial plan to {args.out}")


if __name__ == "__main__":
    main()
