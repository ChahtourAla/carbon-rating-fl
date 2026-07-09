"""Generate a fixed FL/XGBoost trial plan for fair node-count comparison.

This version deliberately spreads trials across the search space instead of
sampling many near-duplicate points.
"""

from __future__ import annotations

import argparse
import json
import math
import random
from pathlib import Path
from typing import Any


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

CADT_LITE_SPACE = {
    "data.max-cadt-rows": [500, 1000, 2000, 3000, 5000],
    "data.cadt-class-balance": [True, False],
    "data.cadt-participation-rate": [0.25, 0.5, 0.75, 1.0],
}

CADT_LITE_FLOAT_RANGES = {
    "data.min-domain-score": (0.25, 0.65, "linear"),
    "data.cadt-weight": (0.01, 0.20, "log"),
    "data.domain-weight-floor": (0.10, 0.80, "linear"),
}


def _copy_space(space: dict[str, list[object]]) -> dict[str, list[object]]:
    return {key: list(values) for key, values in space.items()}


def _copy_ranges(ranges: dict[str, tuple[float, float, str]]) -> dict[str, tuple[float, float, str]]:
    return {key: tuple(value) for key, value in ranges.items()}


def _best_value(best_run: dict[str, Any], key: str, default: Any) -> Any:
    return best_run.get(f"cfg_{key}", best_run.get(key, default))


def _as_float(value: Any, default: float) -> float:
    try:
        parsed = float(value)
        if math.isfinite(parsed):
            return parsed
    except (TypeError, ValueError):
        pass
    return float(default)


def _as_int(value: Any, default: int) -> int:
    try:
        return int(round(float(value)))
    except (TypeError, ValueError):
        return int(default)


def _as_bool(value: Any, default: bool) -> bool:
    if isinstance(value, bool):
        return value
    if value is None:
        return bool(default)
    return str(value).strip().lower() in {"1", "true", "yes", "on"}


def _clip(value: float, low: float, high: float) -> float:
    return float(max(low, min(high, value)))


def _linear_window(center: float, radius: float, low: float, high: float) -> tuple[float, float, str]:
    return (_clip(center - radius, low, high), _clip(center + radius, low, high), "linear")


def _log_window(center: float, factor: float, low: float, high: float) -> tuple[float, float, str]:
    center = _clip(center, low, high)
    return (_clip(center / factor, low, high), _clip(center * factor, low, high), "log")


def _int_window(center: int, radius: int, low: int, high: int) -> list[int]:
    values = sorted({max(low, min(high, value)) for value in range(center - radius, center + radius + 1)})
    return values or [max(low, min(high, center))]


def _row_count_window(center: int) -> list[int]:
    if center <= 0:
        return [500, 1000, 2000, 3000, 5000]
    candidates = [center * factor for factor in [0.5, 0.75, 1.0, 1.25, 1.5]]
    rounded = sorted({max(100, min(8000, int(round(value / 100.0) * 100))) for value in candidates})
    return rounded or [center]


def _rate_window(center: float) -> list[float]:
    candidates = [center - 0.25, center - 0.125, center, center + 0.125, center + 0.25]
    return sorted({_clip(round(value, 3), 0.1, 1.0) for value in candidates})


def build_refinement_spaces(
    best_run: dict[str, Any],
) -> tuple[dict[str, list[object]], dict[str, tuple[float, float, str]], dict[str, list[object]], dict[str, tuple[float, float, str]]]:
    """Create a narrower second-stage search around a previous best CADT-lite run."""
    space = _copy_space(DEFAULT_SPACE)
    float_ranges = _copy_ranges(FLOAT_RANGES)
    cadt_space = _copy_space(CADT_LITE_SPACE)
    cadt_float_ranges = _copy_ranges(CADT_LITE_FLOAT_RANGES)

    space["local-epochs"] = _int_window(_as_int(_best_value(best_run, "local-epochs", 3), 3), 2, 1, 8)
    space["early-stop-min-rounds"] = _int_window(
        _as_int(_best_value(best_run, "early-stop-min-rounds", 10), 10), 4, 4, 20
    )
    space["early-stop-patience"] = _int_window(_as_int(_best_value(best_run, "early-stop-patience", 8), 8), 3, 3, 18)
    space["params.max_depth"] = _int_window(_as_int(_best_value(best_run, "params.max_depth", 7), 7), 2, 3, 12)
    space["params.min_child_weight"] = _int_window(
        _as_int(_best_value(best_run, "params.min_child_weight", 3), 3), 3, 1, 15
    )
    space["params.max_delta_step"] = _int_window(
        _as_int(_best_value(best_run, "params.max_delta_step", 2), 2), 2, 0, 10
    )

    float_ranges["params.eta"] = _log_window(_as_float(_best_value(best_run, "params.eta", 0.023), 0.023), 2.0, 0.003, 0.20)
    float_ranges["params.subsample"] = _linear_window(
        _as_float(_best_value(best_run, "params.subsample", 0.80), 0.80), 0.12, 0.50, 1.00
    )
    float_ranges["params.colsample_bytree"] = _linear_window(
        _as_float(_best_value(best_run, "params.colsample_bytree", 0.68), 0.68), 0.12, 0.50, 1.00
    )
    float_ranges["params.gamma"] = _linear_window(_as_float(_best_value(best_run, "params.gamma", 0.32), 0.32), 0.80, 0.0, 5.0)
    float_ranges["params.reg_alpha"] = _log_window(
        _as_float(_best_value(best_run, "params.reg_alpha", 1.0), 1.0), 3.0, 1e-4, 10.0
    )
    float_ranges["params.reg_lambda"] = _log_window(
        _as_float(_best_value(best_run, "params.reg_lambda", 1.5), 1.5), 3.0, 1e-3, 20.0
    )

    cadt_space["data.max-cadt-rows"] = _row_count_window(_as_int(_best_value(best_run, "data.max-cadt-rows", 2000), 2000))
    best_balance = _as_bool(_best_value(best_run, "data.cadt-class-balance", False), False)
    cadt_space["data.cadt-class-balance"] = [best_balance, not best_balance]
    cadt_space["data.cadt-participation-rate"] = _rate_window(
        _as_float(_best_value(best_run, "data.cadt-participation-rate", 1.0), 1.0)
    )

    cadt_float_ranges["data.min-domain-score"] = _linear_window(
        _as_float(_best_value(best_run, "data.min-domain-score", 0.35), 0.35), 0.10, 0.15, 0.80
    )
    cadt_float_ranges["data.cadt-weight"] = _log_window(
        _as_float(_best_value(best_run, "data.cadt-weight", 0.05), 0.05), 2.0, 0.005, 0.50
    )
    cadt_float_ranges["data.domain-weight-floor"] = _linear_window(
        _as_float(_best_value(best_run, "data.domain-weight-floor", 0.50), 0.50), 0.15, 0.05, 0.95
    )
    return space, float_ranges, cadt_space, cadt_float_ranges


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
    parser.add_argument("--agency-data-mode", choices=["default", "agency-specific-cadt-v1"], default="default")
    parser.add_argument("--agency-nodes-per-agency", type=int, default=1)
    parser.add_argument(
        "--fixed-server-rounds",
        type=int,
        default=None,
        help="Optional fixed FL round count for every generated trial.",
    )
    parser.add_argument(
        "--cadt-lite-search",
        action="store_true",
        help="Add CADT-lite data controls to each trial and rebuild data artifacts per trial.",
    )
    parser.add_argument(
        "--cadt-lite-refine-from",
        type=Path,
        default=None,
        help="Path to a previous CADT-lite best_run.json. Generates a narrower second-stage CADT-lite plan.",
    )
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()

    space = _copy_space(DEFAULT_SPACE)
    float_ranges = _copy_ranges(FLOAT_RANGES)
    cadt_lite_space = _copy_space(CADT_LITE_SPACE)
    cadt_lite_float_ranges = _copy_ranges(CADT_LITE_FLOAT_RANGES)
    refinement_source = None
    if args.cadt_lite_refine_from is not None:
        refinement_source = str(args.cadt_lite_refine_from)
        best_run = json.loads(args.cadt_lite_refine_from.read_text(encoding="utf-8"))
        space, float_ranges, cadt_lite_space, cadt_lite_float_ranges = build_refinement_spaces(best_run)
        args.cadt_lite_search = True

    rng = random.Random(args.seed)
    categorical_sequences = {
        key: _balanced_choice_values(rng, values, args.trials)
        for key, values in space.items()
    }
    float_sequences = {
        key: _space_filling_float_values(rng, low, high, mode, args.trials)
        for key, (low, high, mode) in float_ranges.items()
    }
    if args.cadt_lite_search:
        for key, values in cadt_lite_space.items():
            categorical_sequences[key] = _balanced_choice_values(rng, values, args.trials)
        for key, (low, high, mode) in cadt_lite_float_ranges.items():
            float_sequences[key] = _space_filling_float_values(rng, low, high, mode, args.trials)

    trials: list[dict[str, object]] = []
    for trial_id in range(1, args.trials + 1):
        run_config: dict[str, object] = {
            "partition-type": args.partition_type,
            "active-agencies": args.active_agencies,
            "agency-test-scope": args.agency_test_scope,
            "agency-data-mode": args.agency_data_mode,
            "agency-nodes-per-agency": args.agency_nodes_per_agency,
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
            "cadt_lite_search": bool(args.cadt_lite_search),
            "cadt_lite_refinement": refinement_source is not None,
            "cadt_lite_refine_from": refinement_source,
        },
        "trials": trials,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"Saved fixed trial plan to {args.out}")


if __name__ == "__main__":
    main()
