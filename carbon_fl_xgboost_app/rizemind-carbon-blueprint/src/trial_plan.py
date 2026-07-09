"""Fixed-plan sweep helpers for the Rizemind local-network blueprint."""

from __future__ import annotations

import argparse
import json
import math
import os
import random
import shutil
import subprocess
import sys
import traceback
from pathlib import Path
from typing import Any
import tomllib

import numpy as np
import pandas as pd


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

DATA_CONFIG_TO_CLI = {
    "data.min-domain-score": "--min-domain-score",
    "data.cadt-weight": "--cadt-weight",
    "data.domain-weight-floor": "--domain-weight-floor",
    "data.max-cadt-rows": "--max-cadt-rows",
    "data.cadt-participation-rate": "--cadt-participation-rate",
    "data.cadt-sample-seed": "--cadt-sample-seed",
}

STATUS_ORDER = {
    "ok": 0,
    "failed": 1,
    "artifact_error": 2,
    "runner_error": 3,
}


def _copy_space(space: dict[str, list[object]]) -> dict[str, list[object]]:
    return {key: list(values) for key, values in space.items()}


def _copy_ranges(
    ranges: dict[str, tuple[float, float, str]]
) -> dict[str, tuple[float, float, str]]:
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


def _linear_window(
    center: float,
    radius: float,
    low: float,
    high: float,
) -> tuple[float, float, str]:
    return (_clip(center - radius, low, high), _clip(center + radius, low, high), "linear")


def _log_window(
    center: float,
    factor: float,
    low: float,
    high: float,
) -> tuple[float, float, str]:
    center = _clip(center, low, high)
    return (_clip(center / factor, low, high), _clip(center * factor, low, high), "log")


def _int_window(center: int, radius: int, low: int, high: int) -> list[int]:
    values = sorted(
        {max(low, min(high, value)) for value in range(center - radius, center + radius + 1)}
    )
    return values or [max(low, min(high, center))]


def _row_count_window(center: int) -> list[int]:
    if center <= 0:
        return [500, 1000, 2000, 3000, 5000]
    candidates = [center * factor for factor in [0.5, 0.75, 1.0, 1.25, 1.5]]
    rounded = sorted(
        {max(100, min(8000, int(round(value / 100.0) * 100))) for value in candidates}
    )
    return rounded or [center]


def _rate_window(center: float) -> list[float]:
    candidates = [center - 0.25, center - 0.125, center, center + 0.125, center + 0.25]
    return sorted({_clip(round(value, 3), 0.1, 1.0) for value in candidates})


def build_refinement_spaces(
    best_run: dict[str, Any],
) -> tuple[
    dict[str, list[object]],
    dict[str, tuple[float, float, str]],
    dict[str, list[object]],
    dict[str, tuple[float, float, str]],
]:
    """Create a narrower second-stage search around a previous best CADT-lite run."""
    space = _copy_space(DEFAULT_SPACE)
    float_ranges = _copy_ranges(FLOAT_RANGES)
    cadt_space = _copy_space(CADT_LITE_SPACE)
    cadt_float_ranges = _copy_ranges(CADT_LITE_FLOAT_RANGES)

    space["local-epochs"] = _int_window(
        _as_int(_best_value(best_run, "local-epochs", 3), 3), 2, 1, 8
    )
    space["early-stop-min-rounds"] = _int_window(
        _as_int(_best_value(best_run, "early-stop-min-rounds", 10), 10), 4, 4, 20
    )
    space["early-stop-patience"] = _int_window(
        _as_int(_best_value(best_run, "early-stop-patience", 8), 8), 3, 3, 18
    )
    space["params.max_depth"] = _int_window(
        _as_int(_best_value(best_run, "params.max_depth", 7), 7), 2, 3, 12
    )
    space["params.min_child_weight"] = _int_window(
        _as_int(_best_value(best_run, "params.min_child_weight", 3), 3), 3, 1, 15
    )
    space["params.max_delta_step"] = _int_window(
        _as_int(_best_value(best_run, "params.max_delta_step", 2), 2), 2, 0, 10
    )

    float_ranges["params.eta"] = _log_window(
        _as_float(_best_value(best_run, "params.eta", 0.023), 0.023), 2.0, 0.003, 0.20
    )
    float_ranges["params.subsample"] = _linear_window(
        _as_float(_best_value(best_run, "params.subsample", 0.80), 0.80), 0.12, 0.50, 1.00
    )
    float_ranges["params.colsample_bytree"] = _linear_window(
        _as_float(_best_value(best_run, "params.colsample_bytree", 0.68), 0.68),
        0.12,
        0.50,
        1.00,
    )
    float_ranges["params.gamma"] = _linear_window(
        _as_float(_best_value(best_run, "params.gamma", 0.32), 0.32), 0.80, 0.0, 5.0
    )
    float_ranges["params.reg_alpha"] = _log_window(
        _as_float(_best_value(best_run, "params.reg_alpha", 1.0), 1.0), 3.0, 1e-4, 10.0
    )
    float_ranges["params.reg_lambda"] = _log_window(
        _as_float(_best_value(best_run, "params.reg_lambda", 1.5), 1.5), 3.0, 1e-3, 20.0
    )

    cadt_space["data.max-cadt-rows"] = _row_count_window(
        _as_int(_best_value(best_run, "data.max-cadt-rows", 2000), 2000)
    )
    best_balance = _as_bool(_best_value(best_run, "data.cadt-class-balance", False), False)
    cadt_space["data.cadt-class-balance"] = [best_balance, not best_balance]
    cadt_space["data.cadt-participation-rate"] = _rate_window(
        _as_float(_best_value(best_run, "data.cadt-participation-rate", 1.0), 1.0)
    )

    cadt_float_ranges["data.min-domain-score"] = _linear_window(
        _as_float(_best_value(best_run, "data.min-domain-score", 0.35), 0.35),
        0.10,
        0.15,
        0.80,
    )
    cadt_float_ranges["data.cadt-weight"] = _log_window(
        _as_float(_best_value(best_run, "data.cadt-weight", 0.05), 0.05), 2.0, 0.005, 0.50
    )
    cadt_float_ranges["data.domain-weight-floor"] = _linear_window(
        _as_float(_best_value(best_run, "data.domain-weight-floor", 0.50), 0.50),
        0.15,
        0.05,
        0.95,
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
            log_low = math.log(low)
            log_high = math.log(high)
            value = math.exp(log_low + q * (log_high - log_low))
        else:
            value = low + q * (high - low)
        values.append(round(float(value), 12))
    return values


def _balanced_choice_values(
    rng: random.Random,
    values: list[object],
    n: int,
) -> list[object]:
    if n <= 0:
        return []
    pool: list[object] = []
    while len(pool) < n:
        chunk = list(values)
        rng.shuffle(chunk)
        pool.extend(chunk)
    return pool[:n]


def generate_trial_plan_payload(
    *,
    trials: int,
    seed: int,
    partition_type: str,
    partition_alpha: float,
    active_agencies: str,
    agency_test_scope: str,
    agency_data_mode: str,
    agency_nodes_per_agency: int,
    fixed_server_rounds: int | None,
    cadt_lite_search: bool,
    cadt_lite_refine_from: Path | None,
) -> dict[str, object]:
    """Generate a fixed space-filling trial plan payload."""
    space = _copy_space(DEFAULT_SPACE)
    float_ranges = _copy_ranges(FLOAT_RANGES)
    cadt_lite_space = _copy_space(CADT_LITE_SPACE)
    cadt_lite_float_ranges = _copy_ranges(CADT_LITE_FLOAT_RANGES)
    refinement_source = None
    if cadt_lite_refine_from is not None:
        refinement_source = str(cadt_lite_refine_from)
        best_run = json.loads(cadt_lite_refine_from.read_text(encoding="utf-8"))
        space, float_ranges, cadt_lite_space, cadt_lite_float_ranges = build_refinement_spaces(
            best_run
        )
        cadt_lite_search = True

    rng = random.Random(seed)
    categorical_sequences = {
        key: _balanced_choice_values(rng, values, trials) for key, values in space.items()
    }
    float_sequences = {
        key: _space_filling_float_values(rng, low, high, mode, trials)
        for key, (low, high, mode) in float_ranges.items()
    }
    if cadt_lite_search:
        for key, values in cadt_lite_space.items():
            categorical_sequences[key] = _balanced_choice_values(rng, values, trials)
        for key, (low, high, mode) in cadt_lite_float_ranges.items():
            float_sequences[key] = _space_filling_float_values(rng, low, high, mode, trials)

    generated_trials: list[dict[str, object]] = []
    for trial_id in range(1, trials + 1):
        run_config: dict[str, object] = {
            "partition-type": partition_type,
            "active-agencies": active_agencies,
            "agency-test-scope": agency_test_scope,
            "agency-data-mode": agency_data_mode,
            "agency-nodes-per-agency": agency_nodes_per_agency,
            "partition-alpha": partition_alpha,
        }
        idx = trial_id - 1
        for key, values in categorical_sequences.items():
            run_config[key] = values[idx]
        for key, values in float_sequences.items():
            run_config[key] = values[idx]
        if fixed_server_rounds is not None:
            run_config["num-server-rounds"] = int(fixed_server_rounds)
        generated_trials.append(
            {
                "trial_id": trial_id,
                "run_config": run_config,
                "federation_config": {},
            }
        )

    return {
        "meta": {
            "seed": seed,
            "trials": trials,
            "purpose": "Rizemind local-network fixed-plan sweep with reusable trial configs.",
            "strategy": "space_filling",
            "fixed_server_rounds": fixed_server_rounds,
            "cadt_lite_search": bool(cadt_lite_search),
            "cadt_lite_refinement": refinement_source is not None,
            "cadt_lite_refine_from": refinement_source,
        },
        "trials": generated_trials,
    }


def format_value(value: Any) -> str:
    """Format a Flower config value for the CLI."""
    if isinstance(value, bool):
        return "true" if value else "false"
    if value is None:
        return "null"
    if isinstance(value, (int, float)):
        return repr(value)
    return f"\"{value}\""


def build_args(flag: str, updates: dict[str, Any]) -> list[str]:
    """Build repeated CLI flag arguments from a key/value map."""
    args: list[str] = []
    for key, value in updates.items():
        args.extend([flag, f"{key}={format_value(value)}"])
    return args


def _is_true(value: Any) -> bool:
    if isinstance(value, bool):
        return value
    return str(value).strip().lower() in {"1", "true", "yes", "on"}


def _slugify(value: object) -> str:
    text = str(value).strip().lower()
    cleaned = "".join(ch if ch.isalnum() else "-" for ch in text)
    while "--" in cleaned:
        cleaned = cleaned.replace("--", "-")
    return cleaned.strip("-") or "run"


def _load_project_toml(project_root: Path) -> dict[str, Any]:
    with (project_root / "pyproject.toml").open("rb") as handle:
        return tomllib.load(handle)


def resolve_flwr_command(project_root: Path, federation: str) -> list[str]:
    """Resolve the Flower CLI command for the blueprint environment."""
    candidates = [
        [project_root / ".venv" / "Scripts" / "python.exe", "-m", "flwr.cli.app", "run", str(project_root), federation],
        [project_root / ".venv" / "bin" / "python", "-m", "flwr.cli.app", "run", str(project_root), federation],
    ]
    for candidate in candidates:
        if Path(candidate[0]).exists():
            return [str(part) for part in candidate]
    return [sys.executable, "-m", "flwr.cli.app", "run", str(project_root), federation]


def resolve_workspace_python(workspace_root: Path) -> list[str]:
    """Resolve the Python interpreter that can run the workspace data scripts."""
    candidates = [
        workspace_root / ".venv" / "Scripts" / "python.exe",
        workspace_root / ".venv" / "bin" / "python",
        workspace_root / ".venv-rizemind" / "Scripts" / "python.exe",
        workspace_root / ".venv-rizemind" / "bin" / "python",
    ]
    for candidate in candidates:
        if candidate.exists():
            return [str(candidate)]
    return [sys.executable]


def rebuild_data_artifacts(
    workspace_root: Path,
    run_config: dict[str, Any],
    run_env: dict[str, str],
    trial_dir: Path,
) -> None:
    """Rebuild workspace-level FL data artifacts when a trial changes data controls."""
    partition_type = str(run_config.get("partition-type", "iid")).strip().lower()
    data_keys = [key for key in run_config if key.startswith("data.")]
    needs_rebuild = bool(data_keys) or (
        partition_type == "agency"
        and str(run_config.get("agency-data-mode", "default")).strip().lower()
        != "default"
    )
    if not needs_rebuild:
        return

    script_name = "make_agency_partitions.py" if partition_type == "agency" else "make_partitions.py"
    cmd = resolve_workspace_python(workspace_root) + [str(workspace_root / "scripts" / script_name)]

    for key, flag in DATA_CONFIG_TO_CLI.items():
        if key in run_config:
            cmd.extend([flag, str(run_config[key])])
    if _is_true(run_config.get("data.cadt-class-balance", False)):
        cmd.append("--cadt-class-balance")
    if partition_type == "agency" and "agency-data-mode" in run_config:
        cmd.extend(["--agency-data-mode", str(run_config["agency-data-mode"])])
    if partition_type == "agency" and "agency-nodes-per-agency" in run_config:
        cmd.extend(["--agency-nodes-per-agency", str(run_config["agency-nodes-per-agency"])])

    completed = subprocess.run(
        cmd,
        cwd=workspace_root,
        shell=False,
        env=run_env,
        capture_output=True,
        text=True,
    )
    (trial_dir / "artifact_rebuild_stdout.txt").write_text(
        completed.stdout or "",
        encoding="utf-8",
    )
    (trial_dir / "artifact_rebuild_stderr.txt").write_text(
        completed.stderr or "",
        encoding="utf-8",
    )
    if completed.returncode != 0:
        raise RuntimeError(
            f"Data artifact rebuild failed with return code {completed.returncode}."
        )


def resolve_export_root(
    project_root: Path,
    workspace_root: Path,
    artifacts_root: Path | None = None,
) -> Path:
    """Resolve the host-side export root used by the Dockerized Rizemind run."""
    project_toml = _load_project_toml(project_root)
    experiment_name = (
        project_toml.get("tool", {})
        .get("mlflow", {})
        .get("config", {})
        .get("experiment_name", "rizemind_local_chain")
    )
    host_artifacts_root = (
        artifacts_root.resolve()
        if artifacts_root is not None
        else (workspace_root / "artifacts" / "rizemind_local_chain").resolve()
    )
    return host_artifacts_root / "exports" / _slugify(experiment_name)


def required_agency_nodes(run_config: dict[str, Any]) -> int:
    """Return the minimum number of local nodes required for an agency trial."""
    active = str(run_config.get("active-agencies", "all")).strip().lower()
    agency_data_mode = str(run_config.get("agency-data-mode", "default")).strip().lower()
    agency_nodes_per_agency = int(run_config.get("agency-nodes-per-agency", 1))

    if agency_data_mode == "agency-specific-cadt-v1":
        if active == "all":
            return 3 * agency_nodes_per_agency
        selected_humans = [
            token
            for token in active.split(",")
            if token.strip() and token.strip().lower() != "cadt"
        ]
        return len(selected_humans) * agency_nodes_per_agency

    if active == "all":
        return 4
    return len([token for token in active.split(",") if token.strip()])


def list_export_dirs(export_root: Path) -> set[Path]:
    """Return the existing exported run directories."""
    if not export_root.exists():
        return set()
    return {path.resolve() for path in export_root.iterdir() if path.is_dir()}


def select_new_export_dir(before: set[Path], export_root: Path) -> Path | None:
    """Select the newly created export directory for a successful trial."""
    after = list_export_dirs(export_root)
    new_dirs = [path for path in after if path not in before]
    if not new_dirs:
        return None
    return sorted(new_dirs, key=lambda path: (path.stat().st_mtime, path.name))[-1]


def summarize_export_dir(export_dir: Path, trial_dir: Path) -> dict[str, Any]:
    """Read a completed Rizemind export directory into a summary row."""
    required_files = {
        "run_summary": export_dir / "run_summary.json",
        "metrics_history": export_dir / "metrics_history.csv",
        "final_test_metrics": export_dir / "final_test_metrics.json",
    }
    missing = [name for name, path in required_files.items() if not path.exists()]
    if missing:
        raise RuntimeError(f"Missing export files in {export_dir}: {', '.join(missing)}")

    run_summary = json.loads(required_files["run_summary"].read_text(encoding="utf-8"))
    history = pd.read_csv(required_files["metrics_history"])
    final_test = json.loads(required_files["final_test_metrics"].read_text(encoding="utf-8"))

    for name in [
        "metrics_history.csv",
        "final_test_metrics.json",
        "run_summary.json",
        "rizemind_audit.json",
        "rizemind_contributions.csv",
        "training_config.json",
        "xgboost_params.json",
        "final_model.json",
    ]:
        source = export_dir / name
        if source.exists():
            shutil.copy2(source, trial_dir / name)

    if history.empty:
        raise RuntimeError(f"Metrics history is empty in {export_dir}")

    best_idx = history["val_f1_macro"].idxmax()
    best_row = history.loc[best_idx]
    final_test_accuracy = float(final_test["test_accuracy"])
    final_test_f1_macro = float(final_test["test_f1_macro"])
    final_test_f1_weighted = float(final_test["test_f1_weighted"])

    return {
        "artifact_dir": str(export_dir),
        "best_round": int(run_summary.get("best_round", best_row["round"])),
        "best_val_accuracy": float(run_summary.get("best_val_accuracy", best_row["val_accuracy"])),
        "best_val_f1_macro": float(run_summary.get("best_val_f1_macro", best_row["val_f1_macro"])),
        "best_val_f1_weighted": float(best_row["val_f1_weighted"]),
        "final_test_accuracy": final_test_accuracy,
        "final_test_f1_macro": final_test_f1_macro,
        "final_test_f1_weighted": final_test_f1_weighted,
        "val_test_gap_accuracy": float(best_row["val_accuracy"] - final_test_accuracy),
        "val_test_gap_f1_macro": float(best_row["val_f1_macro"] - final_test_f1_macro),
        "rounds_completed": int(run_summary.get("rounds_completed", history["round"].iloc[-1])),
        "stopped_early": bool(run_summary.get("stopped_early", False)),
    }


def run_trial_plan(
    *,
    plan: Path,
    num_supernodes: int,
    project_root: Path,
    workspace_root: Path,
    out_dir: Path,
    federation: str,
    artifacts_root: Path | None = None,
) -> Path:
    """Run a fixed trial plan against the Rizemind local-network blueprint."""
    payload = json.loads(plan.read_text(encoding="utf-8"))
    trials = payload["trials"]
    project_root = project_root.resolve()
    workspace_root = workspace_root.resolve()
    out_dir = out_dir.resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    shutil.copy2(plan, out_dir / "plan.json")

    export_root = resolve_export_root(project_root, workspace_root, artifacts_root)
    flwr_cmd = resolve_flwr_command(project_root, federation)

    run_env = os.environ.copy()
    runtime_bin_dir = Path(flwr_cmd[0]).resolve().parent
    run_env["PATH"] = f"{runtime_bin_dir}{os.pathsep}{run_env.get('PATH', '')}"
    run_env["PYTHONPATH"] = (
        f"{project_root}{os.pathsep}{workspace_root}{os.pathsep}{run_env.get('PYTHONPATH', '')}"
    ).strip(os.pathsep)

    summary_rows: list[dict[str, Any]] = []
    for trial in trials:
        trial_id = int(trial["trial_id"])
        trial_dir = out_dir / f"trial_{trial_id:04d}"
        trial_dir.mkdir(parents=True, exist_ok=True)
        row: dict[str, Any] = {
            "trial_id": trial_id,
            "num_supernodes": num_supernodes,
            "status": "failed",
            "return_code": None,
        }
        try:
            run_config = dict(trial["run_config"])
            federation_config = dict(trial.get("federation_config", {}))
            run_config["num-supernodes"] = int(num_supernodes)

            partition_type = str(run_config.get("partition-type", "agency")).strip().lower()
            if partition_type == "agency":
                required_nodes = required_agency_nodes(run_config)
                if num_supernodes < required_nodes:
                    raise ValueError(
                        "agency mode requires at least "
                        f"{required_nodes} nodes for active-agencies="
                        f"{run_config.get('active-agencies', 'all')!r}; "
                        f"received num-supernodes={num_supernodes}"
                    )
            if partition_type in {"iid", "dirichlet"}:
                run_config["min-train-nodes"] = num_supernodes
                run_config["min-evaluate-nodes"] = num_supernodes
                run_config["min-available-nodes"] = num_supernodes

            row.update({f"cfg_{key}": value for key, value in run_config.items()})

            rebuild_data_artifacts(workspace_root, run_config, run_env, trial_dir)

            flower_run_config = {
                key: value for key, value in run_config.items() if not key.startswith("data.")
            }
            before_exports = list_export_dirs(export_root)
            cmd = flwr_cmd + build_args("--federation-config", federation_config) + build_args(
                "--run-config",
                flower_run_config,
            )
            completed = subprocess.run(
                cmd,
                cwd=project_root,
                shell=False,
                env=run_env,
                capture_output=True,
                text=True,
            )
            (trial_dir / "run_stdout.txt").write_text(completed.stdout or "", encoding="utf-8")
            (trial_dir / "run_stderr.txt").write_text(completed.stderr or "", encoding="utf-8")

            row["return_code"] = int(completed.returncode)
            if completed.returncode != 0:
                row["status"] = "failed"
            else:
                export_dir = select_new_export_dir(before_exports, export_root)
                if export_dir is None:
                    row["status"] = "artifact_error"
                    row["runner_error"] = "successful run produced no new export directory"
                else:
                    row.update(summarize_export_dir(export_dir, trial_dir))
                    row["status"] = "ok"
        except Exception as exc:  # pragma: no cover - defensive wrapper for long sweeps
            (trial_dir / "runner_exception.txt").write_text(
                traceback.format_exc(),
                encoding="utf-8",
            )
            row["status"] = "runner_error"
            row["runner_error"] = repr(exc)
        summary_rows.append(row)

    summary_df = pd.DataFrame(summary_rows)
    if "best_val_f1_macro" not in summary_df.columns:
        summary_df["best_val_f1_macro"] = np.nan
    summary_df["status_rank"] = summary_df["status"].map(STATUS_ORDER).fillna(99)
    summary_df = summary_df.sort_values(
        ["status_rank", "best_val_f1_macro"],
        ascending=[True, False],
        na_position="last",
    ).drop(columns=["status_rank"])

    summary_path = out_dir / "summary.csv"
    summary_df.to_csv(summary_path, index=False)

    ok_df = summary_df[summary_df["status"] == "ok"].copy()
    if not {"best_val_f1_macro", "final_test_f1_macro"}.issubset(ok_df.columns):
        ok_df = ok_df.iloc[0:0].copy()
    elif not ok_df.empty:
        ok_df = ok_df.dropna(subset=["best_val_f1_macro", "final_test_f1_macro"])

    if not ok_df.empty:
        best = ok_df.sort_values(
            ["best_val_f1_macro", "final_test_f1_macro"],
            ascending=[False, False],
        ).iloc[0].to_dict()
        (out_dir / "best_run.json").write_text(json.dumps(best, indent=2), encoding="utf-8")
        report_lines = [
            "# Rizemind FL Trial Plan Summary",
            "",
            f"- Federation: `{federation}`",
            f"- Node count: `{num_supernodes}`",
            f"- Trials completed: `{len(summary_df)}`",
            f"- Successful trials: `{len(ok_df)}`",
            f"- Best validation F1-macro: `{best['best_val_f1_macro']:.4f}`",
            f"- Final human-only test F1-macro: `{best['final_test_f1_macro']:.4f}`",
            f"- Validation-test F1 gap: `{best['val_test_gap_f1_macro']:.4f}`",
            f"- Best export dir: `{best['artifact_dir']}`",
        ]
        (out_dir / "report.md").write_text("\n".join(report_lines), encoding="utf-8")

    return summary_path


def cli_generate_trial_plan(argv: list[str] | None = None) -> int:
    """CLI entry point for generating a fixed trial plan."""
    parser = argparse.ArgumentParser()
    parser.add_argument("--trials", type=int, default=50)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--partition-type",
        choices=["iid", "dirichlet", "agency"],
        default="agency",
    )
    parser.add_argument("--partition-alpha", type=float, default=1.0)
    parser.add_argument("--active-agencies", default="calyx,bezero,sylvera,cadt")
    parser.add_argument("--agency-test-scope", choices=["selected", "all"], default="all")
    parser.add_argument(
        "--agency-data-mode",
        choices=["default", "agency-specific-cadt-v1"],
        default="default",
    )
    parser.add_argument("--agency-nodes-per-agency", type=int, default=1)
    parser.add_argument(
        "--fixed-server-rounds",
        type=int,
        default=50,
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
        help="Path to a previous CADT-lite best_run.json. Generates a narrower second-stage plan.",
    )
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args(argv)

    payload = generate_trial_plan_payload(
        trials=args.trials,
        seed=args.seed,
        partition_type=args.partition_type,
        partition_alpha=args.partition_alpha,
        active_agencies=args.active_agencies,
        agency_test_scope=args.agency_test_scope,
        agency_data_mode=args.agency_data_mode,
        agency_nodes_per_agency=args.agency_nodes_per_agency,
        fixed_server_rounds=args.fixed_server_rounds,
        cadt_lite_search=args.cadt_lite_search,
        cadt_lite_refine_from=args.cadt_lite_refine_from,
    )
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"Saved fixed trial plan to {args.out}")
    return 0


def cli_run_trial_plan(argv: list[str] | None = None) -> int:
    """CLI entry point for replaying a fixed trial plan."""
    parser = argparse.ArgumentParser()
    parser.add_argument("--plan", type=Path, required=True)
    parser.add_argument("--num-supernodes", type=int, default=4)
    parser.add_argument("--project-root", type=Path, default=Path(__file__).resolve().parents[1])
    parser.add_argument("--workspace-root", type=Path, default=None)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--federation", default="local-deployment")
    parser.add_argument("--artifacts-root", type=Path, default=None)
    args = parser.parse_args(argv)

    workspace_root = (
        args.workspace_root.resolve()
        if args.workspace_root is not None
        else args.project_root.resolve().parents[0]
    )
    summary_path = run_trial_plan(
        plan=args.plan,
        num_supernodes=args.num_supernodes,
        project_root=args.project_root,
        workspace_root=workspace_root,
        out_dir=args.out_dir,
        federation=args.federation,
        artifacts_root=args.artifacts_root,
    )
    print(f"Saved trial summary to {summary_path}")
    return 0
