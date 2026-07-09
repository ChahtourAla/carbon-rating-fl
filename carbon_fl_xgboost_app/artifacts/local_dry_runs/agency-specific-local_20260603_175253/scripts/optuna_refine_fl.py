"""Optional second-stage Optuna refinement for the final FL configuration."""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
from pathlib import Path
from typing import Any

try:
    import optuna
except Exception as exc:  # pragma: no cover
    raise SystemExit(
        "Optuna is not installed in this environment. Install the FL repo with optional dependencies first."
    ) from exc

import pandas as pd


def format_value(value: Any) -> str:
    if isinstance(value, bool):
        return "true" if value else "false"
    if value is None:
        return "null"
    if isinstance(value, (int, float)):
        return repr(value)
    return f"\"{value}\""


def build_args(flag: str, updates: dict[str, Any]) -> list[str]:
    args: list[str] = []
    for key, value in updates.items():
        args.extend([flag, f"{key}={format_value(value)}"])
    return args


def resolve_flwr_command(project_root: Path) -> list[str]:
    candidates = [
        [project_root / ".venv" / "Scripts" / "python.exe", "-m", "flwr.cli.app", "run", str(project_root)],
        [project_root / ".venv" / "bin" / "python", "-m", "flwr.cli.app", "run", str(project_root)],
    ]
    for candidate in candidates:
        if Path(candidate[0]).exists():
            return [str(part) for part in candidate]
    return [sys.executable, "-m", "flwr.cli.app", "run", str(project_root)]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--project-root", type=Path, default=Path(__file__).resolve().parents[1])
    parser.add_argument("--num-supernodes", type=int, default=2)
    parser.add_argument("--trials", type=int, default=20)
    parser.add_argument("--partition-type", choices=["iid", "dirichlet", "agency"], default="agency")
    parser.add_argument("--active-agencies", default="all")
    parser.add_argument("--agency-test-scope", choices=["selected", "all"], default="all")
    parser.add_argument("--out-dir", type=Path, required=True)
    args = parser.parse_args()

    project_root = args.project_root.resolve()
    out_dir = args.out_dir.resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    flwr_cmd = resolve_flwr_command(project_root)

    run_env = os.environ.copy()
    runtime_bin_dir = Path(flwr_cmd[0]).resolve().parent
    run_env["PATH"] = f"{runtime_bin_dir}{os.pathsep}{run_env.get('PATH', '')}"
    run_env["PYTHONPATH"] = f"{project_root}{os.pathsep}{run_env.get('PYTHONPATH', '')}".strip(os.pathsep)

    def objective(trial: optuna.Trial) -> float:
        run_config = {
            "partition-type": args.partition_type,
            "active-agencies": args.active_agencies,
            "agency-test-scope": args.agency_test_scope,
            "num-server-rounds": trial.suggest_categorical("num-server-rounds", [20, 30, 40, 50, 60, 80]),
            "local-epochs": trial.suggest_categorical("local-epochs", [1, 2, 3, 4, 5, 6]),
            "fraction-train": 1.0,
            "fraction-evaluate": 1.0,
            "early-stop-min-rounds": trial.suggest_categorical("early-stop-min-rounds", [8, 10, 12, 15]),
            "early-stop-patience": trial.suggest_categorical("early-stop-patience", [6, 8, 10, 12]),
            "params.eta": trial.suggest_float("params.eta", 0.003, 0.20, log=True),
            "params.max_depth": trial.suggest_int("params.max_depth", 3, 10),
            "params.subsample": trial.suggest_float("params.subsample", 0.50, 1.00),
            "params.colsample_bytree": trial.suggest_float("params.colsample_bytree", 0.50, 1.00),
            "params.min_child_weight": trial.suggest_int("params.min_child_weight", 1, 12),
            "params.gamma": trial.suggest_float("params.gamma", 0.0, 5.0),
            "params.reg_alpha": trial.suggest_float("params.reg_alpha", 1e-4, 10.0, log=True),
            "params.reg_lambda": trial.suggest_float("params.reg_lambda", 1e-3, 20.0, log=True),
            "params.max_delta_step": trial.suggest_int("params.max_delta_step", 0, 8),
        }
        federation_config = {"options.num-supernodes": args.num_supernodes}
        if args.partition_type in {"iid", "dirichlet"}:
            run_config["min-train-nodes"] = args.num_supernodes
            run_config["min-evaluate-nodes"] = args.num_supernodes
            run_config["min-available-nodes"] = args.num_supernodes

        metrics_path = project_root / "artifacts" / "metrics_history.csv"
        final_test_path = project_root / "artifacts" / "final_test_metrics.json"
        for path in [metrics_path, final_test_path]:
            if path.exists():
                path.unlink()

        cmd = flwr_cmd + build_args("--federation-config", federation_config) + build_args("--run-config", run_config)
        completed = subprocess.run(cmd, cwd=project_root, shell=False, env=run_env, capture_output=True, text=True)
        if completed.returncode != 0 or not metrics_path.exists():
            return float("-inf")
        history = pd.read_csv(metrics_path)
        best_idx = history["val_f1_macro"].idxmax()
        best_row = history.loc[best_idx]
        trial.set_user_attr("best_val_accuracy", float(best_row["val_accuracy"]))
        trial.set_user_attr("best_val_f1_macro", float(best_row["val_f1_macro"]))
        if final_test_path.exists():
            final_test = json.loads(final_test_path.read_text(encoding="utf-8"))
            trial.set_user_attr("final_test_f1_macro", float(final_test["test_f1_macro"]))
        return float(best_row["val_f1_macro"])

    study = optuna.create_study(direction="maximize")
    study.optimize(objective, n_trials=args.trials)

    payload = {
        "best_value": float(study.best_value),
        "best_params": study.best_params,
        "best_user_attrs": study.best_trial.user_attrs,
        "trials": len(study.trials),
    }
    (out_dir / "best_run.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"Saved Optuna refinement summary to {out_dir / 'best_run.json'}")


if __name__ == "__main__":
    main()
