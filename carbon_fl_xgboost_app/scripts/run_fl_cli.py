"""Run the Flower app with structured CLI options.

This launcher preserves quoted Flower config values by invoking the Flower CLI
via subprocess with an explicit argument list.
"""

from __future__ import annotations

import argparse
import os
import subprocess
import sys
from pathlib import Path
from typing import Any

from carbon_fl_xgboost.output_layout import RUN_DIR_ENV, reserve_run_directory


def format_run_config_value(value: Any) -> str:
    """Format values for Flower CLI --run-config / --federation-config."""
    if isinstance(value, bool):
        return "true" if value else "false"
    if value is None:
        return "null"
    if isinstance(value, (int, float)):
        return repr(value)
    if isinstance(value, str):
        return f"\"{value}\""
    raise TypeError(f"Unsupported value type for config override: {type(value)!r}")


def build_config_args(flag: str, updates: dict[str, Any]) -> list[str]:
    """Build repeated Flower config override arguments."""
    args: list[str] = []
    for key, value in updates.items():
        args.extend([flag, f"{key}={format_run_config_value(value)}"])
    return args


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--project-root", type=Path, default=Path(__file__).resolve().parents[1])
    parser.add_argument("--partition-type", choices=["iid", "dirichlet", "agency"], default=None)
    parser.add_argument("--partition-alpha", type=float, default=None)
    parser.add_argument("--num-supernodes", type=int, default=None)
    parser.add_argument("--active-agencies", default=None)
    parser.add_argument("--agency-test-scope", choices=["selected", "all"], default=None)
    parser.add_argument("--agency-data-mode", choices=["default", "agency-specific-cadt-v1"], default=None)
    parser.add_argument("--agency-nodes-per-agency", type=int, default=None)
    parser.add_argument("--num-server-rounds", type=int, default=None)
    parser.add_argument("--local-epochs", type=int, default=None)
    parser.add_argument("--disable-early-stop", action="store_true")
    parser.add_argument("--experiment-id", default="direct-fl-run")
    parser.add_argument("--run-dir", type=Path, default=None)
    parser.add_argument("extra_args", nargs=argparse.REMAINDER)
    args = parser.parse_args()

    project_root = args.project_root.resolve()
    flwr_cmd = [sys.executable, "-m", "flwr.cli.app", "run", str(project_root)]

    run_updates = {
        key: value
        for key, value in {
            "partition-type": args.partition_type,
            "partition-alpha": args.partition_alpha,
            "active-agencies": args.active_agencies,
            "agency-test-scope": args.agency_test_scope,
            "agency-data-mode": args.agency_data_mode,
            "agency-nodes-per-agency": args.agency_nodes_per_agency,
            "num-server-rounds": args.num_server_rounds,
            "local-epochs": args.local_epochs,
            "early-stop-enabled": False if args.disable_early_stop else None,
        }.items()
        if value is not None
    }

    federation_updates = {
        key: value
        for key, value in {
            "options.num-supernodes": args.num_supernodes,
        }.items()
        if value is not None
    }

    if args.num_supernodes is not None and args.partition_type in {"iid", "dirichlet"}:
        run_updates["min-train-nodes"] = args.num_supernodes
        run_updates["min-evaluate-nodes"] = args.num_supernodes
        run_updates["min-available-nodes"] = args.num_supernodes

    cmd = (
        flwr_cmd
        + build_config_args("--federation-config", federation_updates)
        + build_config_args("--run-config", run_updates)
    )

    extra_args = list(args.extra_args)
    if extra_args and extra_args[0] == "--":
        extra_args = extra_args[1:]
    cmd.extend(extra_args)

    run_env = os.environ.copy()
    runtime_bin_dir = Path(sys.executable).resolve().parent
    run_env["PATH"] = f"{runtime_bin_dir}{os.pathsep}{run_env.get('PATH', '')}"
    base_pythonpath = str(project_root)
    if run_env.get("PYTHONPATH"):
        base_pythonpath = f"{base_pythonpath}{os.pathsep}{run_env['PYTHONPATH']}"
    run_env["PYTHONPATH"] = base_pythonpath

    run_dir = reserve_run_directory(
        project_root,
        experiment_id=args.experiment_id,
        requested_path=args.run_dir,
        repo_root=project_root.parent,
    )
    run_env[RUN_DIR_ENV] = str(run_dir)
    print(f"Reserved run directory: {run_dir}")

    completed = subprocess.run(cmd, cwd=project_root, shell=False, env=run_env)
    return int(completed.returncode)


if __name__ == "__main__":
    raise SystemExit(main())
