"""Automated FL hyperparameter search for this Flower XGBoost project.

What this script does:
1) samples FL and XGBoost parameters from a defined search space
2) updates pyproject.toml for each trial (kept for compatibility)
3) runs Flower with explicit `--run-config` overrides so each trial is enforced
4) reads artifacts/metrics_history.csv and records best validation metric
5) saves per-trial artifacts and prints the best trial overall

Usage:
    python scripts/auto_hpo_fl.py --trials 30 --seed 42
    python scripts/auto_hpo_fl.py --trials 30 --partition-type dirichlet --partition-alpha 0.5
    python scripts/auto_hpo_fl.py --trials 30 --partition-type agency --active-agencies all
    python scripts/auto_hpo_fl.py --trials 30 --partition-type agency --active-agencies sylvera --agency-test-scope all
"""

from __future__ import annotations

import argparse
import json
import os
import random
import re
import shutil
import subprocess
import sys
from datetime import datetime
from pathlib import Path
from typing import Any

import pandas as pd


DEFAULT_PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_PYPROJECT = DEFAULT_PROJECT_ROOT / "pyproject.toml"
DEFAULT_ARTIFACTS_DIR = DEFAULT_PROJECT_ROOT / "artifacts"


IID_SEARCH_SPACE: dict[str, dict[str, Any]] = {
    # FL schedule / runtime
    "num-server-rounds": {"type": "choice", "values": [4, 6, 8, 10, 12]},
    "local-epochs": {"type": "choice", "values": [1, 2, 3, 4]},
    "fraction-train": {"type": "choice", "values": [0.6, 0.8, 1.0]},
    "fraction-evaluate": {"type": "choice", "values": [1.0]},
    "early-stop-min-rounds": {"type": "choice", "values": [1, 3]},
    "early-stop-patience": {"type": "choice", "values": [3, 5]},

    # XGBoost hyperparameters
    "params.eta": {"type": "choice", "values": [0.005, 0.01, 0.02, 0.03]},
    "params.max_depth": {"type": "choice", "values": [3, 4, 5, 6]},
    "params.subsample": {"type": "choice", "values": [0.7, 0.8, 0.9, 1.0]},
    "params.colsample_bytree": {"type": "choice", "values": [0.7, 0.8, 0.9, 1.0]},
    "params.min_child_weight": {"type": "choice", "values": [1, 3, 5]},
    "params.gamma": {"type": "choice", "values": [0.0, 0.5, 1.0, 2.0, 4.0]},
    "params.reg_alpha": {"type": "choice", "values": [0.0, 0.1, 0.5, 1.0]},
    "params.reg_lambda": {"type": "choice", "values": [0.1, 1.0, 5.0, 10.0]},
}

NON_IID_LONG_RUN_OVERRIDES: dict[str, dict[str, Any]] = {
    "num-server-rounds": {"type": "choice", "values": [20, 30, 40, 50]},
    "fraction-train": {"type": "choice", "values": [1.0]},
    "early-stop-min-rounds": {"type": "choice", "values": [10, 15]},
    "early-stop-patience": {"type": "choice", "values": [8, 10]},
    "partition-alpha": {"type": "choice", "values": [1.0, 2.0, 5.0]},
}

AGENCY_SEARCH_OVERRIDES: dict[str, dict[str, Any]] = {
    "num-server-rounds": {"type": "choice", "values": [20, 30, 40, 50]},
    "fraction-train": {"type": "choice", "values": [1.0]},
    "early-stop-min-rounds": {"type": "choice", "values": [10, 15]},
    "early-stop-patience": {"type": "choice", "values": [8, 10]},
}


def sample_config(space: dict[str, dict[str, Any]]) -> dict[str, Any]:
    """Draw one config from the search space."""
    cfg: dict[str, Any] = {}
    for key, spec in space.items():
        if spec["type"] == "choice":
            cfg[key] = random.choice(spec["values"])
        else:
            raise ValueError(f"Unsupported sampling type: {spec['type']}")
    return cfg


def infer_partition_type(cli_partition_type: str | None, pyproject_content: str) -> str:
    """Resolve the active partition mode from CLI override or pyproject default."""
    if cli_partition_type is not None:
        return cli_partition_type

    match = re.search(r'^partition-type\s*=\s*"([^"]+)"\s*$', pyproject_content, flags=re.M)
    if match:
        return match.group(1).strip().lower()
    return "iid"


def build_search_space(partition_type: str) -> dict[str, dict[str, Any]]:
    """Return the search space for the active partition mode."""
    normalized = str(partition_type).strip().lower().replace("_", "-")
    search_space = IID_SEARCH_SPACE.copy()
    if normalized in {"dirichlet", "non-iid", "noniid"}:
        search_space.update(NON_IID_LONG_RUN_OVERRIDES)
    elif normalized == "agency":
        search_space.update(AGENCY_SEARCH_OVERRIDES)
    return search_space


def infer_metric(cli_metric: str | None, partition_type: str) -> str:
    """Resolve the ranking metric for the active partition mode."""
    if cli_metric is not None:
        return cli_metric

    normalized = str(partition_type).strip().lower().replace("_", "-")
    if normalized in {"dirichlet", "non-iid", "noniid", "agency"}:
        return "final_f1_macro"
    return "final_accuracy"


def infer_agency_test_scope(cli_scope: str | None, pyproject_content: str) -> str:
    """Resolve agency evaluation scope from CLI override or pyproject default."""
    if cli_scope is not None:
        return cli_scope

    match = re.search(r'^agency-test-scope\s*=\s*"([^"]+)"\s*$', pyproject_content, flags=re.M)
    if match:
        return match.group(1).strip().lower()
    return "selected"


def format_toml_value(value: object) -> str:
    """Return a TOML-compatible scalar string."""
    if isinstance(value, bool):
        return "true" if value else "false"
    if isinstance(value, int):
        return str(value)
    if isinstance(value, float):
        # Keep a stable compact representation.
        return repr(float(value))
    if isinstance(value, str):
        return json.dumps(value)
    raise TypeError(f"Unsupported value type for pyproject update: {type(value)!r}")


def format_run_config_value(value: Any) -> str:
    """Format values for Flower CLI `--run-config`."""
    if isinstance(value, bool):
        return "true" if value else "false"
    if value is None:
        return "null"
    if isinstance(value, (int, float)):
        return repr(value)
    if isinstance(value, str):
        return f"\"{value}\""
    raise TypeError(f"Unsupported value type for run-config: {type(value)!r}")


def has_fatal_simulation_error(stdout: str, stderr: str) -> bool:
    """Return True when CLI output indicates a failed Flower simulation."""
    text = f"{stdout}\n{stderr}".lower()
    markers = [
        "project configuration could not be loaded",
        "command '['flower-simulation'",
        "returned non-zero exit status",
        "exception in serverapp thread",
        "serverapp thread raised an exception",
        "unable to load module",
        "traceback (most recent call last):",
        "module 'xgboost' not found",
        "unable to import module",
        "an exception occurred !!",
        "error: unable to import module",
    ]
    return any(marker in text for marker in markers)


def build_run_config_args(updates: dict[str, Any]) -> list[str]:
    args: list[str] = []
    for key, value in updates.items():
        args.extend(["--run-config", f"{key}={format_run_config_value(value)}"])
    return args


def update_pyproject_content(content: str, updates: dict[str, Any]) -> str:
    """Apply key-wise replacements into pyproject.toml text."""
    out = content
    for key, value in updates.items():
        val = format_toml_value(value)
        if key.startswith("params."):
            pattern = rf"^{re.escape(key)}\s*=.*$"
        else:
            pattern = rf"^{re.escape(key)}\s*=.*$"
        replacement = f"{key} = {val}"
        out_new, n = re.subn(pattern, replacement, out, count=1, flags=re.M)
        if n == 0:
            raise ValueError(f"Could not find key '{key}' in pyproject.toml")
        out = out_new
    return out


def run_one_trial(
    flwr_cmd: list[str],
    project_root: Path,
    trial_id: int,
    updates: dict[str, Any],
    artifacts_dir: Path,
) -> tuple[dict[str, Any], pd.Series]:
    """Run one FL trial and return metrics summary."""
    trial_dir = artifacts_dir / f"trial_{trial_id:04d}"
    trial_dir.mkdir(parents=True, exist_ok=True)

    res: dict[str, Any] = dict(updates)
    res["trial_id"] = trial_id
    res["started_at"] = datetime.utcnow().isoformat()

    trial_cmd = flwr_cmd + build_run_config_args(updates)
    cmd_txt = " ".join(trial_cmd)

    run_env = os.environ.copy()
    venv_scripts = Path(sys.executable).resolve().parent / "Scripts"
    run_env["PATH"] = f"{venv_scripts}{os.pathsep}{run_env.get('PATH', '')}"
    base_pythonpath = str(project_root)
    if run_env.get("PYTHONPATH"):
        base_pythonpath = f"{base_pythonpath}{os.pathsep}{run_env['PYTHONPATH']}"
    run_env["PYTHONPATH"] = base_pythonpath

    metrics_path = project_root / "artifacts" / "metrics_history.csv"
    # Always start each trial with a clean metrics output, so stale output from
    # previous runs cannot be silently reused.
    if metrics_path.exists():
        try:
            metrics_path.unlink()
        except OSError:
            res["status"] = "failed_cleanup"
            res["notes"] = "could not remove existing metrics_history.csv before trial"
            return res, pd.Series({"test_f1_macro": float("-inf")})

    p = subprocess.run(
        trial_cmd,
        cwd=project_root,
        capture_output=True,
        text=True,
        shell=False,
        env=run_env,
    )

    res["return_code"] = p.returncode
    res["command"] = cmd_txt
    (trial_dir / "run_stdout.txt").write_text(p.stdout or "", encoding="utf-8")
    (trial_dir / "run_stderr.txt").write_text(p.stderr or "", encoding="utf-8")

    if p.returncode != 0:
        res["status"] = "failed_command"
        res["notes"] = f"flwr run failed (return_code={p.returncode})"
        res["stderr_excerpt"] = (p.stderr or "").strip()[:1200]
        return res, pd.Series({"test_f1_macro": float("-inf")})

    if has_fatal_simulation_error(p.stdout or "", p.stderr or ""):
        res["status"] = "failed_simulation"
        res["notes"] = "flower simulation reported runtime errors"
        res["stderr_excerpt"] = (p.stderr or "").strip()[:1200]
        return res, pd.Series({"test_f1_macro": float("-inf")})

    if not metrics_path.exists():
        res["status"] = "missing_metrics"
        res["notes"] = "metrics_history.csv was not found after run"
        return res, pd.Series({"test_f1_macro": float("-inf")})

    df = pd.read_csv(metrics_path)
    dst = trial_dir / "metrics_history.csv"
    shutil.copy2(metrics_path, dst)

    if df.empty:
        res["status"] = "empty_metrics"
        return res, pd.Series({"test_f1_macro": float("-inf")})

    best_idx = df["test_f1_macro"].idxmax()
    best_row = df.loc[best_idx]

    res.update(
        {
            "status": "ok",
            "best_round": int(best_row["round"]),
            "best_f1_macro": float(best_row["test_f1_macro"]),
            "best_accuracy": float(best_row["test_accuracy"]),
            "best_f1_weighted": float(best_row["test_f1_weighted"]),
            "final_round": int(df["round"].iloc[-1]),
            "final_f1_macro": float(df["test_f1_macro"].iloc[-1]),
            "final_accuracy": float(df["test_accuracy"].iloc[-1]),
            "final_f1_weighted": float(df["test_f1_weighted"].iloc[-1]),
            "metrics_file": str(dst),
            "finished_at": datetime.utcnow().isoformat(),
        }
    )

    return res, best_row


def load_or_init_log(path: Path) -> list[dict[str, Any]]:
    if path.exists():
        return json.loads(path.read_text(encoding="utf-8"))
    return []


def save_log(path: Path, records: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        json.dump(records, f, indent=2, sort_keys=True)


def print_top(records: list[dict[str, Any]], metric: str, topk: int = 3) -> None:
    valid = [r for r in records if isinstance(r.get(metric), (int, float))]
    valid.sort(key=lambda r: float(r.get(metric, float("-inf"))), reverse=True)
    print(f"\\nTop {min(topk, len(valid))} trials by {metric}:")
    for i, rec in enumerate(valid[:topk], start=1):
        print(
            f"{i}. trial={rec['trial_id']} | "
            f"{metric}={rec[metric]:.6f} | rounds={rec['num-server-rounds']} | "
            f"epochs={rec['local-epochs']} | depth={rec['params.max_depth']} | "
            f"eta={rec['params.eta']} | frac_train={rec['fraction-train']}"
        )


def resolve_flwr_command(project_root: Path) -> list[str]:
    """Resolve the Flower CLI command for this project."""
    candidates = [
        [project_root / ".venv" / "Scripts" / "python.exe", "-m", "flwr.cli.app", "run", str(project_root)],
        [project_root / ".venv" / "bin" / "python", "-m", "flwr.cli.app", "run", str(project_root)],
        [project_root / ".venv" / "Scripts" / "flwr.exe", "run", str(project_root)],
        [project_root / ".venv" / "bin" / "flwr", "run", str(project_root)],
    ]
    for candidate in candidates:
        if Path(candidate[0]).exists():
            return [str(part) for part in candidate]
    return [sys.executable, "-m", "flwr.cli.app", "run", str(project_root)]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--trials", type=int, default=20, help="Number of trials to run")
    parser.add_argument("--seed", type=int, default=42, help="Random seed")
    parser.add_argument(
        "--project-root",
        type=Path,
        default=DEFAULT_PROJECT_ROOT,
        help="Project root (directory with pyproject.toml).",
    )
    parser.add_argument(
        "--pyproject",
        type=Path,
        default=DEFAULT_PYPROJECT,
        help="Path to pyproject.toml that contains Flower config.",
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=DEFAULT_ARTIFACTS_DIR / "auto_hpo",
        help="Directory that will store per-trial outputs.",
    )
    parser.add_argument(
        "--log-file",
        type=Path,
        default=None,
        help="Optional explicit path for the JSON log file.",
    )
    parser.add_argument(
        "--metric",
        default=None,
        choices=[
            "best_f1_macro",
            "best_accuracy",
            "final_f1_macro",
            "final_accuracy",
        ],
        help=(
            "Metric used for ranking best trial. "
            "Default is partition-aware: IID uses final_accuracy, "
            "Dirichlet non-IID uses final_f1_macro."
        ),
    )
    parser.add_argument(
        "--partition-type",
        choices=["iid", "dirichlet", "agency"],
        default=None,
        help="Optional fixed partition mode for all HPO trials.",
    )
    parser.add_argument(
        "--partition-label-column",
        default=None,
        help="Optional label column used by non-IID partitioning.",
    )
    parser.add_argument(
        "--partition-alpha",
        type=float,
        default=None,
        help="Optional Dirichlet alpha used when partition-type=dirichlet.",
    )
    parser.add_argument(
        "--partition-min-size",
        type=int,
        default=None,
        help="Optional minimum client partition size for Dirichlet partitioning.",
    )
    parser.add_argument(
        "--partition-seed",
        type=int,
        default=None,
        help="Optional partition seed used to make client splits reproducible.",
    )
    parser.add_argument(
        "--active-agencies",
        default=None,
        help=(
            "Optional agency subset for partition-type=agency. "
            "Use 'all' or a comma-separated list like 'calyx,sylvera'."
        ),
    )
    parser.add_argument(
        "--agency-test-scope",
        choices=["selected", "all"],
        default=None,
        help=(
            "Optional evaluation scope for partition-type=agency. "
            "'selected' tests only on the selected agencies; "
            "'all' tests on the full all-agency test set."
        ),
    )

    args = parser.parse_args()

    random.seed(args.seed)
    args.out_dir.mkdir(parents=True, exist_ok=True)

    log_file = args.log_file or (args.out_dir / "hpo_log.json")
    project_root = args.project_root.resolve()
    pyproject_path = args.pyproject.resolve()

    if not pyproject_path.exists():
        raise FileNotFoundError(f"pyproject.toml not found: {pyproject_path}")

    # Prefer the Flower CLI executable from the project virtualenv.
    flwr_cmd = resolve_flwr_command(project_root)

    # Keep baseline pyproject content and restore at end.
    # Use utf-8-sig to gracefully strip BOM if present (Flower/tomli cannot parse BOM-prefixed TOML).
    original_pyproject = pyproject_path.read_text(encoding="utf-8-sig")

    history = load_or_init_log(log_file)
    if not isinstance(history, list):
        history = []

    effective_partition_type = infer_partition_type(args.partition_type, original_pyproject)
    search_space = build_search_space(effective_partition_type)
    effective_metric = infer_metric(args.metric, effective_partition_type)
    effective_agency_test_scope = infer_agency_test_scope(
        args.agency_test_scope,
        original_pyproject,
    )

    print(
        f"Starting search: trials={args.trials}, project={project_root}, "
        f"partition_type={effective_partition_type}, metric={effective_metric}"
    )
    if effective_partition_type == "dirichlet":
        print(
            "Using non-IID search policy: "
            "rounds=[20,30,40,50], frac_train=[1.0], "
            "alpha=[1.0,2.0,5.0], early-stop-metric=test_f1_macro, "
            "early-stop-min-rounds=[10,15], early-stop-patience=[8,10]"
        )
    elif effective_partition_type == "agency":
        print(
            "Using agency search policy: "
            "rounds=[20,30,40,50], frac_train=[1.0], "
            "early-stop-metric=test_f1_macro, "
            "early-stop-min-rounds=[10,15], early-stop-patience=[8,10]"
        )

    fixed_partition_config = {
        key: value
        for key, value in {
            "partition-type": effective_partition_type,
            "partition-label-column": args.partition_label_column,
            "partition-alpha": args.partition_alpha,
            "partition-min-size": args.partition_min_size,
            "partition-seed": args.partition_seed,
            "active-agencies": (
                args.active_agencies
                if args.active_agencies is not None
                else ("all" if effective_partition_type == "agency" else None)
            ),
        }.items()
        if value is not None
    }
    if effective_partition_type in {"dirichlet", "agency"}:
        fixed_partition_config["early-stop-metric"] = "test_f1_macro"
    if effective_partition_type == "agency":
        fixed_partition_config["agency-test-scope"] = effective_agency_test_scope

    try:
        for trial in range(1, args.trials + 1):
            config = {**sample_config(search_space), **fixed_partition_config}
            next_pyproject = update_pyproject_content(original_pyproject, config)
            pyproject_path.write_text(next_pyproject, encoding="utf-8")

            partition_desc = ""
            if "partition-type" in config:
                partition_desc = f", partition={config['partition-type']}"
                if config["partition-type"] == "dirichlet" and "partition-alpha" in config:
                    partition_desc += f", alpha={config['partition-alpha']}"
                if config["partition-type"] == "agency" and "active-agencies" in config:
                    partition_desc += f", agencies={config['active-agencies']}"
                    partition_desc += f", test_scope={config['agency-test-scope']}"

            print(
                f"\\nTrial {trial}/{args.trials}: "
                f"rounds={config['num-server-rounds']}, "
                f"epochs={config['local-epochs']}, "
                f"frac={config['fraction-train']}, "
                f"depth={config['params.max_depth']}, "
                f"eta={config['params.eta']}"
                f"{partition_desc}"
            )

            trial_result, _ = run_one_trial(
                flwr_cmd=flwr_cmd,
                project_root=project_root,
                trial_id=trial,
                updates=config,
                artifacts_dir=args.out_dir,
            )
            history.append(trial_result)
            save_log(log_file, history)
            best_metric = max(r.get(effective_metric, float("-inf")) for r in history)
            print(f"Trial complete. Running best {effective_metric}: {best_metric:.6f}")

            print_top(history, metric=effective_metric, topk=3)
    finally:
        pyproject_path.write_text(original_pyproject, encoding="utf-8")

    valid = [r for r in history if r.get("status") == "ok"]
    if not valid:
        print("No successful trials found. Check logs for errors.")
        return

    valid.sort(key=lambda r: float(r[effective_metric]), reverse=True)
    best = valid[0]
    best_out = args.out_dir / "best_run.json"
    best_out.write_text(json.dumps(best, indent=2), encoding="utf-8")
    print(
        "\\nBest run:\\n"
        f"  trial={best['trial_id']} | {effective_metric}={best[effective_metric]:.6f}\\n"
        f"  best_round={best['best_round']} | rounds={best['num-server-rounds']} | "
        f"epochs={best['local-epochs']} | frac_train={best['fraction-train']}\\n"
        f"  depth={best['params.max_depth']} | eta={best['params.eta']} | "
        f"gamma={best['params.gamma']} | reg_lambda={best['params.reg_lambda']}\\n"
        f"  metrics_file={best['metrics_file']}\\n"
        f"  saved => {best_out}"
    )


if __name__ == "__main__":
    main()
