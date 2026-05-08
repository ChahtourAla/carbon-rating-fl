"""Replay a fixed FL trial plan so node-count comparisons use identical configs."""

from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
import traceback
from pathlib import Path
from typing import Any

import numpy as np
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


DATA_CONFIG_TO_CLI = {
    "data.min-domain-score": "--min-domain-score",
    "data.cadt-weight": "--cadt-weight",
    "data.domain-weight-floor": "--domain-weight-floor",
    "data.max-cadt-rows": "--max-cadt-rows",
    "data.cadt-participation-rate": "--cadt-participation-rate",
    "data.cadt-sample-seed": "--cadt-sample-seed",
}


def _is_true(value: Any) -> bool:
    if isinstance(value, bool):
        return value
    return str(value).strip().lower() in {"1", "true", "yes", "on"}


def rebuild_data_artifacts(project_root: Path, run_config: dict[str, Any], run_env: dict[str, str], trial_dir: Path) -> None:
    data_keys = [key for key in run_config if key.startswith("data.")]
    if not data_keys:
        return

    partition_type = str(run_config.get("partition-type", "iid")).strip().lower()
    script = "make_agency_partitions.py" if partition_type == "agency" else "make_partitions.py"
    cmd = [str(project_root / ".venv" / "Scripts" / "python.exe"), str(project_root / "scripts" / script)]
    if not Path(cmd[0]).exists():
        cmd = [sys.executable, str(project_root / "scripts" / script)]

    for key, flag in DATA_CONFIG_TO_CLI.items():
        if key in run_config:
            cmd.extend([flag, str(run_config[key])])
    if _is_true(run_config.get("data.cadt-class-balance", False)):
        cmd.append("--cadt-class-balance")
    if partition_type == "agency" and "agency-data-mode" in run_config:
        cmd.extend(["--agency-data-mode", str(run_config["agency-data-mode"])])
    if partition_type == "agency" and "agency-nodes-per-agency" in run_config:
        cmd.extend(["--agency-nodes-per-agency", str(run_config["agency-nodes-per-agency"])])

    completed = subprocess.run(cmd, cwd=project_root, shell=False, env=run_env, capture_output=True, text=True)
    (trial_dir / "artifact_rebuild_stdout.txt").write_text(completed.stdout or "", encoding="utf-8")
    (trial_dir / "artifact_rebuild_stderr.txt").write_text(completed.stderr or "", encoding="utf-8")
    if completed.returncode != 0:
        raise RuntimeError(f"Data artifact rebuild failed with return code {completed.returncode}.")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--plan", type=Path, required=True)
    parser.add_argument("--num-supernodes", type=int, required=True)
    parser.add_argument("--project-root", type=Path, default=Path(__file__).resolve().parents[1])
    parser.add_argument("--out-dir", type=Path, required=True)
    args = parser.parse_args()

    payload = json.loads(args.plan.read_text(encoding="utf-8"))
    trials = payload["trials"]
    project_root = args.project_root.resolve()
    out_dir = args.out_dir.resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    flwr_cmd = resolve_flwr_command(project_root)

    run_env = os.environ.copy()
    runtime_bin_dir = Path(flwr_cmd[0]).resolve().parent
    run_env["PATH"] = f"{runtime_bin_dir}{os.pathsep}{run_env.get('PATH', '')}"
    run_env["PYTHONPATH"] = f"{project_root}{os.pathsep}{run_env.get('PYTHONPATH', '')}".strip(os.pathsep)

    summary_rows: list[dict[str, Any]] = []
    for trial in trials:
        trial_id = int(trial["trial_id"])
        trial_dir = out_dir / f"trial_{trial_id:04d}"
        trial_dir.mkdir(parents=True, exist_ok=True)
        row: dict[str, Any] = {
            "trial_id": trial_id,
            "num_supernodes": args.num_supernodes,
            "status": "failed",
            "return_code": None,
        }
        try:
            metrics_path = project_root / "artifacts" / "metrics_history.csv"
            final_test_path = project_root / "artifacts" / "final_test_metrics.json"
            run_summary_path = project_root / "artifacts" / "run_summary.json"
            for path in [metrics_path, final_test_path, run_summary_path]:
                if path.exists():
                    path.unlink()

            run_config = dict(trial["run_config"])
            federation_config = dict(trial.get("federation_config", {}))
            federation_config["options.num-supernodes"] = args.num_supernodes
            partition_type = str(run_config.get("partition-type", "iid")).strip().lower()
            if partition_type == "agency":
                active = str(run_config.get("active-agencies", "all")).strip().lower()
                agency_data_mode = str(run_config.get("agency-data-mode", "default")).strip().lower()
                agency_nodes_per_agency = int(run_config.get("agency-nodes-per-agency", 1))
                if agency_data_mode == "agency-specific-cadt-v1":
                    if active == "all":
                        required_sources = 3 * agency_nodes_per_agency
                    else:
                        selected_humans = [
                            token for token in active.split(",") if token.strip() and token.strip().lower() != "cadt"
                        ]
                        required_sources = len(selected_humans) * agency_nodes_per_agency
                else:
                    required_sources = 4 if active == "all" else len([token for token in active.split(",") if token.strip()])
                if args.num_supernodes < required_sources:
                    raise ValueError(
                        f"agency mode requires at least {required_sources} nodes for active-agencies={active!r}; "
                        f"received num-supernodes={args.num_supernodes}"
                    )
            if str(run_config.get("partition-type", "")).strip().lower() in {"iid", "dirichlet"}:
                run_config["min-train-nodes"] = args.num_supernodes
                run_config["min-evaluate-nodes"] = args.num_supernodes
                run_config["min-available-nodes"] = args.num_supernodes

            row.update({f"cfg_{key}": value for key, value in run_config.items()})
            rebuild_data_artifacts(project_root, run_config, run_env, trial_dir)
            flower_run_config = {key: value for key, value in run_config.items() if not key.startswith("data.")}
            cmd = flwr_cmd + build_args("--federation-config", federation_config) + build_args("--run-config", flower_run_config)
            completed = subprocess.run(cmd, cwd=project_root, shell=False, env=run_env, capture_output=True, text=True)
            (trial_dir / "run_stdout.txt").write_text(completed.stdout or "", encoding="utf-8")
            (trial_dir / "run_stderr.txt").write_text(completed.stderr or "", encoding="utf-8")

            row["status"] = "ok" if completed.returncode == 0 else "failed"
            row["return_code"] = int(completed.returncode)

            if completed.returncode == 0 and metrics_path.exists() and final_test_path.exists():
                history = pd.read_csv(metrics_path)
                final_test = json.loads(final_test_path.read_text(encoding="utf-8"))
                run_summary = json.loads(run_summary_path.read_text(encoding="utf-8")) if run_summary_path.exists() else {}
                shutil.copy2(metrics_path, trial_dir / "metrics_history.csv")
                shutil.copy2(final_test_path, trial_dir / "final_test_metrics.json")
                if run_summary_path.exists():
                    shutil.copy2(run_summary_path, trial_dir / "run_summary.json")

                best_idx = history["val_f1_macro"].idxmax()
                best_row = history.loc[best_idx]
                row.update(
                    {
                        "best_round": int(best_row["round"]),
                        "best_val_accuracy": float(best_row["val_accuracy"]),
                        "best_val_f1_macro": float(best_row["val_f1_macro"]),
                        "best_val_f1_weighted": float(best_row["val_f1_weighted"]),
                        "final_test_accuracy": float(final_test["test_accuracy"]),
                        "final_test_f1_macro": float(final_test["test_f1_macro"]),
                        "final_test_f1_weighted": float(final_test["test_f1_weighted"]),
                        "val_test_gap_accuracy": float(best_row["val_accuracy"] - final_test["test_accuracy"]),
                        "val_test_gap_f1_macro": float(best_row["val_f1_macro"] - final_test["test_f1_macro"]),
                        "rounds_completed": int(run_summary.get("rounds_completed", history["round"].iloc[-1])),
                    }
                )
        except Exception as exc:  # pragma: no cover - defensive wrapper for long HPO runs
            (trial_dir / "runner_exception.txt").write_text(traceback.format_exc(), encoding="utf-8")
            row["status"] = "runner_error"
            row["runner_error"] = repr(exc)
        summary_rows.append(row)

    summary_df = pd.DataFrame(summary_rows)
    if "best_val_f1_macro" not in summary_df.columns:
        summary_df["best_val_f1_macro"] = np.nan
    summary_df = summary_df.sort_values(["status", "best_val_f1_macro"], ascending=[True, False], na_position="last")
    summary_path = out_dir / "summary.csv"
    summary_df.to_csv(summary_path, index=False)
    ok_df = summary_df[summary_df["status"] == "ok"].copy()
    if not {"best_val_f1_macro", "final_test_f1_macro"}.issubset(ok_df.columns):
        ok_df = ok_df.iloc[0:0].copy()
    elif not ok_df.empty:
        ok_df = ok_df.dropna(subset=["best_val_f1_macro", "final_test_f1_macro"])
    if not ok_df.empty:
        best = ok_df.sort_values(["best_val_f1_macro", "final_test_f1_macro"], ascending=[False, False]).iloc[0].to_dict()
        (out_dir / "best_run.json").write_text(json.dumps(best, indent=2), encoding="utf-8")
        report_lines = [
            "# FL Trial Plan Summary",
            "",
            f"- Node count: `{args.num_supernodes}`",
            f"- Trials completed: `{len(summary_df)}`",
            f"- Successful trials: `{len(ok_df)}`",
            f"- Best validation F1-macro: `{best['best_val_f1_macro']:.4f}`",
            f"- Final human-only test F1-macro: `{best['final_test_f1_macro']:.4f}`",
            f"- Validation-test F1 gap: `{best['val_test_gap_f1_macro']:.4f}`",
        ]
        (out_dir / "report.md").write_text("\n".join(report_lines), encoding="utf-8")

    print(f"Saved trial summary to {summary_path}")


if __name__ == "__main__":
    main()
