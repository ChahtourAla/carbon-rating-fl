"""Run a safe local FL dry-run in an isolated copied workspace.

This helper is meant for Phase 1 local validation before any deployment work.
It avoids overwriting the repo root outputs by copying the minimum project
files into an artifacts subdirectory and running Flower from there.
"""

from __future__ import annotations

import argparse
import shutil
import subprocess
import sys
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path


@dataclass(frozen=True)
class DryRunPreset:
    name: str
    description: str
    partition_type: str
    active_agencies: str
    agency_test_scope: str
    agency_data_mode: str
    agency_nodes_per_agency: int
    num_supernodes: int
    num_server_rounds: int
    local_epochs: int
    rebuild_args: tuple[str, ...]
    extra_run_args: tuple[str, ...]


RECOMMENDED_CADT_LITE = DryRunPreset(
    name="recommended-cadt-lite",
    description="Best historical CADT-lite refinement setup from the analysis report.",
    partition_type="agency",
    active_agencies="calyx,bezero,sylvera,cadt",
    agency_test_scope="all",
    agency_data_mode="default",
    agency_nodes_per_agency=1,
    num_supernodes=4,
    num_server_rounds=50,
    local_epochs=8,
    rebuild_args=(
        "--agency-data-mode",
        "default",
        "--min-domain-score",
        "0.462106497687",
        "--cadt-weight",
        "0.021026871608",
        "--domain-weight-floor",
        "0.666305490114",
        "--max-cadt-rows",
        "5000",
        "--cadt-class-balance",
        "--cadt-participation-rate",
        "0.1",
    ),
    extra_run_args=(
        "--run-config",
        "early-stop-min-rounds=18",
        "--run-config",
        "early-stop-patience=10",
        "--run-config",
        "params.max_depth=8",
        "--run-config",
        "params.min_child_weight=4",
        "--run-config",
        "params.max_delta_step=2",
        "--run-config",
        "params.eta=0.036960145938",
        "--run-config",
        "params.subsample=0.552967060276",
        "--run-config",
        "params.colsample_bytree=0.888871685232",
        "--run-config",
        "params.gamma=0.71305290459",
        "--run-config",
        "params.reg_alpha=0.018553400991",
        "--run-config",
        "params.reg_lambda=2.016814137192",
    ),
)

AGENCY_SPECIFIC_LOCAL = DryRunPreset(
    name="agency-specific-local",
    description="Agency-specific CADT local run using the prepared 3-node setup.",
    partition_type="agency",
    active_agencies="all",
    agency_test_scope="all",
    agency_data_mode="agency-specific-cadt-v1",
    agency_nodes_per_agency=1,
    num_supernodes=3,
    num_server_rounds=30,
    local_epochs=3,
    rebuild_args=(
        "--agency-data-mode",
        "agency-specific-cadt-v1",
        "--agency-nodes-per-agency",
        "1",
    ),
    extra_run_args=(),
)

PRESETS = {
    RECOMMENDED_CADT_LITE.name: RECOMMENDED_CADT_LITE,
    AGENCY_SPECIFIC_LOCAL.name: AGENCY_SPECIFIC_LOCAL,
}

COPY_ITEMS = (
    "carbon_fl_xgboost",
    "data",
    "scripts",
    "pyproject.toml",
)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser()
    parser.add_argument("--preset", choices=sorted(PRESETS), default=AGENCY_SPECIFIC_LOCAL.name)
    parser.add_argument("--out-dir", type=Path, default=None)
    parser.add_argument("--server-rounds", type=int, default=None)
    parser.add_argument("--local-epochs", type=int, default=None)
    parser.add_argument(
        "--smoke",
        action="store_true",
        help="Run a 1-round, 1-local-epoch validation pass instead of the full preset.",
    )
    return parser


def copy_workspace(repo_root: Path, out_dir: Path) -> None:
    if out_dir.exists():
        raise FileExistsError(f"Output directory already exists: {out_dir}")
    out_dir.mkdir(parents=True, exist_ok=False)
    for item in COPY_ITEMS:
        source = repo_root / item
        target = out_dir / item
        if source.is_dir():
            shutil.copytree(source, target)
        else:
            shutil.copy2(source, target)


def run_command(cmd: list[str], cwd: Path, stdout_path: Path, stderr_path: Path) -> None:
    completed = subprocess.run(cmd, cwd=cwd, shell=False, capture_output=True, text=True)
    stdout_path.write_text(completed.stdout or "", encoding="utf-8")
    stderr_path.write_text(completed.stderr or "", encoding="utf-8")
    if completed.returncode != 0:
        raise RuntimeError(
            f"Command failed with exit code {completed.returncode}: {' '.join(cmd)}\n"
            f"See {stdout_path} and {stderr_path}"
        )


def rebuild_data(workdir: Path, preset: DryRunPreset) -> None:
    cmd = [
        sys.executable,
        str(workdir / "scripts" / "make_agency_partitions.py"),
        *preset.rebuild_args,
    ]
    run_command(
        cmd,
        cwd=workdir,
        stdout_path=workdir / "artifact_rebuild_stdout.txt",
        stderr_path=workdir / "artifact_rebuild_stderr.txt",
    )


def run_fl(workdir: Path, preset: DryRunPreset, server_rounds: int, local_epochs: int) -> None:
    cmd = [
        sys.executable,
        str(workdir / "scripts" / "run_fl_cli.py"),
        "--project-root",
        str(workdir),
        "--partition-type",
        preset.partition_type,
        "--active-agencies",
        preset.active_agencies,
        "--agency-test-scope",
        preset.agency_test_scope,
        "--agency-data-mode",
        preset.agency_data_mode,
        "--agency-nodes-per-agency",
        str(preset.agency_nodes_per_agency),
        "--num-supernodes",
        str(preset.num_supernodes),
        "--num-server-rounds",
        str(server_rounds),
        "--local-epochs",
        str(local_epochs),
    ]
    if preset.extra_run_args:
        cmd.append("--")
        cmd.extend(preset.extra_run_args)
    run_command(
        cmd,
        cwd=workdir,
        stdout_path=workdir / "dry_run_stdout.txt",
        stderr_path=workdir / "dry_run_stderr.txt",
    )


def resolve_out_dir(repo_root: Path, preset: DryRunPreset, requested: Path | None) -> Path:
    if requested is not None:
        return requested.resolve()
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    return (repo_root / "artifacts" / "local_dry_runs" / f"{preset.name}_{stamp}").resolve()


def main() -> int:
    args = build_parser().parse_args()
    repo_root = Path(__file__).resolve().parents[1]
    preset = PRESETS[args.preset]
    out_dir = resolve_out_dir(repo_root, preset, args.out_dir)
    server_rounds = 1 if args.smoke else (args.server_rounds or preset.num_server_rounds)
    local_epochs = 1 if args.smoke else (args.local_epochs or preset.local_epochs)

    copy_workspace(repo_root, out_dir)
    rebuild_data(out_dir, preset)
    run_fl(out_dir, preset, server_rounds=server_rounds, local_epochs=local_epochs)

    print(f"Preset: {preset.name}")
    print(f"Description: {preset.description}")
    print(f"Workspace: {out_dir}")
    print(f"Server rounds: {server_rounds}")
    print(f"Local epochs: {local_epochs}")
    print(f"Run summary: {out_dir / 'artifacts' / 'run_summary.json'}")
    print(f"Final test metrics: {out_dir / 'artifacts' / 'final_test_metrics.json'}")
    print(f"Validation history: {out_dir / 'artifacts' / 'metrics_history.csv'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
