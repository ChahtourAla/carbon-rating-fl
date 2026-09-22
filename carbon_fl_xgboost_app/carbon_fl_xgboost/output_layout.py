"""Safe, versioned output locations for experiment artifacts."""

from __future__ import annotations

import json
import os
import re
import subprocess
import uuid
from datetime import datetime, timezone
from pathlib import Path

RUN_DIR_ENV = "CARBON_FL_RUN_DIR"
DEFAULT_RUNS_RELATIVE = Path("artifacts") / "runs"


def safe_experiment_id(value: str | None) -> str:
    """Return a short filesystem-safe experiment identifier."""
    normalized = re.sub(r"[^a-z0-9]+", "-", str(value or "run").strip().lower()).strip("-")
    return (normalized or "run")[:80]


def git_provenance(repo_root: Path) -> dict[str, object]:
    """Read Git provenance without mutating the repository."""
    try:
        commit = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            cwd=repo_root,
            check=True,
            capture_output=True,
            text=True,
        ).stdout.strip()
        status = subprocess.run(
            ["git", "status", "--porcelain"],
            cwd=repo_root,
            check=True,
            capture_output=True,
            text=True,
        ).stdout
        return {"git_commit": commit, "git_dirty": bool(status.strip())}
    except (OSError, subprocess.CalledProcessError):
        return {"git_commit": None, "git_dirty": None}


def _require_empty_directory(path: Path) -> None:
    if path.exists() and (not path.is_dir() or any(path.iterdir())):
        raise FileExistsError(f"Refusing to reuse non-empty run directory: {path}")
    path.mkdir(parents=True, exist_ok=True)


def reserve_run_directory(
    project_root: Path,
    experiment_id: str | None = None,
    *,
    requested_path: Path | None = None,
    repo_root: Path | None = None,
    now: datetime | None = None,
    unique_suffix: str | None = None,
) -> Path:
    """Reserve an empty run directory and write immutable provenance metadata."""
    project_root = project_root.resolve()
    repo_root = (repo_root or project_root.parent).resolve()
    created = (now or datetime.now(timezone.utc)).astimezone(timezone.utc)
    provenance = git_provenance(repo_root)
    commit = str(provenance["git_commit"] or "no-git")
    short_commit = commit[:12]
    experiment = safe_experiment_id(experiment_id)
    suffix = safe_experiment_id(unique_suffix or uuid.uuid4().hex[:8])

    if requested_path is None:
        run_name = f"{created:%Y%m%dT%H%M%SZ}__{experiment}__{short_commit}__{suffix}"
        run_dir = project_root / DEFAULT_RUNS_RELATIVE / run_name
    else:
        run_dir = requested_path.resolve()

    _require_empty_directory(run_dir)
    payload = {
        "schema_version": 1,
        "experiment_id": experiment,
        "created_at_utc": created.isoformat().replace("+00:00", "Z"),
        "run_directory": str(run_dir),
        **provenance,
    }
    provenance_path = run_dir / "provenance.json"
    with provenance_path.open("x", encoding="utf-8") as handle:
        json.dump(payload, handle, indent=2, sort_keys=True)
        handle.write("\n")
    return run_dir


def configured_run_directory(project_root: Path, experiment_id: str | None = None) -> Path:
    """Use an assigned run directory or reserve a new versioned directory."""
    configured = os.environ.get(RUN_DIR_ENV)
    if configured:
        run_dir = Path(configured).resolve()
        if not (run_dir / "provenance.json").is_file():
            raise FileNotFoundError(
                f"{RUN_DIR_ENV} must point to a directory reserved by reserve_run_directory: {run_dir}"
            )
        return run_dir
    return reserve_run_directory(project_root, experiment_id=experiment_id)


def require_absent(*paths: Path) -> None:
    """Fail before a result file could be overwritten."""
    existing = [str(path) for path in paths if path.exists()]
    if existing:
        raise FileExistsError(f"Refusing to overwrite existing result files: {existing}")
