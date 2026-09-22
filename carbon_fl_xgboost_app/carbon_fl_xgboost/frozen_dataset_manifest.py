"""Create and verify a frozen human-dataset manifest."""
from __future__ import annotations

import csv
import hashlib
import json
import subprocess
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import pandas as pd


class FrozenManifestError(ValueError):
    pass


class FrozenManifestVerificationError(RuntimeError):
    pass


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _git_state(repo_root: Path) -> dict[str, Any]:
    try:
        git = ["git", "-c", f"safe.directory={repo_root.resolve().as_posix()}"]
        commit = subprocess.run(
            [*git, "rev-parse", "HEAD"], cwd=repo_root, check=True,
            capture_output=True, text=True,
        ).stdout.strip()
        status = subprocess.run(
            [*git, "status", "--porcelain"], cwd=repo_root, check=True,
            capture_output=True, text=True,
        ).stdout
        return {"commit": commit or None, "dirty": bool(status.strip())}
    except (OSError, subprocess.CalledProcessError):
        return {"commit": None, "dirty": None}


def load_spec(path: Path) -> dict[str, Any]:
    try:
        spec = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise FrozenManifestError(f"Cannot read manifest specification: {exc}") from exc
    required = {
        "schema_version", "manifest_version", "dataset_version",
        "label_mapping_version", "matching_policy_version",
        "conflict_resolution_policy_version", "artifacts", "output_root",
    }
    if missing := required - set(spec):
        raise FrozenManifestError(f"Manifest specification lacks: {sorted(missing)}")
    if spec["schema_version"] != "1.0" or not isinstance(spec["artifacts"], list):
        raise FrozenManifestError("Unsupported frozen-manifest specification")
    seen: set[str] = set()
    for item in spec["artifacts"]:
        if set(item) != {"role", "path", "tabular"} or item["role"] not in {"input", "output"}:
            raise FrozenManifestError(f"Malformed artifact declaration: {item!r}")
        relative = Path(item["path"])
        if relative.is_absolute() or ".." in relative.parts or item["path"] in seen:
            raise FrozenManifestError(f"Unsafe or duplicate artifact path: {item['path']!r}")
        if not isinstance(item["tabular"], bool):
            raise FrozenManifestError("tabular must be boolean")
        seen.add(item["path"])
    return spec


def _inspect(repo_root: Path, declaration: dict[str, Any]) -> dict[str, Any]:
    path = repo_root / declaration["path"]
    if not path.is_file():
        raise FileNotFoundError(f"Expected {declaration['role']} is missing: {declaration['path']}")
    row_count: int | None = None
    column_count: int | None = None
    column_names: list[str] | None = None
    if declaration["tabular"]:
        if path.suffix.lower() != ".csv":
            raise FrozenManifestError(f"Only CSV tabular artifacts are supported: {declaration['path']}")
        frame = pd.read_csv(path, low_memory=False)
        row_count, column_count = len(frame), len(frame.columns)
        column_names = [str(value) for value in frame.columns]
    return {
        **declaration,
        "sha256": sha256_file(path),
        "size_bytes": path.stat().st_size,
        "row_count": row_count,
        "column_count": column_count,
        "column_names": column_names,
    }


def build_frozen_manifest(repo_root: Path, spec_path: Path) -> dict[str, Any]:
    spec = load_spec(spec_path)
    artifacts = [_inspect(repo_root, item) for item in spec["artifacts"]]
    return {
        "manifest_schema_version": "1.0",
        "manifest_version": spec["manifest_version"],
        "dataset_version": spec["dataset_version"],
        "label_mapping_version": spec["label_mapping_version"],
        "matching_policy_version": spec["matching_policy_version"],
        "conflict_resolution_policy_version": spec["conflict_resolution_policy_version"],
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "git": _git_state(repo_root),
        "specification_path": spec_path.resolve().relative_to(repo_root.resolve()).as_posix(),
        "artifacts": artifacts,
    }


def write_frozen_manifest(manifest: dict[str, Any], output_dir: Path) -> tuple[Path, Path]:
    if output_dir.exists():
        raise FileExistsError(f"Refusing to overwrite manifest directory: {output_dir}")
    output_dir.mkdir(parents=True, exist_ok=False)
    json_path, csv_path = output_dir / "manifest.json", output_dir / "manifest.csv"
    json_path.write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    fields = ["role", "path", "tabular", "sha256", "size_bytes", "row_count", "column_count", "column_names"]
    with csv_path.open("x", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields, lineterminator="\n")
        writer.writeheader()
        for artifact in manifest["artifacts"]:
            row = {field: artifact.get(field) for field in fields}
            row["column_names"] = json.dumps(row["column_names"], ensure_ascii=False)
            writer.writerow(row)
    return json_path, csv_path


def verify_frozen_manifest(repo_root: Path, manifest_path: Path) -> None:
    try:
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise FrozenManifestError(f"Cannot read frozen manifest: {exc}") from exc
    required = {
        "manifest_schema_version", "manifest_version", "dataset_version",
        "label_mapping_version", "matching_policy_version",
        "conflict_resolution_policy_version", "created_at_utc", "git", "artifacts",
    }
    if missing := required - set(manifest):
        raise FrozenManifestError(f"Saved manifest lacks: {sorted(missing)}")
    if not isinstance(manifest["artifacts"], list) or not manifest["artifacts"]:
        raise FrozenManifestError("Saved manifest has no artifacts")
    differences: list[str] = []
    for saved in manifest["artifacts"]:
        try:
            current = _inspect(repo_root, {key: saved[key] for key in ("role", "path", "tabular")})
        except (FileNotFoundError, FrozenManifestError) as exc:
            differences.append(str(exc))
            continue
        for field in ("sha256", "size_bytes", "row_count", "column_count", "column_names"):
            if current[field] != saved.get(field):
                differences.append(f"{saved['path']}: {field} changed")
    if differences:
        raise FrozenManifestVerificationError(
            "Frozen dataset manifest verification failed:\n- " + "\n- ".join(differences)
        )
