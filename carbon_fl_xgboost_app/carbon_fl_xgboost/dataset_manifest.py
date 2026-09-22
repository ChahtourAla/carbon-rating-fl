"""Generate and verify reproducible manifests for tabular dataset inputs."""

from __future__ import annotations

import csv
import hashlib
import json
import re
import subprocess
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import pandas as pd

REQUIRED_CATALOG_FIELDS = {"dataset_name", "agency_source", "relative_path", "artifact_class", "target_rating_fields", "source_url", "collection_note", "collection_date", "used_by"}
ARTIFACT_CLASSES = {"raw", "intermediate", "generated"}
SHA256_PATTERN = re.compile(r"^[0-9a-f]{64}$")


class ManifestError(ValueError):
    """Raised when a catalog or saved manifest is malformed."""


class VerificationError(RuntimeError):
    """Raised when current inputs do not match a saved manifest."""


def sha256_file(path: Path, chunk_size: int = 1024 * 1024) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(chunk_size), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _validate_relative_path(value: Any, field: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ManifestError(f"{field} must be a non-empty string")
    path = Path(value)
    if path.is_absolute() or ".." in path.parts:
        raise ManifestError(f"{field} must be a safe repository-relative path: {value!r}")
    return path.as_posix()


def validate_catalog_entry(entry: Any) -> dict[str, Any]:
    if not isinstance(entry, dict):
        raise ManifestError("Each dataset catalog entry must be an object")
    missing = REQUIRED_CATALOG_FIELDS - set(entry)
    if missing:
        raise ManifestError(f"Dataset catalog entry is missing fields: {sorted(missing)}")
    if entry["artifact_class"] not in ARTIFACT_CLASSES:
        raise ManifestError(f"Invalid artifact_class: {entry['artifact_class']!r}")
    for field in ("dataset_name", "agency_source", "collection_note"):
        if not isinstance(entry[field], str) or not entry[field].strip():
            raise ManifestError(f"{field} must be a non-empty string")
    result = dict(entry)
    result["relative_path"] = _validate_relative_path(entry["relative_path"], "relative_path")
    for field in ("target_rating_fields", "used_by"):
        if not isinstance(entry[field], list) or not all(isinstance(item, str) and item for item in entry[field]):
            raise ManifestError(f"{field} must be a list of non-empty strings")
    if entry["source_url"] is not None and not isinstance(entry["source_url"], str):
        raise ManifestError("source_url must be a string or null")
    if entry["collection_date"] is not None:
        if not isinstance(entry["collection_date"], str):
            raise ManifestError("collection_date must be an ISO date string or null")
        try:
            datetime.fromisoformat(entry["collection_date"])
        except ValueError as exc:
            raise ManifestError("collection_date must be an ISO date string or null") from exc
    return result


def load_catalog(path: Path) -> dict[str, Any]:
    try:
        catalog = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise ManifestError(f"Cannot read dataset catalog {path}: {exc}") from exc
    if not isinstance(catalog, dict) or not isinstance(catalog.get("datasets"), list):
        raise ManifestError("Catalog must be an object containing a datasets list")
    entries = [validate_catalog_entry(entry) for entry in catalog["datasets"]]
    names = [entry["dataset_name"] for entry in entries]
    paths = [entry["relative_path"] for entry in entries]
    if len(names) != len(set(names)) or len(paths) != len(set(paths)):
        raise ManifestError("Dataset names and relative paths must be unique")
    return {**catalog, "datasets": entries}


def _read_table(path: Path) -> pd.DataFrame:
    suffix = path.suffix.lower()
    if suffix == ".csv":
        return pd.read_csv(path, low_memory=False)
    if suffix in {".xlsx", ".xls"}:
        return pd.read_excel(path)
    if suffix in {".jsonl", ".ndjson"}:
        return pd.read_json(path, lines=True)
    if suffix == ".json":
        return pd.read_json(path)
    raise ManifestError(f"Unsupported tabular input format: {path}")


def inspect_dataset(repo_root: Path, catalog_entry: dict[str, Any]) -> dict[str, Any]:
    entry = validate_catalog_entry(catalog_entry)
    path = repo_root / entry["relative_path"]
    if not path.is_file():
        raise FileNotFoundError(f"Expected dataset input is missing: {entry['relative_path']}")
    frame = _read_table(path)
    columns = []
    for name in frame.columns:
        missing_count = int(frame[name].isna().sum())
        columns.append({"name": str(name), "dtype": str(frame[name].dtype), "missing_count": missing_count, "missing_fraction": missing_count / len(frame) if len(frame) else 0.0})
    missing_targets = sorted(set(entry["target_rating_fields"]) - set(map(str, frame.columns)))
    if missing_targets:
        raise ManifestError(f"{entry['relative_path']} lacks declared rating fields: {missing_targets}")
    stat = path.stat()
    return {**entry, "file_size_bytes": stat.st_size, "sha256": sha256_file(path), "modification_time_utc": datetime.fromtimestamp(stat.st_mtime, timezone.utc).isoformat(), "row_count": len(frame), "column_count": len(frame.columns), "column_names": [str(name) for name in frame.columns], "columns": columns, "missingness_summary": {column["name"]: column["missing_fraction"] for column in columns}}


def _git_commit(repo_root: Path) -> str | None:
    try:
        result = subprocess.run(["git", "rev-parse", "HEAD"], cwd=repo_root, check=True, capture_output=True, text=True)
    except (OSError, subprocess.CalledProcessError):
        return None
    return result.stdout.strip() or None


def build_manifest(repo_root: Path, catalog_path: Path) -> dict[str, Any]:
    catalog = load_catalog(catalog_path)
    return {"manifest_schema_version": "1", "catalog_version": str(catalog.get("catalog_version", "unknown")), "generated_at_utc": datetime.now(timezone.utc).isoformat(), "git_commit": _git_commit(repo_root), "catalog_path": catalog_path.resolve().relative_to(repo_root.resolve()).as_posix(), "datasets": [inspect_dataset(repo_root, entry) for entry in catalog["datasets"]]}


def _csv_row(entry: dict[str, Any]) -> dict[str, Any]:
    fields = ["dataset_name", "agency_source", "relative_path", "artifact_class", "file_size_bytes", "sha256", "modification_time_utc", "row_count", "column_count", "source_url", "collection_note", "collection_date"]
    row = {field: entry.get(field) for field in fields}
    for field in ("target_rating_fields", "used_by", "column_names", "columns", "missingness_summary"):
        row[field] = json.dumps(entry.get(field), ensure_ascii=False, sort_keys=True)
    return row


def write_manifest(manifest: dict[str, Any], output_dir: Path) -> tuple[Path, Path]:
    if output_dir.exists():
        raise FileExistsError(f"Refusing to overwrite existing manifest directory: {output_dir}")
    output_dir.mkdir(parents=True, exist_ok=False)
    json_path, csv_path = output_dir / "manifest.json", output_dir / "manifest.csv"
    json_path.write_text(json.dumps(manifest, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    rows = [_csv_row(entry) for entry in manifest["datasets"]]
    with csv_path.open("x", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]) if rows else [])
        writer.writeheader()
        writer.writerows(rows)
    return json_path, csv_path


def load_saved_manifest(path: Path) -> dict[str, Any]:
    try:
        manifest = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise ManifestError(f"Cannot read saved manifest {path}: {exc}") from exc
    if not isinstance(manifest, dict) or not isinstance(manifest.get("datasets"), list):
        raise ManifestError("Saved manifest must contain a datasets list")
    for entry in manifest["datasets"]:
        validated = validate_catalog_entry(entry)
        for field in ("file_size_bytes", "row_count", "column_count"):
            if not isinstance(entry.get(field), int) or entry[field] < 0:
                raise ManifestError(f"Invalid {field} in saved manifest entry {validated['dataset_name']}")
        if not isinstance(entry.get("sha256"), str) or not SHA256_PATTERN.fullmatch(entry["sha256"]):
            raise ManifestError(f"Invalid sha256 in saved manifest entry {validated['dataset_name']}")
        if not isinstance(entry.get("column_names"), list) or not isinstance(entry.get("columns"), list):
            raise ManifestError(f"Invalid column metadata in saved manifest entry {validated['dataset_name']}")
    return manifest


def verify_manifest(repo_root: Path, manifest_path: Path) -> None:
    manifest = load_saved_manifest(manifest_path)
    differences: list[str] = []
    for saved in manifest["datasets"]:
        try:
            current = inspect_dataset(repo_root, saved)
        except (FileNotFoundError, ManifestError) as exc:
            differences.append(str(exc))
            continue
        for field in ("file_size_bytes", "sha256", "row_count", "column_count", "column_names", "columns"):
            if current[field] != saved[field]:
                differences.append(f"{saved['relative_path']}: {field} changed")
    if differences:
        raise VerificationError("Dataset manifest verification failed:\n- " + "\n- ".join(differences))
