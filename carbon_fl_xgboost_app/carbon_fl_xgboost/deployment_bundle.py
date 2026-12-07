"""Checks for portable, isolated client bundles in deployment mode."""
from __future__ import annotations

import hashlib
from pathlib import Path


def verified_preprocessor(snapshot: dict, local_path: str | Path | None = None) -> Path:
    path = Path(local_path or snapshot["preprocessor_path"])
    expected = snapshot.get("preprocessor_sha256")
    if not isinstance(expected, str) or len(expected) != 64:
        raise ValueError("Bundle lacks a valid preprocessor SHA-256")
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    if digest != expected:
        raise ValueError("Preprocessor SHA-256 does not match bundle snapshot")
    return path


def assert_isolated_client(bundle: Path, partition: int, agency: str) -> None:
    expected = {0: "calyx", 1: "bezero", 2: "sylvera"}
    if expected.get(partition) != agency:
        raise ValueError("Partition and agency do not match the fixed client mapping")
    client_dir = bundle / "clients"
    if client_dir.is_symlink() or not client_dir.is_dir():
        raise ValueError("Client directory is missing or is a symlink")
    entries = list(client_dir.iterdir())
    expected_name = f"{partition}_{agency}_train.csv"
    if len(entries) != 1 or entries[0].name != expected_name or entries[0].is_symlink() or not entries[0].is_file():
        raise ValueError("An isolated client bundle must contain only its own training file")
