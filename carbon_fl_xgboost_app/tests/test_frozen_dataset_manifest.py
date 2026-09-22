from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
import pytest

from carbon_fl_xgboost.frozen_dataset_manifest import (
    FrozenManifestError, FrozenManifestVerificationError,
    build_frozen_manifest, load_spec, verify_frozen_manifest, write_frozen_manifest,
)


def _spec(root: Path) -> Path:
    pd.DataFrame({"a": [1, 2], "b": [3, 4]}).to_csv(root / "input.csv", index=False)
    (root / "output.json").write_text('{"ok": true}\n', encoding="utf-8")
    path = root / "spec.json"
    path.write_text(json.dumps({
        "schema_version": "1.0", "manifest_version": "test_v1",
        "dataset_version": "data_v1", "label_mapping_version": "labels_v1",
        "matching_policy_version": "matching_v1",
        "conflict_resolution_policy_version": "conflicts_v1",
        "artifacts": [
            {"role": "input", "path": "input.csv", "tabular": True},
            {"role": "output", "path": "output.json", "tabular": False},
        ], "output_root": "manifests",
    }), encoding="utf-8")
    return path


def test_build_write_and_verify(tmp_path: Path) -> None:
    manifest = build_frozen_manifest(tmp_path, _spec(tmp_path))
    table = manifest["artifacts"][0]
    assert (table["row_count"], table["column_count"]) == (2, 2)
    assert manifest["artifacts"][1]["row_count"] is None
    json_path, _ = write_frozen_manifest(manifest, tmp_path / "manifest")
    verify_frozen_manifest(tmp_path, json_path)


def test_changed_and_missing_files_fail(tmp_path: Path) -> None:
    manifest = build_frozen_manifest(tmp_path, _spec(tmp_path))
    json_path, _ = write_frozen_manifest(manifest, tmp_path / "manifest")
    (tmp_path / "input.csv").write_text("a,b\n9,9\n", encoding="utf-8")
    with pytest.raises(FrozenManifestVerificationError, match="changed"):
        verify_frozen_manifest(tmp_path, json_path)
    (tmp_path / "output.json").unlink()
    with pytest.raises(FrozenManifestVerificationError, match="missing"):
        verify_frozen_manifest(tmp_path, json_path)


def test_malformed_or_duplicate_spec_fails(tmp_path: Path) -> None:
    path = _spec(tmp_path)
    data = json.loads(path.read_text())
    data["artifacts"].append(data["artifacts"][0])
    path.write_text(json.dumps(data), encoding="utf-8")
    with pytest.raises(FrozenManifestError, match="duplicate"):
        load_spec(path)
