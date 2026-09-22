from __future__ import annotations

import json

import pytest

from carbon_fl_xgboost.feature_schema import REPO_ROOT
from carbon_fl_xgboost.protocol_stability import build_stability_report, render_markdown


CONFIG = REPO_ROOT / "configs/protocol_stability_report_v2.json"


def test_report_is_evidence_backed_and_stable():
    config = json.loads(CONFIG.read_text(encoding="utf-8"))
    smoke_summary = REPO_ROOT / config["smoke_summary"]
    if not smoke_summary.is_file():
        pytest.skip(
            "Historical validation-smoke evidence was intentionally removed "
            "during the v5-only artifact cleanup."
        )
    report = build_stability_report(REPO_ROOT, CONFIG)
    assert report["approved_dataset"]["version"] == "human_only_project_dataset_v2"
    assert report["test_suite"]["scientific"]["passed"] == 327
    assert report["manifest_verification"]["approved_dataset"]["passed"]
    assert report["stability_gates"]["all_five_splits_pass_integrity"]
    assert report["stability_gates"]["all_leakage_checks_pass"]
    assert report["stability_gates"]["preprocessing_isolation_passes"]
    assert report["stability_gates"]["validation_smoke_passes_without_final_test"]
    assert report["stability_gates"]["required_scientific_decisions_approved"]
    assert report["protocol_status"] == "STABLE"
    assert "Status: STABLE" in render_markdown(report)
