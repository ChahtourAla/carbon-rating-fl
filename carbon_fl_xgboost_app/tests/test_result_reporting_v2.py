import json
from pathlib import Path
import pytest
from carbon_fl_xgboost.result_reporting_v2 import collect_final_results


def test_collect_final_results_rejects_empty(tmp_path: Path):
    with pytest.raises(ValueError, match="No final"):
        collect_final_results(tmp_path)


def test_collect_final_results_reads_authorized_payload(tmp_path: Path):
    payload = {"schema_version": "final_evaluation_v2", "final_test_authorized": True,
        "experiment_id": "x", "seed": 42, "model_family": "xgboost", "scenario": "centralized",
        "metrics": {"metrics": {"accuracy": .5, "balanced_accuracy": .5,
        "macro_precision": .5, "macro_recall": .5, "macro_f1": .5, "weighted_f1": .5},
        "per_tier": {"Tier 1": {"f1": .4}, "Tier 2": {"f1": .5}, "Tier 3": {"f1": .6}},
        "confusion_matrix": {"matrix": [[1,0,0],[0,1,0],[0,0,1]]}}}
    path = tmp_path / "final_test_result.json"; path.write_text(json.dumps(payload), encoding="utf-8")
    frame, values = collect_final_results(tmp_path)
    assert len(frame) == len(values) == 1
    assert frame.iloc[0]["macro_f1"] == .5
