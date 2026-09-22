from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import pandas as pd

from carbon_fl_xgboost.development_workflow import (
    REPO_ROOT,
    WorkflowGateError,
    freeze_configuration,
    select_validation_only_trial,
    validate_frozen_artifact,
)
from carbon_fl_xgboost import task


class DevelopmentWorkflowTests(unittest.TestCase):
    def test_validation_only_selection_and_deterministic_tie_break(self) -> None:
        summary = pd.DataFrame([
            {"trial_id": 2, "status": "ok", "best_val_f1_macro": 0.8, "best_val_accuracy": 0.7},
            {"trial_id": 1, "status": "ok", "best_val_f1_macro": 0.8, "best_val_accuracy": 0.7},
            {"trial_id": 3, "status": "ok", "best_val_f1_macro": 0.7, "best_val_accuracy": 0.9},
        ])
        self.assertEqual(int(select_validation_only_trial(summary)["trial_id"]), 1)

    def test_tuning_summary_rejects_any_test_metric(self) -> None:
        summary = pd.DataFrame([{"trial_id": 1, "status": "ok", "best_val_f1_macro": 0.8, "best_val_accuracy": 0.7, "final_test_f1_macro": 0.9}])
        with self.assertRaises(WorkflowGateError):
            select_validation_only_trial(summary)

    def test_test_loader_cannot_reach_reader_without_frozen_artifact(self) -> None:
        with patch.object(task, "_load_standard_test_frame", side_effect=AssertionError("test reader reached")) as reader, patch.object(task, "_load_artifacts", side_effect=AssertionError("preprocessor reached")) as artifacts:
            with self.assertRaises(WorkflowGateError):
                task.load_global_test()
            reader.assert_not_called()
            artifacts.assert_not_called()

    def test_freeze_artifact_uses_validation_and_detects_model_changes(self) -> None:
        with tempfile.TemporaryDirectory(dir=REPO_ROOT) as temporary_directory:
            root = Path(temporary_directory)
            tuning = root / "tuning"
            tuning.mkdir()
            pd.DataFrame([
                {"trial_id": 1, "status": "ok", "best_val_f1_macro": 0.7, "best_val_accuracy": 0.8},
                {"trial_id": 2, "status": "ok", "best_val_f1_macro": 0.9, "best_val_accuracy": 0.7},
            ]).to_csv(tuning / "summary.csv", index=False)
            for trial_id in (1, 2):
                trial = tuning / f"trial_{trial_id:04d}"
                trial.mkdir()
                (trial / "candidate_model.json").write_text(f"model-{trial_id}", encoding="utf-8")
                (trial / "trial_config.json").write_text(json.dumps({"workflow_stage": "tune", "run_config": {"partition-type": "iid"}, "federation_config": {}}), encoding="utf-8")
            artifact_path = freeze_configuration(tuning, root / "frozen")
            artifact = validate_frozen_artifact(artifact_path)
            self.assertEqual(artifact["selected_trial_id"], 2)
            self.assertNotIn("final_test", json.dumps(artifact["selected_validation_metrics"]))
            (REPO_ROOT / artifact["model_path"]).write_text("changed", encoding="utf-8")
            with self.assertRaises(WorkflowGateError):
                validate_frozen_artifact(artifact_path)

    def test_tuning_server_has_no_test_loader_dependency(self) -> None:
        source = (REPO_ROOT / "carbon_fl_xgboost_app" / "carbon_fl_xgboost" / "server_app.py").read_text(encoding="utf-8")
        self.assertNotIn("load_global_test", source)
        self.assertNotIn("final_test_metrics.json", source)

    def test_development_reports_do_not_use_test_metrics(self) -> None:
        relative_paths = [
            "scripts/run_experiment_v2.py",
            "scripts/run_federated_search_v3.py",
            "scripts/run_cadt_threshold_candidates_v2.py",
            "scripts/select_cadt_thresholds_v2.py",
            "scripts/generate_paper_reports_v5.py",
        ]
        for relative_path in relative_paths:
            source = (REPO_ROOT / "carbon_fl_xgboost_app" / relative_path).read_text(encoding="utf-8")
            for forbidden in ("final_test_f1_macro", "final_test_accuracy", "val_test_gap_f1_macro"):
                self.assertNotIn(forbidden, source, f"{forbidden} remains in {relative_path}")

    def test_final_report_scripts_require_frozen_configuration(self) -> None:
        for relative_path in ("scripts/evaluate_frozen_final_test.py", "scripts/evaluate_frozen_v2.py"):
            source = (REPO_ROOT / "carbon_fl_xgboost_app" / relative_path).read_text(encoding="utf-8")
            self.assertRegex(source, r'--frozen-(?:config|artifact)')
            self.assertTrue(
                "validate_frozen_artifact" in source or "evaluate_frozen_v2" in source,
                f"{relative_path} does not delegate to a frozen-artifact gate",
            )


if __name__ == "__main__": unittest.main()
