from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

from src.trial_plan import (
    generate_trial_plan_payload,
    required_agency_nodes,
    select_new_export_dir,
    summarize_export_dir,
)


class TrialPlanTests(unittest.TestCase):
    def test_generate_trial_plan_payload_applies_fixed_rounds_and_cadt_controls(self) -> None:
        payload = generate_trial_plan_payload(
            trials=4,
            seed=42,
            partition_type="agency",
            partition_alpha=1.0,
            active_agencies="calyx,bezero,sylvera,cadt",
            agency_test_scope="all",
            agency_data_mode="agency-specific-cadt-v1",
            agency_nodes_per_agency=1,
            fixed_server_rounds=50,
            cadt_lite_search=True,
            cadt_lite_refine_from=None,
        )

        self.assertEqual(payload["meta"]["trials"], 4)
        self.assertTrue(payload["meta"]["cadt_lite_search"])
        self.assertEqual(len(payload["trials"]), 4)
        for index, trial in enumerate(payload["trials"], start=1):
            run_config = trial["run_config"]
            self.assertEqual(trial["trial_id"], index)
            self.assertEqual(run_config["num-server-rounds"], 50)
            self.assertEqual(run_config["partition-type"], "agency")
            self.assertIn("data.max-cadt-rows", run_config)
            self.assertIn("data.cadt-weight", run_config)
            self.assertIn("params.eta", run_config)

    def test_required_agency_nodes_matches_mode(self) -> None:
        self.assertEqual(
            required_agency_nodes(
                {
                    "active-agencies": "all",
                    "agency-data-mode": "default",
                    "agency-nodes-per-agency": 1,
                }
            ),
            4,
        )
        self.assertEqual(
            required_agency_nodes(
                {
                    "active-agencies": "calyx,bezero,sylvera,cadt",
                    "agency-data-mode": "agency-specific-cadt-v1",
                    "agency-nodes-per-agency": 2,
                }
            ),
            6,
        )

    def test_select_new_export_dir_returns_latest_new_directory(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            export_root = Path(tmpdir)
            old_dir = export_root / "20260702_old"
            old_dir.mkdir()
            before = {old_dir.resolve()}

            new_dir = export_root / "20260702_new"
            new_dir.mkdir()

            selected = select_new_export_dir(before, export_root)
            self.assertEqual(selected, new_dir.resolve())

    def test_summarize_export_dir_reads_and_copies_expected_files(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            export_dir = root / "export"
            trial_dir = root / "trial"
            export_dir.mkdir()
            trial_dir.mkdir()

            (export_dir / "metrics_history.csv").write_text(
                "\n".join(
                    [
                        "round,val_accuracy,val_f1_macro,val_f1_weighted,loss_aggregated",
                        "1,0.71,0.68,0.70,0.45",
                        "2,0.75,0.73,0.74,0.39",
                    ]
                ),
                encoding="utf-8",
            )
            (export_dir / "final_test_metrics.json").write_text(
                json.dumps(
                    {
                        "test_accuracy": 0.72,
                        "test_f1_macro": 0.70,
                        "test_f1_weighted": 0.71,
                    }
                ),
                encoding="utf-8",
            )
            (export_dir / "run_summary.json").write_text(
                json.dumps(
                    {
                        "best_round": 2,
                        "best_val_accuracy": 0.75,
                        "best_val_f1_macro": 0.73,
                        "rounds_completed": 2,
                        "stopped_early": False,
                    }
                ),
                encoding="utf-8",
            )
            (export_dir / "rizemind_audit.json").write_text("{}", encoding="utf-8")
            (export_dir / "final_model.json").write_text("{}", encoding="utf-8")

            summary = summarize_export_dir(export_dir, trial_dir)

            self.assertEqual(summary["artifact_dir"], str(export_dir))
            self.assertEqual(summary["best_round"], 2)
            self.assertAlmostEqual(summary["best_val_f1_macro"], 0.73)
            self.assertAlmostEqual(summary["final_test_f1_macro"], 0.70)
            self.assertAlmostEqual(summary["val_test_gap_f1_macro"], 0.03)
            self.assertTrue((trial_dir / "metrics_history.csv").exists())
            self.assertTrue((trial_dir / "final_test_metrics.json").exists())
            self.assertTrue((trial_dir / "run_summary.json").exists())


if __name__ == "__main__":
    unittest.main()
