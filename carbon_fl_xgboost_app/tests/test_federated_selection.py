from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

import numpy as np
import xgboost as xgb
from flwr.common import ArrayRecord, MetricRecord

from carbon_fl_xgboost.development_workflow import validate_frozen_artifact
from carbon_fl_xgboost.federated_selection import (
    FederatedSelectionError, load_federated_selection_config,
    persist_and_freeze_federated_run, select_best_validation_round,
)
from carbon_fl_xgboost.server_app import run_fed_with_early_stopping


class FakeGrid:
    def send_and_receive(self, messages, timeout):
        return []


class FakeStrategy:
    def configure_train(self, server_round, arrays, config, grid):
        self.round = server_round; return []
    def aggregate_train(self, server_round, replies):
        return ArrayRecord([np.array([server_round], dtype=np.uint8)]), None
    def configure_evaluate(self, server_round, arrays, config, grid):
        return []
    def aggregate_evaluate(self, server_round, replies):
        return None


class FederatedSelectionTests(unittest.TestCase):
    def test_configuration_is_validation_only(self):
        config = load_federated_selection_config()
        self.assertEqual(config["selection_metric"], "val_f1_macro")
        self.assertFalse(config["data_policy"]["final_test_access"])
        self.assertFalse(config["data_policy"]["test_metrics_in_selection"])

    def test_pre_minimum_round_peak_is_preserved_and_early_stopping_uses_macro_f1(self):
        scores = {1: (0.50, 0.55), 2: (0.90, 0.80), 3: (0.80, 0.95), 4: (0.70, 0.99), 5: (0.60, 1.00)}
        def evaluate(round_number, arrays):
            if round_number == 0: return None
            f1, accuracy = scores[round_number]
            return MetricRecord({"val_f1_macro": f1, "val_accuracy": accuracy})
        result, best, best_round, stopped = run_fed_with_early_stopping(
            FakeStrategy(), FakeGrid(), ArrayRecord([np.array([], dtype=np.uint8)]), 8,
            evaluate_fn=evaluate, patience=2, min_delta=0.001, min_rounds=4)
        self.assertTrue(stopped)
        self.assertEqual(best_round, 2)
        self.assertEqual(best["0"].numpy().tolist(), [2])
        self.assertEqual(result.arrays["0"].numpy().tolist(), [2])

    def test_validation_ties_use_accuracy_then_earliest_round_and_reject_test_fields(self):
        history = [
            {"round": 1, "val_f1_macro": .8, "val_accuracy": .7},
            {"round": 2, "val_f1_macro": .8, "val_accuracy": .9},
            {"round": 3, "val_f1_macro": .8, "val_accuracy": .9},
        ]
        self.assertEqual(select_best_validation_round(history)["round"], 2)
        with self.assertRaises(Exception):
            select_best_validation_round([{**history[0], "final_test_f1": .99}])

    def test_integration_finishes_and_freezes_without_any_test_file(self):
        rng = np.random.default_rng(4)
        matrix = rng.normal(size=(18, 4)); labels = np.array([0, 1, 2] * 6)
        booster = xgb.train({"objective":"multi:softprob","num_class":3,"max_depth":2,
            "tree_method":"hist","nthread":1,"seed":4}, xgb.DMatrix(matrix, label=labels), 2)
        history = [
            {"round": 1, "val_accuracy": .6, "val_f1_macro": .55, "val_f1_weighted": .57},
            {"round": 2, "val_accuracy": .7, "val_f1_macro": .65, "val_f1_weighted": .66},
        ]
        with tempfile.TemporaryDirectory() as temp:
            repo = Path(temp); run = repo / "run"; run.mkdir()
            self.assertFalse(any("test" in path.name.lower() for path in run.iterdir()))
            outputs = persist_and_freeze_federated_run(
                run_directory=run, best_booster=booster, history=history,
                resolved_run_config={"num-server-rounds": 2, "early-stop-metric": "val_f1_macro"},
                best_round=2, scenario="fully_federated_human_only", repo_root=repo)
            self.assertFalse((run / "global_test.csv").exists())
            self.assertTrue(outputs["history_csv"].is_file())
            selected = json.loads(outputs["selected_configuration"].read_text())
            self.assertEqual(selected["best_round"], 2)
            self.assertFalse(selected["final_test_accessed"])
            frozen = validate_frozen_artifact(outputs["frozen_configuration"], repo_root=repo)
            self.assertEqual(frozen["best_round"], 2)
            with self.assertRaises(FileExistsError):
                persist_and_freeze_federated_run(run_directory=run, best_booster=booster,
                    history=history, resolved_run_config={}, best_round=2,
                    scenario="fully_federated_human_only", repo_root=repo)

    def test_freeze_rejects_model_round_disagreement(self):
        rng = np.random.default_rng(2); dmat = xgb.DMatrix(rng.normal(size=(9, 2)), label=[0,1,2]*3)
        booster = xgb.train({"objective":"multi:softprob","num_class":3,"nthread":1}, dmat, 1)
        with tempfile.TemporaryDirectory() as temp, self.assertRaises(FederatedSelectionError):
            persist_and_freeze_federated_run(run_directory=Path(temp), best_booster=booster,
                history=[{"round":1,"val_f1_macro":.9,"val_accuracy":.8,"val_f1_weighted":.8}],
                resolved_run_config={}, best_round=2, scenario="test", repo_root=Path(temp))

    def test_current_federated_search_has_no_test_metric_or_test_artifact_path(self):
        source = (Path(__file__).resolve().parents[1] / "scripts" / "run_federated_search_v3.py").read_text().lower()
        self.assertNotIn("final_test_metrics", source)
        self.assertNotIn("test_f1_macro", source)
        self.assertIn("human_validation_only", source)
        self.assertIn('"final_test_accessed": false', source)


if __name__ == "__main__": unittest.main()
