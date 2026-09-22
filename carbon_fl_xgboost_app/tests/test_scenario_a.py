from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from carbon_fl_xgboost.feature_schema import load_feature_schema
from carbon_fl_xgboost.preprocessing import fit_human_training_preprocessor
from carbon_fl_xgboost.scenario_a import (
    ScenarioAError, assert_human_only, build_scenario_a_frames,
    evaluate_scenario_a_booster, load_scenario_a_config,
    load_scenario_a_data, write_scenario_a_bundle,
)


def projects(groups: list[str]) -> pd.DataFrame:
    schema = load_feature_schema(); n = len(groups)
    data = {name: np.arange(n, dtype=float) for name in schema["included_numeric"]}
    data.update({name: ["A", "B", "C"] * (n // 3) for name in schema["included_categorical"]})
    data["project_group_id"] = groups
    return pd.DataFrame(data)


class ScenarioATests(unittest.TestCase):
    def setUp(self):
        self.groups = [f"g{i}" for i in range(1, 13)]
        self.projects = projects(self.groups)
        splits = ["train"] * 6 + ["validation"] * 3 + ["test"] * 3
        tiers = [1, 2, 3, 1, 2, 3, 1, 2, 3, 1, 2, 3]
        self.registry = pd.DataFrame({"split_seed": 42, "project_group_id": self.groups,
            "split": splits, "resolved_target_tier": tiers})
        self.ratings = pd.DataFrame({
            "agency": ["calyx", "calyx", "bezero", "bezero", "sylvera", "sylvera", "bezero"],
            "match_group_id": ["g1", "g2", "g3", "g4", "g5", "g6", "g1"],
            "target_tier_num": [1, 2, 3, 1, 2, 3, 1],
        })

    def test_configuration_is_exactly_three_human_clients(self):
        config = load_scenario_a_config()
        self.assertEqual([(x["partition_id"], x["agency"]) for x in config["clients"]],
            [(0, "calyx"), (1, "bezero"), (2, "sylvera")])
        self.assertFalse(config["training_policy"]["cadt_allowed"])

    def test_partitions_are_deterministic_human_only_and_record_counts(self):
        first = build_scenario_a_frames(self.ratings, self.projects, self.registry, seed=42)
        second = build_scenario_a_frames(self.ratings.sample(frac=1, random_state=9), self.projects,
            self.registry.sample(frac=1, random_state=8), seed=42)
        clients, validation, manifest = first
        for partition_id in range(3):
            self.assertEqual(clients[partition_id]["project_group_id"].tolist(),
                second[0][partition_id]["project_group_id"].tolist())
            self.assertTrue(clients[partition_id]["has_cadt_predicted"].eq(0).all())
            self.assertEqual(set(clients[partition_id]["split"]), {"train"})
        self.assertEqual(manifest["sample_count"].tolist(), [2, 3, 2])
        self.assertEqual(set(validation["project_group_id"]), {"g7", "g8", "g9"})
        self.assertTrue(set().union(*(set(f["project_group_id"]) for f in clients.values())).isdisjoint({"g7","g8","g9","g10","g11","g12"}))

    def test_cadt_and_pseudo_rows_fail_loudly(self):
        frame = pd.DataFrame({"has_human_rating": [0], "has_cadt_predicted": [1], "source_group": ["cadt"]})
        with self.assertRaises(ScenarioAError): assert_human_only(frame, role="client:calyx")
        frame = pd.DataFrame({"has_human_rating": [1], "has_cadt_predicted": [0], "label_source_type": ["pseudo_label"]})
        with self.assertRaises(ScenarioAError): assert_human_only(frame, role="validation")

    def test_bundle_is_non_overwriting_has_no_test_rows_and_loads_common_validation(self):
        clients, validation, manifest = build_scenario_a_frames(self.ratings, self.projects, self.registry, seed=42)
        global_train = pd.concat(list(clients.values()), ignore_index=True)
        preprocessor = fit_human_training_preprocessor(global_train, split_role="human_training")
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp); preproc_path = root / "preprocessor.joblib"; joblib.dump(preprocessor, preproc_path)
            bundle = root / "scenario_a_v1"
            paths = write_scenario_a_bundle(clients, validation, manifest, split_registry=self.registry,
                seed=42, preprocessor_path=preproc_path, output_directory=bundle)
            self.assertFalse((bundle / "shared_human_test.csv").exists())
            locked = json.loads(paths["locked_test_reference"].read_text())
            self.assertFalse(locked["loaded_into_scenario_a_development_bundle"])
            dtrain, dval, ntrain, nval = load_scenario_a_data(bundle, 0)
            self.assertEqual((ntrain, nval), (2, 3))
            self.assertEqual((dtrain.num_row(), dval.num_row()), (2, 3))
            with self.assertRaises(FileExistsError):
                write_scenario_a_bundle(clients, validation, manifest, split_registry=self.registry,
                    seed=42, preprocessor_path=preproc_path, output_directory=bundle)

    def test_common_evaluation_returns_full_metric_contract(self):
        class Booster:
            def predict(self, matrix):
                return np.eye(3)
        import xgboost as xgb
        matrix = xgb.DMatrix(np.eye(3), label=np.array([0, 1, 2]))
        result = evaluate_scenario_a_booster(Booster(), matrix)
        self.assertEqual(result["metrics"]["macro_f1"], 1.0)
        self.assertEqual(result["confusion_matrix"]["matrix"], [[1, 0, 0], [0, 1, 0], [0, 0, 1]])

    def test_flower_scenario_route_has_no_test_loader(self):
        package = Path(__file__).resolve().parents[1] / "carbon_fl_xgboost"
        client_source = (package / "client_app.py").read_text()
        scenario_source = (package / "scenario_a.py").read_text()
        self.assertIn("load_scenario_a_data", client_source)
        self.assertNotIn("load_global_test", scenario_source)
        self.assertNotIn("shared_human_test.csv", scenario_source)


if __name__ == "__main__": unittest.main()
