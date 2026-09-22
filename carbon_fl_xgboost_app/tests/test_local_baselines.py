from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

from carbon_fl_xgboost.centralized_baselines import DEFAULT_SELECTION_CONFIG, load_baseline_config
from carbon_fl_xgboost.feature_schema import load_feature_schema
from carbon_fl_xgboost.local_baselines import (
    LocalBaselineError,
    build_agency_training_frame,
    build_shared_validation_frame,
    load_local_baseline_config,
    run_local_xgboost_selection,
)
from carbon_fl_xgboost.preprocessing import fit_human_training_preprocessor


def project_frame(groups: list[str]) -> pd.DataFrame:
    schema = load_feature_schema()
    rows = len(groups)
    data = {name: np.arange(rows, dtype=float) for name in schema["included_numeric"]}
    data.update({name: ["A", "B", "C"][:rows] for name in schema["included_categorical"]})
    data["project_group_id"] = groups
    return pd.DataFrame(data)


class LocalBaselineTests(unittest.TestCase):
    def setUp(self):
        self.projects = project_frame(["g1", "g2", "g3"])
        self.registry = pd.DataFrame({
            "split_seed": [42, 42, 42], "project_group_id": ["g1", "g2", "g3"],
            "split": ["train", "validation", "test"],
            "resolved_target_tier": [1, 2, 3],
        })

    def test_config_enforces_three_human_only_agencies_and_no_test_access(self):
        config = load_local_baseline_config()
        self.assertEqual(config["agencies"], ["calyx", "bezero", "sylvera"])
        self.assertFalse(config["data_policy"]["final_test_access_during_selection"])
        self.assertFalse(config["data_policy"]["preprocessor_refit"])

    def test_multi_agency_group_is_once_per_local_model_and_group_split_isolation_holds(self):
        ratings = pd.DataFrame({
            "agency": ["calyx", "calyx", "bezero", "sylvera"],
            "match_group_id": ["g1", "g1", "g1", "g2"],
            "target_tier_num": [1, 1, 2, 2],
        })
        calyx, summary = build_agency_training_frame(ratings, self.projects, self.registry, agency="calyx", seed=42)
        bezero, _ = build_agency_training_frame(ratings, self.projects, self.registry, agency="bezero", seed=42)
        self.assertEqual(calyx["project_group_id"].tolist(), ["g1"])
        self.assertEqual(bezero["project_group_id"].tolist(), ["g1"])
        self.assertEqual(summary["same_tier_duplicate_records_collapsed"], 1)
        self.assertEqual(summary["tier_distribution"], {"Tier 1": 1, "Tier 2": 0, "Tier 3": 0})
        self.assertNotIn("g2", set(calyx["project_group_id"]))
        self.assertNotIn("g3", set(calyx["project_group_id"]))

    def test_conflicting_same_agency_training_tiers_fail(self):
        ratings = pd.DataFrame({"agency": ["calyx", "calyx"], "match_group_id": ["g1", "g1"],
            "target_tier_num": [1, 3]})
        with self.assertRaisesRegex(LocalBaselineError, "conflicting tiers"):
            build_agency_training_frame(ratings, self.projects, self.registry, agency="calyx", seed=42)

    def test_conflict_outside_training_does_not_choose_or_enter_training(self):
        ratings = pd.DataFrame({"agency": ["calyx", "calyx", "calyx"],
            "match_group_id": ["g1", "g2", "g2"], "target_tier_num": [1, 1, 3]})
        frame, _ = build_agency_training_frame(ratings, self.projects, self.registry, agency="calyx", seed=42)
        self.assertEqual(frame["project_group_id"].tolist(), ["g1"])

    def test_preserved_rating_for_intentionally_excluded_project_is_not_a_client_row(self):
        ratings = pd.DataFrame({"agency": ["calyx", "calyx"],
            "match_group_id": ["g1", "excluded_unresolved"], "target_tier_num": [1, 3]})
        frame, summary = build_agency_training_frame(
            ratings, self.projects, self.registry, agency="calyx", seed=42)
        self.assertEqual(frame["project_group_id"].tolist(), ["g1"])
        self.assertEqual(summary["audit_rating_records_excluded_with_non_model_ready_projects"], 1)

    def test_approved_project_missing_from_registry_fails(self):
        ratings = pd.DataFrame({"agency": ["calyx"], "match_group_id": ["g1"], "target_tier_num": [1]})
        with self.assertRaisesRegex(LocalBaselineError, "Approved model-ready projects"):
            build_agency_training_frame(ratings, self.projects,
                self.registry.loc[self.registry["project_group_id"].ne("g3")], agency="calyx", seed=42)

    def test_shared_validation_uses_resolved_target_and_never_test(self):
        frame = build_shared_validation_frame(self.projects, self.registry, seed=42)
        self.assertEqual(frame["project_group_id"].tolist(), ["g2"])
        self.assertEqual(frame["y_encoded"].tolist(), [1])
        self.assertEqual(set(frame["split"]), {"validation"})
        self.assertTrue(frame["has_cadt_predicted"].eq(0).all())

    def test_local_xgboost_selection_saves_stats_and_freezes_without_test_metrics(self):
        schema = load_feature_schema(); rows = 12
        data = {name: np.arange(rows, dtype=float) for name in schema["included_numeric"]}
        data.update({name: ["A", "B", "C"] * 4 for name in schema["included_categorical"]})
        data.update({"y_encoded": [0, 1, 2] * 4, "has_human_rating": 1,
            "has_cadt_predicted": 0, "source_group": "human", "split": "train"})
        train = pd.DataFrame(data)
        validation = train.copy(); validation["split"] = "validation"
        preprocessor = fit_human_training_preprocessor(train, split_role="human_training")
        config = json.loads(json.dumps(load_baseline_config(DEFAULT_SELECTION_CONFIG)))
        config["selection"]["trial_budget_per_model"] = 1
        for model in config["models"]:
            config["models"][model] = config["models"][model][:1]
        config["models"]["xgboost"][0].update({"n_estimators": 2, "max_depth": 2})
        distributions = {name: {"Tier 1": 4, "Tier 2": 4, "Tier 3": 4}
            for name in ("train", "validation", "test")}
        summary = {"agency": "calyx", "seed": 42, "training_examples": 12,
            "source_rating_records": 12, "same_tier_duplicate_records_collapsed": 0,
            "tier_distribution": distributions["train"]}
        with tempfile.TemporaryDirectory() as temp:
            project = Path(temp) / "app"; project.mkdir()
            outputs = run_local_xgboost_selection(agency="calyx", human_training=train,
                human_validation=validation, training_summary=summary,
                fitted_preprocessor=preprocessor, seed=42, project_root=project,
                tuning_directory=project / "runs" / "calyx", dataset_version="synthetic",
                dataset_sha256="a" * 64, protocol_version="protocol_v1",
                configuration_path="configs/local_xgboost_baselines_v1.json",
                split_counts={name: 12 for name in distributions}, class_distributions=distributions,
                preprocessor_path="preprocessing/seed_42/preprocessor.joblib", selection_config=config)
            self.assertTrue(outputs["frozen_configuration"].is_file())
            self.assertTrue(outputs["training_summary"].is_file())
            result = json.loads((project / "runs" / "calyx" / "trial_0001" / "experiment_result.json").read_text())
            self.assertEqual(result["partition"], "local")
            self.assertEqual(result["scenario"], "calyx_local_human_only")
            self.assertIsNone(result["final_test_metrics"])
            with self.assertRaises(FileExistsError):
                run_local_xgboost_selection(agency="calyx", human_training=train,
                    human_validation=validation, training_summary=summary,
                    fitted_preprocessor=preprocessor, seed=42, project_root=project,
                    tuning_directory=project / "runs" / "calyx", dataset_version="synthetic",
                    dataset_sha256="a" * 64, protocol_version="protocol_v1",
                    configuration_path="configs/local_xgboost_baselines_v1.json",
                    split_counts={name: 12 for name in distributions}, class_distributions=distributions,
                    preprocessor_path="preprocessing/seed_42/preprocessor.joblib", selection_config=config)

    def test_selection_module_exposes_no_test_frame_or_loader(self):
        source = (Path(__file__).resolve().parents[1] / "carbon_fl_xgboost" / "local_baselines.py").read_text()
        self.assertNotIn("human_test", source)
        self.assertNotIn("load_global_test", source)


if __name__ == "__main__":
    unittest.main()
