from __future__ import annotations
import json
import tempfile
import unittest
from pathlib import Path
import numpy as np
import pandas as pd
from carbon_fl_xgboost.centralized_baselines import (
    DEFAULT_SELECTION_CONFIG, BaselineFrameworkError, load_baseline_config, run_validation_model_search,
)
from carbon_fl_xgboost.development_workflow import validate_frozen_artifact
from carbon_fl_xgboost.feature_schema import load_feature_schema
from carbon_fl_xgboost.preprocessing import fit_human_training_preprocessor

class CentralizedModelSelectionTests(unittest.TestCase):
    def setUp(self):
        schema=load_feature_schema(); rows=12
        data={name:np.arange(rows,dtype=float) for name in schema["included_numeric"]}
        data.update({name:["A","B","C"]*4 for name in schema["included_categorical"]})
        data.update({"y_encoded":[0,1,2]*4,"has_human_rating":1,"has_cadt_predicted":0,"source_group":"human","split":"train"})
        self.train=pd.DataFrame(data); self.validation=self.train.copy(); self.validation["split"]="validation"
        self.preprocessor=fit_human_training_preprocessor(self.train,split_role="human_training")
    def test_explicit_search_budgets_are_equal_and_unique(self):
        config=load_baseline_config(DEFAULT_SELECTION_CONFIG); budget=config["selection"]["trial_budget_per_model"]
        self.assertEqual(budget,4)
        for candidates in config["models"].values():
            self.assertEqual(len(candidates),budget)
            self.assertEqual(len({item["candidate_id"] for item in candidates}),budget)
        self.assertFalse(config["data_policy"]["final_test_access"])
    def test_fast_two_trial_integration_saves_selects_and_freezes(self):
        config=json.loads(json.dumps(load_baseline_config(DEFAULT_SELECTION_CONFIG)))
        config["selection"]["trial_budget_per_model"]=2
        for name in config["models"]: config["models"][name]=config["models"][name][:2]
        config["models"]["logistic_regression"][0].update({"max_iter":100})
        config["models"]["logistic_regression"][1].update({"solver":"not-a-solver","max_iter":100})
        distributions={name:{"Tier 1":4,"Tier 2":4,"Tier 3":4} for name in ("train","validation","test")}
        with tempfile.TemporaryDirectory() as temp:
            project=Path(temp)/"app"; project.mkdir(); tuning=project/"runs"/"selection"
            outputs=run_validation_model_search("logistic_regression",human_training=self.train,
                human_validation=self.validation,fitted_preprocessor=self.preprocessor,seed=42,config=config,
                project_root=project,tuning_directory=tuning,dataset_version="synthetic",dataset_sha256="a"*64,
                protocol_version="protocol_v1",configuration_path="configs/test_selection.json",
                split_counts={name:12 for name in distributions},class_distributions=distributions,
                preprocessor_path="preprocessing/seed_42/preprocessor.joblib")
            summary=pd.read_csv(outputs["summary"])
            self.assertEqual(len(summary),2); self.assertEqual(set(summary["status"]),{"ok","failed"})
            self.assertFalse(any("test" in column.lower() for column in summary.columns))
            for trial_id in (1,2): self.assertTrue((tuning/f"trial_{trial_id:04d}"/"experiment_result.json").is_file())
            selected=json.loads(outputs["selected_configuration"].read_text(encoding="utf-8"))
            self.assertEqual(selected["candidate_id"],"lr_01")
            self.assertNotIn("test", json.dumps(selected).lower())
            frozen=validate_frozen_artifact(outputs["frozen_configuration"],repo_root=Path(temp))
            self.assertEqual(frozen["selected_trial_id"],1)
            with self.assertRaises(FileExistsError):
                run_validation_model_search("logistic_regression",human_training=self.train,
                    human_validation=self.validation,fitted_preprocessor=self.preprocessor,seed=42,config=config,
                    project_root=project,tuning_directory=tuning,dataset_version="synthetic",dataset_sha256="a"*64,
                    protocol_version="protocol_v1",configuration_path="configs/test_selection.json",
                    split_counts={name:12 for name in distributions},class_distributions=distributions,
                    preprocessor_path="preprocessing/seed_42/preprocessor.joblib")
    def test_unequal_budget_is_rejected(self):
        config=json.loads(json.dumps(load_baseline_config(DEFAULT_SELECTION_CONFIG)))
        config["models"]["xgboost"]=config["models"]["xgboost"][:-1]
        from carbon_fl_xgboost.centralized_baselines import validate_baseline_config
        with self.assertRaises(BaselineFrameworkError): validate_baseline_config(config)
    def test_selection_module_has_no_final_test_loader(self):
        source=(Path(__file__).resolve().parents[1]/"carbon_fl_xgboost"/"centralized_baselines.py").read_text(encoding="utf-8")
        self.assertNotIn("load_global_test",source)
        self.assertNotIn("_load_standard_test_frame",source)

if __name__=="__main__": unittest.main()
