from __future__ import annotations
import unittest
import tempfile
from pathlib import Path
import numpy as np
import pandas as pd
from scipy import sparse
from carbon_fl_xgboost.centralized_baselines import (
    BaselineCandidateResult, BaselineFrameworkError, MissingBaselineDependency,
    adapt_matrix_for_model, available_baseline_dependencies, create_classifier,
    load_baseline_config, persist_validation_baseline, select_validation_only, train_validation_candidate,
)
from carbon_fl_xgboost.evaluation import evaluate_multiclass
from carbon_fl_xgboost.feature_schema import load_feature_schema
from carbon_fl_xgboost.preprocessing import fit_human_training_preprocessor

class CentralizedBaselineTests(unittest.TestCase):
    def setUp(self):
        self.config=load_baseline_config(); schema=load_feature_schema(); rows=12
        data={name:np.arange(rows,dtype=float) for name in schema["included_numeric"]}
        data.update({name:["A","B","C"]*4 for name in schema["included_categorical"]})
        data.update({"y_encoded":[0,1,2]*4,"has_human_rating":1,"has_cadt_predicted":0,"source_group":"human","split":"train"})
        self.train=pd.DataFrame(data); self.validation=self.train.copy(); self.validation["split"]="validation"
        self.preprocessor=fit_human_training_preprocessor(self.train,split_role="human_training")
    def test_smoke_config_is_validation_only_and_complete(self):
        self.assertFalse(self.config["data_policy"]["final_test_access"])
        self.assertEqual(set(self.config["models"]),set(available_baseline_dependencies()))
    def test_installed_model_smoke_uses_common_pipeline_and_metrics(self):
        for model_name in ("logistic_regression","random_forest","xgboost"):
            result=train_validation_candidate(model_name,self.config["models"][model_name][0],human_training=self.train,human_validation=self.validation,fitted_preprocessor=self.preprocessor,seed=42,config=self.config)
            self.assertEqual(result.validation_metrics["label_order"],["Tier 1","Tier 2","Tier 3"])
            self.assertEqual(result.validation_metrics["sample_count"],len(self.validation))
    def test_validation_cadt_is_rejected(self):
        bad=self.validation.copy(); bad.loc[0,"has_cadt_predicted"]=1
        with self.assertRaises(BaselineFrameworkError): train_validation_candidate("logistic_regression",self.config["models"]["logistic_regression"][0],human_training=self.train,human_validation=bad,fitted_preprocessor=self.preprocessor,seed=42,config=self.config)
    def test_smoke_row_limits_prevent_accidental_full_run(self):
        limited={**self.config,"data_policy":{**self.config["data_policy"],"max_train_rows":5}}
        with self.assertRaises(BaselineFrameworkError): train_validation_candidate("logistic_regression",self.config["models"]["logistic_regression"][0],human_training=self.train,human_validation=self.validation,fitted_preprocessor=self.preprocessor,seed=42,config=limited)
    def test_sparse_dense_guard(self):
        matrix=sparse.csr_matrix(np.ones((3,4)))
        self.assertTrue(sparse.issparse(adapt_matrix_for_model(matrix,"xgboost",self.config)))
        dense=adapt_matrix_for_model(matrix,"catboost",self.config); self.assertEqual(dense.dtype,np.float32)
        limited={**self.config,"matrix_policy":{**self.config["matrix_policy"],"max_dense_elements":5}}
        with self.assertRaises(BaselineFrameworkError): adapt_matrix_for_model(matrix,"catboost",limited)
    def test_validation_selection_is_macro_f1_then_accuracy_then_id(self):
        def candidate(cid,pred): return BaselineCandidateResult("x",cid,{},object(),evaluate_multiclass([0,1,2],pred),0.0)
        selected=select_validation_only([candidate("b",[0,1,0]),candidate("a",[0,1,0]),candidate("worse",[0,0,0])])
        self.assertEqual(selected.candidate_id,"a")
    def test_optional_dependencies_fail_clearly_when_absent(self):
        deps=available_baseline_dependencies()
        for name in ("lightgbm","catboost"):
            if not deps[name]:
                with self.assertRaises(MissingBaselineDependency): create_classifier(name,self.config["models"][name][0],42)
    def test_three_built_in_factories(self):
        for name in ("logistic_regression","random_forest","xgboost"):
            self.assertIsNotNone(create_classifier(name,self.config["models"][name][0],42))
    def test_validation_run_uses_common_result_schema(self):
        selected=train_validation_candidate("logistic_regression",self.config["models"]["logistic_regression"][0],human_training=self.train,human_validation=self.validation,fitted_preprocessor=self.preprocessor,seed=42,config=self.config)
        distributions={name:{"Tier 1":4,"Tier 2":4,"Tier 3":4} for name in ("train","validation","test")}
        with tempfile.TemporaryDirectory() as temp:
            project=Path(temp)/"app"; project.mkdir()
            path=persist_validation_baseline(selected,project_root=project,requested_run_directory=project/"runs"/"smoke",dataset_version="synthetic",dataset_sha256="a"*64,protocol_version="protocol_v1",configuration_path="configs/centralized_baselines_smoke_v1.json",resolved_configuration=self.config,seed=42,split_counts={name:12 for name in distributions},class_distributions=distributions,preprocessor_path="preprocessing/seed_42/preprocessor.joblib",started_at_utc="2026-09-19T12:00:00Z",finished_at_utc="2026-09-19T12:00:01Z")
            self.assertEqual(path.name,"experiment_result.json")
            self.assertTrue((path.parent/"model.joblib").is_file())

if __name__=="__main__": unittest.main()
