from __future__ import annotations
import tempfile
import unittest
from pathlib import Path
from carbon_fl_xgboost.evaluation import evaluate_multiclass
from carbon_fl_xgboost.experiment_result import ExperimentResultError, build_experiment_result, reserve_result_directory, save_experiment_result, validate_experiment_result

NOW="2026-09-19T12:00:00Z"
def valid_result(**updates):
    metrics=evaluate_multiclass([0,1,2],[0,1,2])
    args=dict(experiment_id="unit-test",dataset_version="v1",dataset_sha256="a"*64,protocol_version="protocol_v1",configuration_path="configs/run.json",resolved_configuration={"x":1},seed=42,scenario="human_only",model="xgboost",client_count=3,partition="iid",dirichlet_alpha=None,cadt_policy="none",teacher_type=None,hyperparameters={"max_depth":3},split_counts={"train":3,"validation":3,"test":3},class_distributions={name:{"Tier 1":1,"Tier 2":1,"Tier 3":1} for name in ("train","validation","test")},validation_metrics=metrics,final_test_metrics=None,final_test_authorization={"authorized":False,"frozen_configuration_path":None,"authorized_at_utc":None},model_path="models/model.json",preprocessor_path="preprocessing/preprocessor.joblib",started_at_utc=NOW,finished_at_utc=NOW,duration_seconds=1.5,status="completed",error=None)
    args.update(updates); return build_experiment_result(**args)

class ExperimentResultTests(unittest.TestCase):
    def test_complete_result_validates(self): self.assertEqual(validate_experiment_result(valid_result())["status"],"completed")
    def test_missing_field_and_count_mismatch_fail(self):
        result=valid_result(); del result["model"]
        with self.assertRaises(ExperimentResultError): validate_experiment_result(result)
        with self.assertRaises(ExperimentResultError): valid_result(split_counts={"train":4,"validation":3,"test":3})
    def test_dirichlet_alpha_consistency(self):
        valid_result(partition="dirichlet",dirichlet_alpha=0.5)
        with self.assertRaises(ExperimentResultError): valid_result(partition="dirichlet",dirichlet_alpha=None)
        with self.assertRaises(ExperimentResultError): valid_result(partition="iid",dirichlet_alpha=0.5)
    def test_final_test_requires_authorization(self):
        metrics=evaluate_multiclass([0,1,2],[0,1,2])
        with self.assertRaises(ExperimentResultError): valid_result(final_test_metrics=metrics)
        result=valid_result(final_test_metrics=metrics,final_test_authorization={"authorized":True,"frozen_configuration_path":"frozen/config.json","authorized_at_utc":NOW})
        self.assertIsNotNone(result["final_test_metrics"])
    def test_failed_result_requires_error_details(self):
        valid_result(status="failed",error={"type":"RuntimeError","message":"boom","traceback":"..."})
        with self.assertRaises(ExperimentResultError): valid_result(status="failed",error=None)
    def test_completed_result_requires_metrics_and_artifact_paths(self):
        with self.assertRaises(ExperimentResultError): valid_result(validation_metrics=None)
        with self.assertRaises(ExperimentResultError): valid_result(model_path=None)
        with self.assertRaises(ExperimentResultError): valid_result(preprocessor_path=None)
    def test_non_finite_json_fails(self):
        with self.assertRaises(ExperimentResultError): valid_result(hyperparameters={"eta":float("nan")})
    def test_unique_directory_and_no_overwrite(self):
        with tempfile.TemporaryDirectory() as temp:
            project=Path(temp)/"app"; project.mkdir()
            run=reserve_result_directory(project,"unit-test",requested_path=project/"runs"/"one")
            path=save_experiment_result(valid_result(repo_root=Path(temp)),run)
            self.assertTrue(path.is_file())
            with self.assertRaises(FileExistsError): save_experiment_result(valid_result(repo_root=Path(temp)),run)
            with self.assertRaises(FileExistsError): reserve_result_directory(project,"unit-test",requested_path=run)

if __name__=="__main__": unittest.main()
