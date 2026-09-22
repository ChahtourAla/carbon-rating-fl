from __future__ import annotations

import json
import shutil
import tempfile
import unittest
from datetime import datetime
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import xgboost as xgb

from carbon_fl_xgboost.cadt_federated_teacher import (
    FederatedTeacherError, build_cadt_feature_frame, collect_teacher_training_ids, generate_cadt_predictions,
    load_teacher_config, stable_cadt_record_ids, validate_probabilities,
)
from carbon_fl_xgboost.feature_schema import load_feature_schema, select_predictive_features
from carbon_fl_xgboost.federated_selection import persist_and_freeze_federated_run
from carbon_fl_xgboost.preprocessing import fit_human_training_preprocessor
from carbon_fl_xgboost.scenario_a import build_scenario_a_frames, write_scenario_a_bundle


def project_frame(groups: list[str]) -> pd.DataFrame:
    schema=load_feature_schema(); n=len(groups)
    data={name:np.arange(n,dtype=float) for name in schema["included_numeric"]}
    data.update({name:(["A","B","C"]*((n+2)//3))[:n] for name in schema["included_categorical"]})
    data["project_group_id"]=groups
    return pd.DataFrame(data)


def cadt_frame(legacy: list[str]) -> pd.DataFrame:
    return pd.DataFrame({
        "projectId":["p1","p2","p3"],"currentRegistry":["VCS"]*3,
        "originProjectId":["p1","p2","p3"],"registryOfOrigin":["VCS"]*3,
        "country_raw":["Colombia","India","Kenya"],"sector":["Forestry","Energy","Cookstoves"],
        "projectType":["REDD","Solar","Cookstoves"],"projectStatus":["Registered"]*3,
        "validationDate":["2020-01-01","2021-02-03",None],"projectStatusDate":[None,None,"2022-04-05"],
        "methodology":["VM1","AMS1","VM2"],"credits_amount_hint_raw":[10,20,30],
        "model_predicted_tier":legacy,
    })


class FederatedTeacherTests(unittest.TestCase):
    def _artifacts(self, root: Path):
        groups=[f"g{i}" for i in range(1,13)]; projects=project_frame(groups)
        registry=pd.DataFrame({"split_seed":42,"project_group_id":groups,
            "split":["train"]*6+["validation"]*3+["test"]*3,
            "resolved_target_tier":[1,2,3,1,2,3,1,2,3,1,2,3]})
        ratings=pd.DataFrame({"agency":["calyx","calyx","bezero","bezero","sylvera","sylvera","bezero"],
            "match_group_id":["g1","g2","g3","g4","g5","g6","g1"],
            "target_tier_num":[1,2,3,1,2,3,1]})
        clients,validation,manifest=build_scenario_a_frames(ratings,projects,registry,seed=42)
        training=pd.concat(list(clients.values()),ignore_index=True)
        preprocessor=fit_human_training_preprocessor(training,split_role="human_training")
        preproc_path=root/"preprocessor.joblib"; joblib.dump(preprocessor,preproc_path)
        bundle=root/"scenario_bundle"
        write_scenario_a_bundle(clients,validation,manifest,split_registry=registry,seed=42,
            preprocessor_path=preproc_path,output_directory=bundle)
        matrix=preprocessor.transform(select_predictive_features(training))
        booster=xgb.train({"objective":"multi:softprob","num_class":3,"max_depth":2,"tree_method":"hist","nthread":1,"seed":42},
            xgb.DMatrix(matrix,label=training["y_encoded"].to_numpy()),2)
        run=root/"run"; run.mkdir()
        frozen=persist_and_freeze_federated_run(run_directory=run,best_booster=booster,
            history=[{"round":1,"val_accuracy":.5,"val_f1_macro":.5,"val_f1_weighted":.5},
                {"round":2,"val_accuracy":.6,"val_f1_macro":.6,"val_f1_weighted":.6}],
            resolved_run_config={"scenario":"fully_federated_human_only",
                "scenario-a-artifact-root":str(bundle.resolve()),"partition-seed":42,"params.num_class":3},best_round=2,
            scenario="fully_federated_human_only",repo_root=root)["frozen_configuration"]
        return bundle,frozen,preproc_path

    def test_config_requires_federated_human_training_teacher(self):
        config=load_teacher_config()
        self.assertEqual(config["teacher_type"],"scenario_a_federated_global")
        self.assertFalse(config["training_policy"]["validation_training_allowed"])
        self.assertFalse(config["preprocessing_policy"]["refit_allowed"])
        self.assertEqual(len(config["cadt_policy"]["probability_columns"]),3)
        self.assertGreater(config["cadt_policy"]["probability_sum_tolerance"],0)

    def test_predictions_lineage_and_legacy_label_invariance(self):
        with tempfile.TemporaryDirectory() as temp:
            root=Path(temp); bundle,frozen,_=self._artifacts(root)
            raw_first=cadt_frame(["Tier 1","Tier 1","Tier 1"]); untouched=raw_first.copy(deep=True)
            first=generate_cadt_predictions(cadt_raw=raw_first,
                scenario_bundle=bundle,frozen_teacher_artifact=frozen,output_directory=root/"out1",repo_root=root)
            pd.testing.assert_frame_equal(raw_first,untouched)
            second=generate_cadt_predictions(cadt_raw=cadt_frame(["Tier 3","Tier 2","Tier 1"]),
                scenario_bundle=bundle,frozen_teacher_artifact=frozen,output_directory=root/"out2",repo_root=root)
            one=pd.read_csv(first["predictions"]); two=pd.read_csv(second["predictions"])
            probability_columns=[f"pseudo_probability_tier_{i}" for i in (1,2,3)]
            np.testing.assert_allclose(one[probability_columns],two[probability_columns],rtol=0,atol=0)
            self.assertIn("legacy_model_predicted_tier",one)
            self.assertNotIn("model_predicted_tier",build_cadt_feature_frame(cadt_frame(["Tier 1"]*3)).columns)
            self.assertTrue(np.allclose(one[probability_columns].sum(axis=1),1.0))
            self.assertTrue(one["pseudo_label_confidence"].between(0,1).all())
            expected_margin=np.sort(one[probability_columns].to_numpy(),axis=1)[:,-1]-np.sort(one[probability_columns].to_numpy(),axis=1)[:,-2]
            np.testing.assert_allclose(one["pseudo_label_margin"],expected_margin)
            self.assertTrue((one["pseudo_label"]==one["model_predicted_tier"]).all())
            self.assertTrue((one["pseudo_label_teacher_model_sha256"].str.len()==64).all())
            self.assertTrue((one["pseudo_label_preprocessor_sha256"].str.len()==64).all())
            self.assertTrue((one["pseudo_label_split_seed"]==42).all())
            self.assertTrue((one["pseudo_label_protocol_version"]=="federated_carbon_rating_protocol_v1").all())
            timestamps=one["pseudo_label_prediction_timestamp_utc"].unique(); self.assertEqual(len(timestamps),1)
            self.assertIsNotNone(datetime.fromisoformat(timestamps[0].replace("Z","+00:00")).tzinfo)
            lineage=json.loads(first["lineage"].read_text())
            self.assertEqual(lineage["split_seed"],42)
            self.assertEqual(lineage["training_id_count"],7)
            self.assertFalse(lineage["validation_or_test_records_used_for_fitting"])
            self.assertFalse(lineage["preprocessor_refit"])
            self.assertEqual(len(lineage["model_sha256"]),64)
            self.assertEqual(len(lineage["preprocessor_sha256"]),64)
            with self.assertRaises(FileExistsError):
                generate_cadt_predictions(cadt_raw=cadt_frame(["Tier 1"]*3),scenario_bundle=bundle,
                    frozen_teacher_artifact=frozen,output_directory=root/"out1",repo_root=root)

    def test_evaluation_record_in_teacher_clients_fails(self):
        with tempfile.TemporaryDirectory() as temp:
            root=Path(temp); bundle,_,_=self._artifacts(root)
            path=bundle/"clients"/"0_calyx_train.csv"; frame=pd.read_csv(path); frame.loc[0,"split"]="validation"; frame.to_csv(path,index=False)
            with self.assertRaisesRegex((FederatedTeacherError,ValueError),"validation/test|training"):
                collect_teacher_training_ids(bundle)

    def test_changed_preprocessor_hash_fails_before_prediction(self):
        with tempfile.TemporaryDirectory() as temp:
            root=Path(temp); bundle,frozen,preproc=self._artifacts(root)
            preproc.write_bytes(preproc.read_bytes()+b"changed")
            with self.assertRaisesRegex(FederatedTeacherError,"hash changed"):
                generate_cadt_predictions(cadt_raw=cadt_frame(["Tier 1"]*3),scenario_bundle=bundle,
                    frozen_teacher_artifact=frozen,output_directory=root/"out",repo_root=root)

    def test_mismatched_scenario_bundle_fails_lineage_binding(self):
        with tempfile.TemporaryDirectory() as temp:
            root=Path(temp); bundle,frozen,_=self._artifacts(root)
            moved=root/"different_bundle"; shutil.copytree(bundle,moved)
            with self.assertRaisesRegex(FederatedTeacherError,"not trained from"):
                generate_cadt_predictions(cadt_raw=cadt_frame(["Tier 1"]*3),scenario_bundle=moved,
                    frozen_teacher_artifact=frozen,output_directory=root/"out",repo_root=root)

    def test_record_ids_are_unique_and_stable_under_reordering_and_ignore_legacy_labels(self):
        raw=pd.concat([cadt_frame(["Tier 1","Tier 2","Tier 3"]),cadt_frame(["Tier 3","Tier 2","Tier 1"]).iloc[[0]]],ignore_index=True)
        first=stable_cadt_record_ids(raw)
        reordered=raw.sample(frac=1,random_state=44)
        second=stable_cadt_record_ids(reordered)
        self.assertEqual(len(set(first)),len(raw))
        self.assertEqual(set(first),set(second))
        changed=raw.copy(); changed["model_predicted_tier"]="Tier 2"
        self.assertEqual(set(first),set(stable_cadt_record_ids(changed)))

    def test_probability_validation_rejects_nonfinite_bounds_and_bad_sums(self):
        valid=np.array([[.2,.3,.5]])
        np.testing.assert_array_equal(validate_probabilities(valid,row_count=1,tolerance=1e-5),valid)
        invalid=[np.array([[np.nan,.3,.7]]),np.array([[-.1,.4,.7]]),
            np.array([[.1,.2,1.1]]),np.array([[.2,.2,.2]]),np.array([[.5,.5]])]
        for probabilities in invalid:
            with self.subTest(probabilities=probabilities),self.assertRaises(FederatedTeacherError):
                validate_probabilities(probabilities,row_count=1,tolerance=1e-5)


if __name__=="__main__": unittest.main()
