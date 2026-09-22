from __future__ import annotations
import unittest
import pandas as pd
from carbon_fl_xgboost.feature_schema import FeatureSchemaError, included_features, load_feature_schema, select_predictive_features, validate_dataset_columns

class FeatureSchemaTests(unittest.TestCase):
    def setUp(self): self.schema=load_feature_schema()
    def test_primary_features_are_leakage_safe(self):
        forbidden={"final_source_agencies","num_agencies","num_ratings","num_agencies_missing","num_ratings_missing","ratings_per_agency"}
        self.assertFalse(forbidden & set(included_features(self.schema)))
    def test_exact_positive_selection(self):
        data={name:[1] for name in self.schema["included_numeric"]}; data.update({name:["x"] for name in self.schema["included_categorical"]}); data["project_group_id"]=["g1"]
        self.assertEqual(list(select_predictive_features(pd.DataFrame(data),self.schema).columns),included_features(self.schema))
    def test_missing_required_feature_fails(self):
        with self.assertRaises(FeatureSchemaError): select_predictive_features(pd.DataFrame({"country":["CA"]}),self.schema)
    def test_unknown_dataset_column_is_reported(self):
        report=validate_dataset_columns(pd.DataFrame({"mystery":[1]}),"x",self.schema); self.assertEqual(report["unknown_columns"],["mystery"]); self.assertFalse(report["compatible"])
    def test_raw_stage_allows_only_configured_derived_features_to_be_absent(self):
        raw=[name for name in included_features(self.schema) if name not in self.schema["derived_features"]]
        report=validate_dataset_columns(pd.DataFrame({name:[0] for name in raw}),"raw",self.schema,"pre_feature_engineering")
        self.assertTrue(report["compatible"]); self.assertEqual(report["blocking_missing_features"],[])
    def test_roles_are_mutually_exclusive(self):
        values=[name for role in ["included_numeric","included_categorical","audit_only","target","identifier","source_provenance","evaluation_control","excluded_missingness","excluded_leakage","excluded_other"] for name in self.schema[role]]
        self.assertEqual(len(values),len(set(values)))
if __name__=="__main__": unittest.main()
