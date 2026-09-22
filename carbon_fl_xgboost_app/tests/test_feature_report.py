from __future__ import annotations
import json
import tempfile
import unittest
from pathlib import Path
import pandas as pd
from carbon_fl_xgboost.feature_report import FeatureReportError, build_feature_report, write_feature_report
from carbon_fl_xgboost.feature_schema import load_feature_schema

class FeatureReportTests(unittest.TestCase):
    def setUp(self):
        self.schema=load_feature_schema()
        self.frame=pd.DataFrame({"registry_name":["A",None],"project_group_id":["g1","g2"],"final_tier":[1,2]})
    def test_all_original_fields_and_exclusion_reasons_are_reported(self):
        report=build_feature_report(self.frame,dataset_path="x.csv",dataset_source="test")
        rows={row["name"]:row for row in report["fields"]}
        self.assertTrue(set(self.frame.columns)<=set(rows))
        self.assertFalse(rows["project_group_id"]["included"])
        self.assertTrue(rows["project_group_id"]["exclusion_reason"])
    def test_no_artifact_marks_categorical_encoding_pending(self):
        report=build_feature_report(self.frame,dataset_path="x.csv",dataset_source="test")
        row=next(row for row in report["fields"] if row["name"]=="registry_name")
        self.assertTrue(all(item["encoded_feature_count"] is None for item in row["per_seed_encoding"]))
    def test_seed_vocabulary_changes_are_reported(self):
        base_inputs=self.schema["included_numeric"]+self.schema["included_categorical"]
        def metadata(seed,value): return {"split_seed":seed,"input_feature_names":base_inputs,"output_feature_names":[f"num__{x}" for x in self.schema["included_numeric"]]+[f"cat__registry_name_{value}"]}
        report=build_feature_report(self.frame,dataset_path="x.csv",dataset_source="test",seed_metadata={42:metadata(42,"A"),123:metadata(123,"B")})
        row=next(row for row in report["fields"] if row["name"]=="registry_name")
        self.assertTrue(row["vocabulary_varies_across_seeds"])
    def test_unknown_field_fails(self):
        with self.assertRaises(FeatureReportError): build_feature_report(pd.DataFrame({"unknown":[1]}),dataset_path="x",dataset_source="test")
    def test_three_formats_and_no_overwrite(self):
        report=build_feature_report(self.frame,dataset_path="x.csv",dataset_source="test")
        with tempfile.TemporaryDirectory() as temp:
            output=write_feature_report(report,Path(temp),"v1")
            self.assertEqual({"feature_report.json","feature_report.csv","feature_report.md"},{p.name for p in output.iterdir()})
            json.loads((output/"feature_report.json").read_text(encoding="utf-8"))
            markdown=(output/"feature_report.md").read_text(encoding="utf-8")
            self.assertIn("| Field | Source | Type | Examples |",markdown)
            self.assertIn("num__credits_amount_hint",markdown)
            with self.assertRaises(FileExistsError): write_feature_report(report,Path(temp),"v1")

if __name__=="__main__": unittest.main()
