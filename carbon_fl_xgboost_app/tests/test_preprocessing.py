from __future__ import annotations
import json
import tempfile
import unittest
from pathlib import Path
import numpy as np
import pandas as pd
from carbon_fl_xgboost.feature_schema import load_feature_schema
from carbon_fl_xgboost.preprocessing import (
    PreprocessingScopeError, fit_human_training_preprocessor, fitted_preprocessor_metadata,
    save_preprocessor_bundle, transform_with_fitted_preprocessor,
)

class PreprocessingTests(unittest.TestCase):
    def setUp(self):
        self.schema=load_feature_schema()
        self.train=self._frame([1.0,3.0,np.nan],["A","B",None])
        self.train["has_human_rating"]=1; self.train["has_cadt_predicted"]=0; self.train["source_group"]="human"; self.train["split"]="train"
    def _frame(self,numeric,categories):
        n=len(numeric); data={name:list(numeric) for name in self.schema["included_numeric"]}
        data.update({name:list(categories) for name in self.schema["included_categorical"]})
        return pd.DataFrame(data,index=range(n))
    def test_fit_statistics_and_vocabularies_come_from_training_only(self):
        fitted=fit_human_training_preprocessor(self.train,split_role="human_training")
        before=fitted_preprocessor_metadata(fitted,seed=42)
        evaluation=self._frame([9999.0],["TEST_ONLY_CATEGORY"])
        transform_with_fitted_preprocessor(evaluation,fitted)
        after=fitted_preprocessor_metadata(fitted,seed=42)
        self.assertEqual(before,after)
        self.assertEqual(before["numeric_imputer_statistics"][self.schema["included_numeric"][0]],2.0)
        self.assertNotIn("TEST_ONLY_CATEGORY",before["categorical_vocabularies"][self.schema["included_categorical"][0]])
    def test_unknown_categories_transform_without_refit(self):
        fitted=fit_human_training_preprocessor(self.train,split_role="human_training")
        transformed=transform_with_fitted_preprocessor(self._frame([7.0],["UNSEEN"]),fitted)
        self.assertEqual(transformed.shape[1],len(fitted.get_feature_names_out()))
    def test_validation_test_and_cadt_cannot_be_fit(self):
        for role in ("human_validation","human_test","cadt"):
            with self.assertRaises(PreprocessingScopeError): fit_human_training_preprocessor(self.train,split_role=role)
        cadt=self.train.copy(); cadt["has_cadt_predicted"]=1; cadt["source_group"]="cadt"
        with self.assertRaises(PreprocessingScopeError): fit_human_training_preprocessor(cadt,split_role="human_training")
    def test_order_is_schema_order_and_bundle_is_non_overwriting(self):
        fitted=fit_human_training_preprocessor(self.train,split_role="human_training")
        self.assertEqual(list(fitted.feature_names_in_),self.schema["included_numeric"]+self.schema["included_categorical"])
        with tempfile.TemporaryDirectory() as temp:
            path=save_preprocessor_bundle(fitted,seed=42,output_root=Path(temp),artifact_version="v1")
            metadata=json.loads((path/"preprocessor_metadata.json").read_text(encoding="utf-8"))
            self.assertEqual(metadata["input_feature_names"],list(fitted.feature_names_in_))
            with self.assertRaises(FileExistsError): save_preprocessor_bundle(fitted,seed=42,output_root=Path(temp),artifact_version="v1")

if __name__=="__main__": unittest.main()
