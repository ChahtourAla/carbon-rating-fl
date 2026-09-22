from __future__ import annotations

import unittest

import pandas as pd

from carbon_fl_xgboost.leakage_detector import FeatureLeakageError, assert_no_feature_leakage, assert_preprocessor_safe, detect_forbidden_features
from carbon_fl_xgboost.cadt_fl_data import build_preprocessor
from carbon_fl_xgboost.feature_schema import load_feature_schema


class LeakageDetectorTests(unittest.TestCase):
    def test_direct_names_and_aliases_fail(self) -> None:
        for name in ["final_tier", "Y-Encoded", "Project ID", "sourceAgency", "num-ratings", "sample.weight", "domain_score", "pseudo label confidence"]:
            with self.assertRaises(FeatureLeakageError, msg=name): assert_no_feature_leakage([name], stage="configured")

    def test_prefixed_encoded_features_fail(self) -> None:
        findings = detect_forbidden_features(["cat__source_agency_Calyx", "num__sample_weight", "onehot__label_source_type_human"], stage="encoded")
        self.assertEqual(len(findings), 3)

    def test_safe_features_pass(self) -> None:
        assert_no_feature_leakage(["country", "project_type", "start_year", "methodology_ordinal"], stage="raw")

    def test_fitted_and_encoded_names_are_inspected(self) -> None:
        schema = load_feature_schema()
        safe = pd.DataFrame({name: [1, 2] for name in schema["included_numeric"]})
        safe = safe.assign(**{name: ["CA", "US"] for name in schema["included_categorical"]})
        preprocessor = build_preprocessor(safe)
        preprocessor.fit(safe)
        assert_preprocessor_safe(preprocessor)
        unsafe = pd.DataFrame({"source_agency": ["calyx", "bezero"], "start_year": [2020, 2021]})
        with self.assertRaises(FeatureLeakageError): build_preprocessor(unsafe)

    def test_rating_count_engineering_is_forbidden(self) -> None:
        with self.assertRaises(FeatureLeakageError): assert_no_feature_leakage(["ratings_per_agency", "num_agencies_missing"], stage="configured")


if __name__ == "__main__": unittest.main()
