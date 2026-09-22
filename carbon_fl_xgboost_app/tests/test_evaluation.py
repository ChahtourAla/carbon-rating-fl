from __future__ import annotations
import json
import unittest
from math import isclose
from carbon_fl_xgboost.evaluation import EvaluationError, evaluate_multiclass, flatten_evaluation_metrics

class EvaluationTests(unittest.TestCase):
    def test_perfect_predictions(self):
        result=evaluate_multiclass([0,1,2],[0,1,2])
        for value in result["metrics"].values(): self.assertEqual(value,1.0)
        self.assertEqual(result["confusion_matrix"]["matrix"],[[1,0,0],[0,1,0],[0,0,1]])
        self.assertEqual([result["per_tier"][name]["support"] for name in result["label_order"]],[1,1,1])
    def test_manually_verifiable_imperfect_case(self):
        result=evaluate_multiclass([0,0,1,1,2,2],[0,1,1,1,2,0])
        self.assertEqual(result["confusion_matrix"]["matrix"],[[1,1,0],[0,2,0],[1,0,1]])
        expected={"accuracy":2/3,"balanced_accuracy":2/3,"macro_precision":13/18,"macro_recall":2/3,"macro_f1":59/90,"weighted_f1":59/90}
        for name,value in expected.items(): self.assertTrue(isclose(result["metrics"][name],value,rel_tol=1e-12),name)
        self.assertEqual(result["per_tier"]["Tier 1"],{"precision":0.5,"recall":0.5,"f1":0.5,"support":2})
        self.assertTrue(isclose(result["per_tier"]["Tier 2"]["f1"],0.8))
        self.assertTrue(isclose(result["per_tier"]["Tier 3"]["f1"],2/3))
    def test_absent_predicted_classes_are_explicit(self):
        result=evaluate_multiclass([0,1,2],[0,0,0])
        self.assertEqual(result["conditions"]["absent_predicted_classes"],["Tier 2","Tier 3"])
        self.assertTrue(result["conditions"]["warnings"])
        self.assertEqual(result["per_tier"]["Tier 2"]["precision"],0.0)
        self.assertEqual(result["confusion_matrix"]["matrix"],[[1,0,0],[1,0,0],[1,0,0]])
    def test_explicit_label_formats_and_invalid_values(self):
        self.assertEqual(evaluate_multiclass(["Tier 1","Tier 2"],["Tier 1","Tier 1"],label_format="tier_name")["sample_count"],2)
        self.assertEqual(evaluate_multiclass([1,2,3],[1,2,3],label_format="tier_number")["metrics"]["accuracy"],1.0)
        with self.assertRaises(EvaluationError): evaluate_multiclass([1,2,3],[1,2,3])
        with self.assertRaises(EvaluationError): evaluate_multiclass([],[])
        with self.assertRaises(EvaluationError): evaluate_multiclass([0,1],[0])
    def test_json_and_flattened_csv_structure(self):
        result=evaluate_multiclass([0,1,2],[0,0,2])
        json.dumps(result,allow_nan=False)
        flat=flatten_evaluation_metrics(result)
        for name in ("accuracy","balanced_accuracy","macro_precision","macro_recall","macro_f1","weighted_f1","tier_1_precision","tier_1_recall","tier_1_f1","tier_1_support","tier_2_support","tier_3_support","confusion_matrix"):
            self.assertIn(name,flat)
        self.assertEqual(json.loads(flat["confusion_matrix"]),result["confusion_matrix"]["matrix"])

if __name__=="__main__": unittest.main()
