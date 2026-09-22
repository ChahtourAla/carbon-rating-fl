import copy
import numpy as np
import pandas as pd
import pytest

from carbon_fl_xgboost.sample_weighting import (
    SampleWeightError, apply_explicit_sample_weights, assert_training_weight_scope,
    compute_class_distribution_adjustment, compute_human_class_weights, load_sample_weight_config,
)
from carbon_fl_xgboost.feature_schema import load_feature_schema


def test_exact_human_class_weights_use_human_labels_only():
    weights = compute_human_class_weights(pd.Series([0, 0, 0, 1, 2, 2]))
    assert weights == {0: pytest.approx(2 / 3), 1: pytest.approx(2.0), 2: pytest.approx(1.0)}


def test_exact_class_distribution_adjustment_and_bounds():
    adjustment = compute_class_distribution_adjustment(pd.Series([0, 0, 0, 1]),
        pd.Series([0, 1, 1, 1]), 0.6, 1.5)
    assert adjustment == {0: pytest.approx(1.5), 1: pytest.approx(0.6)}


def test_exact_human_and_cadt_factor_audit():
    frame = pd.DataFrame({"y_encoded": [0, 0, 1, 0, 1], "domain_score": [1, 1, 1, 0.5, 1.0],
        "cadt_reliability_score": [1, 1, 1, 0.8, 0.5], "pseudo_label_confidence": [1, 1, 1, 0.75, 0.9]})
    human = pd.Series([True, True, True, False, False]); cadt = ~human
    config = copy.deepcopy(load_sample_weight_config())
    config["cadt"]["global_influence_factor"] = 0.5
    config["cadt"]["domain_similarity"]["floor"] = 0.2
    config["cadt"]["teacher_confidence"]["enabled"] = True
    weighted, class_weights = apply_explicit_sample_weights(frame, human_mask=human, cadt_mask=cadt, config=config)
    assert class_weights == {0: pytest.approx(0.75), 1: pytest.approx(1.5)}
    # Human distribution 2/3,1/3 and CADT distribution 1/2,1/2 => adjustments 4/3, 2/3.
    assert weighted.loc[3, "weight_domain_similarity_factor"] == pytest.approx(0.6)
    assert weighted.loc[3, "weight_class_distribution_adjustment"] == pytest.approx(4 / 3)
    assert weighted.loc[3, "weight_relative_cadt_factor"] == pytest.approx(0.5 * 0.75 * 0.6 * 0.8 * (4 / 3))
    assert weighted.loc[3, "sample_weight"] == pytest.approx(0.18)
    assert weighted.loc[4, "sample_weight"] == pytest.approx(1.5 * 0.5 * 0.9 * 1.0 * 0.5 * (2 / 3))
    assert weighted.loc[:2, "sample_weight"].tolist() == pytest.approx([0.75, 0.75, 1.5])


def test_disabled_teacher_confidence_is_one_and_missing_column_allowed():
    frame = pd.DataFrame({"y_encoded": [0, 1, 1], "domain_score": [1, 1, 1], "cadt_reliability_score": [1, 1, 1]})
    weighted, _ = apply_explicit_sample_weights(frame, human_mask=pd.Series([True, True, False]), cadt_mask=pd.Series([False, False, True]))
    assert weighted.loc[2, "weight_teacher_confidence"] == 1.0


def test_invalid_nonpositive_and_excess_weights_fail():
    frame = pd.DataFrame({"y_encoded": [0, 0], "domain_score": [1, 1], "cadt_reliability_score": [1, 0]})
    with pytest.raises(SampleWeightError, match="positive"):
        apply_explicit_sample_weights(frame, human_mask=pd.Series([True, False]), cadt_mask=pd.Series([False, True]))
    config = copy.deepcopy(load_sample_weight_config()); config["cadt"]["maximum_relative_to_human_class_weight"] = 0.1
    frame.loc[1, "cadt_reliability_score"] = 1
    with pytest.raises(SampleWeightError, match="exceeds"):
        apply_explicit_sample_weights(frame, human_mask=pd.Series([True, False]), cadt_mask=pd.Series([False, True]), config=config)


def test_cadt_class_absent_from_human_and_nonfinite_factors_fail():
    frame = pd.DataFrame({"y_encoded": [0, 1], "domain_score": [1, np.inf], "cadt_reliability_score": [1, 1]})
    masks = (pd.Series([True, False]), pd.Series([False, True]))
    with pytest.raises(SampleWeightError, match="absent"):
        apply_explicit_sample_weights(frame, human_mask=masks[0], cadt_mask=masks[1])
    frame["y_encoded"] = 0
    with pytest.raises(SampleWeightError, match="finite"):
        apply_explicit_sample_weights(frame, human_mask=masks[0], cadt_mask=masks[1])


def test_evaluation_split_cannot_use_fitting_weights():
    assert_training_weight_scope(pd.DataFrame({"split": ["train", "train"]}))
    with pytest.raises(SampleWeightError, match="split=train"):
        assert_training_weight_scope(pd.DataFrame({"split": ["validation"]}))


def test_all_weight_audit_columns_are_excluded_from_predictive_schema():
    weight_columns = set(load_sample_weight_config()["audit_columns"].values())
    schema = load_feature_schema()
    predictive = set(schema["included_numeric"]) | set(schema["included_categorical"])
    assert weight_columns.isdisjoint(predictive)
    assert "sample_weight" in schema["excluded_leakage"]
