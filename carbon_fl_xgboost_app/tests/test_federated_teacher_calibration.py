from __future__ import annotations

import numpy as np
import pytest

from carbon_fl_xgboost.federated_teacher_calibration import (
    TeacherCalibrationError, apply_class_scaling, select_calibration,
)


def test_class_scaling_normalizes_and_can_change_decision():
    raw = np.array([[0.30, 0.45, 0.25], [0.10, 0.20, 0.70]])
    adjusted = apply_class_scaling(raw, [2.0, 1.0, 1.0])
    assert np.allclose(adjusted.sum(axis=1), 1.0)
    assert adjusted.argmax(axis=1).tolist() == [0, 2]


def test_selection_uses_validation_quality_and_all_tier_coverage():
    validation = np.array([[.6,.3,.1],[.2,.7,.1],[.1,.2,.7],[.3,.5,.2],[.2,.3,.5],[.4,.4,.2]])
    labels = np.array([0,1,2,1,2,0])
    cadt = np.array([[.3,.5,.2],[.2,.6,.2],[.2,.3,.5],[.4,.4,.2]])
    policy = {"maximum_macro_f1_drop_from_best":.5,"minimum_validation_f1_per_tier":0,
              "minimum_cadt_count_per_tier":1,"maximum_cadt_dominant_tier_rate":.8,
              "candidates":[{"candidate_id":"raw","class_factors":[1,1,1]},
                            {"candidate_id":"scaled","class_factors":[2,1,1]}]}
    calibrated, report = select_calibration(validation, labels, cadt, policy)
    assert report["legacy_labels_used"] is False
    assert set(calibrated.argmax(axis=1)) == {0, 1, 2}


def test_selection_fails_instead_of_inventing_missing_class():
    validation = np.eye(3); labels = np.array([0,1,2])
    cadt = np.tile([0.0,1.0,0.0], (5,1))
    policy = {"maximum_macro_f1_drop_from_best":1,"minimum_validation_f1_per_tier":0,
              "minimum_cadt_count_per_tier":1,"maximum_cadt_dominant_tier_rate":.99,
              "candidates":[{"candidate_id":"raw","class_factors":[1,1,1]}]}
    with pytest.raises(TeacherCalibrationError) as captured:
        select_calibration(validation, labels, cadt, policy)
    assert captured.value.report is not None
    assert captured.value.report["selected_candidate"] is None
    assert captured.value.report["candidates"][0]["coverage_eligible"] is False


def test_warning_modes_allow_training_but_record_missing_tier():
    validation = np.eye(3)
    labels = np.array([0, 1, 2])
    cadt = np.tile([0.0, 1.0, 0.0], (5, 1))
    policy = {"maximum_macro_f1_drop_from_best": 1,
              "minimum_validation_f1_per_tier": 0.2,
              "minimum_cadt_count_per_tier": 1,
              "maximum_cadt_dominant_tier_rate": .99,
              "validation_tier_quality_gate_mode": "warning",
              "cadt_coverage_gate_mode": "warning",
              "candidates": [{"candidate_id": "raw", "class_factors": [1, 1, 1]}]}
    calibrated, report = select_calibration(validation, labels, cadt, policy)
    assert calibrated.shape == cadt.shape
    assert report["selected_candidate"]["candidate_id"] == "raw"
    assert report["selected_candidate"]["missing_cadt_tiers"] == ["Tier 1", "Tier 3"]
    assert "cadt_coverage_gate_not_met" in report["selected_candidate"]["warnings"]
