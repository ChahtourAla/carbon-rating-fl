import numpy as np
import pandas as pd
import pytest

from carbon_fl_xgboost.cadt_fl_data import (
    CADT_RELIABILITY_COL, compute_cadt_reliability_audit, compute_cadt_reliability_scores,
    load_cadt_reliability_config, reliability_date_availability_validity,
    reliability_domain_similarity, reliability_metadata_completeness,
    reliability_methodology_availability_recognition, reliability_registry_recognition,
)


def complete_frame(**overrides):
    values = {"domain_score": 0.5, "registry_name": "Verra", "country": "CA",
        "project_type": "Forestry", "project_subtype": "ARR", "status": "Registered",
        "methodology_ordinal": 2, "methodology_missing": 0, "start_year": 2020,
        "start_date_missing": 0}
    values.update(overrides)
    return pd.DataFrame([values])


def test_domain_similarity_clips_and_missing_or_malformed_scores_zero():
    frame = pd.DataFrame({"domain_score": [-1, 0.4, 2, "bad", None]})
    assert reliability_domain_similarity(frame).tolist() == [0.0, 0.4, 1.0, 0.0, 0.0]
    assert reliability_domain_similarity(pd.DataFrame(index=range(2))).tolist() == [0.0, 0.0]


def test_metadata_completeness_is_fraction_of_seven_fields():
    assert reliability_metadata_completeness(complete_frame()).iloc[0] == 1.0
    partial = complete_frame(country=None, project_type="missing", methodology_ordinal=-1, start_year="bad")
    assert reliability_metadata_completeness(partial).iloc[0] == pytest.approx(3 / 7)
    assert reliability_metadata_completeness(pd.DataFrame(index=[0])).iloc[0] == 0.0


def test_registry_component_means_recognition_not_quality():
    frame = pd.DataFrame({"registry_name": ["VCS", "Puro.earth", "New Registry", None]})
    assert reliability_registry_recognition(frame).tolist() == [1.0, 1.0, 0.0, 0.0]
    assert reliability_registry_recognition(pd.DataFrame(index=[0])).iloc[0] == 0.0


def test_methodology_requires_available_and_positive_recognized_ordinal():
    frame = pd.DataFrame({"methodology_ordinal": [1, -1, 2, "bad"], "methodology_missing": [0, 0, 1, 0]})
    assert reliability_methodology_availability_recognition(frame).tolist() == [1.0, 0.0, 0.0, 0.0]
    assert reliability_methodology_availability_recognition(pd.DataFrame(index=[0])).iloc[0] == 0.0


def test_date_requires_positive_parsed_year_and_nonmissing_flag():
    frame = pd.DataFrame({"start_year": [2020, 0, -2, 2020, "bad", 3025],
        "start_date_missing": [0, 0, 0, 1, 0, 0]})
    assert reliability_date_availability_validity(frame).tolist() == [1.0, 0.0, 0.0, 0.0, 0.0, 1.0]
    assert reliability_date_availability_validity(pd.DataFrame(index=[0])).iloc[0] == 0.0


def test_combined_audit_uses_configured_formula_and_preserves_legacy_floor():
    audit = compute_cadt_reliability_audit(complete_frame())
    assert audit.loc[0, "cadt_reliability_component_domain_similarity"] == 0.5
    assert audit.loc[0, "cadt_reliability_component_raw_weighted_sum"] == pytest.approx(0.8)
    assert audit.loc[0, CADT_RELIABILITY_COL] == pytest.approx(0.8)
    missing = compute_cadt_reliability_audit(pd.DataFrame(index=[0]))
    assert missing.loc[0, "cadt_reliability_component_raw_weighted_sum"] == 0.0
    assert missing.loc[0, CADT_RELIABILITY_COL] == 0.05
    pd.testing.assert_series_equal(compute_cadt_reliability_scores(complete_frame()),
        audit[CADT_RELIABILITY_COL])


def test_empty_input_and_configuration_contract():
    audit = compute_cadt_reliability_audit(pd.DataFrame())
    assert audit.empty and len(audit.columns) == 7
    config = load_cadt_reliability_config()
    coefficients = [component["coefficient"] for component in config["components"].values()]
    assert coefficients == [0.40, 0.25, 0.15, 0.10, 0.10]
    assert sum(coefficients) == pytest.approx(1.0)
    assert "quality" not in " ".join(config["components"])
