import json
import pytest
from carbon_fl_xgboost.reliability_coefficient_sensitivity import (COMPONENTS, CONTROL_FIELDS,
    EXPECTED_CANDIDATES, ReliabilityCoefficientSensitivityError, build_sensitivity_validation_table,
    load_coefficient_sensitivity_catalog, resolve_coefficient_candidate, save_candidate_configurations,
    write_sensitivity_validation_results)


def coefficients(candidate):
    policy = resolve_coefficient_candidate(candidate)
    return {name: policy["components"][name]["coefficient"] for name in COMPONENTS}


def test_catalog_is_fixed_finite_and_validation_only():
    catalog = load_coefficient_sensitivity_catalog()
    assert [row["candidate_id"] for row in catalog["candidates"]] == EXPECTED_CANDIDATES
    assert catalog["common_experiment"]["selection_metric"] == "macro_f1"
    assert catalog["common_experiment"]["final_test_access"] is False


def test_all_predefined_vectors_sum_to_one_and_match_documented_rules():
    for candidate in EXPECTED_CANDIDATES:
        values = coefficients(candidate)
        assert set(values) == set(COMPONENTS)
        assert sum(values.values()) == pytest.approx(1.0)
        assert all(value >= 0 for value in values.values())
    assert list(coefficients("current_coefficients").values()) == pytest.approx([.4, .25, .15, .1, .1])
    assert list(coefficients("equal_coefficients").values()) == pytest.approx([.2] * 5)
    assert coefficients("higher_domain_emphasis")["domain_similarity"] == pytest.approx(.55)
    assert coefficients("higher_completeness_emphasis")["metadata_completeness"] == pytest.approx(.40)
    reduced = coefficients("reduced_metadata_indicator_emphasis")
    assert [reduced[name] for name in COMPONENTS[2:]] == pytest.approx([.075, .05, .05])


def test_candidate_configs_are_saved_once(tmp_path):
    paths = save_candidate_configurations(tmp_path / "candidates")
    assert set(paths) == set(EXPECTED_CANDIDATES)
    assert json.loads(paths["current_coefficients"].read_text())["sensitivity_candidate"]["candidate_id"] == "current_coefficients"
    with pytest.raises(FileExistsError): save_candidate_configurations(tmp_path / "candidates")


def record(candidate, score, controls=None):
    controls = controls or {"training_data_sha256": "a" * 64, "cadt_predictions_sha256": "b" * 64,
        "model_settings_sha256": "c" * 64, "validation_ids_sha256": "d" * 64, "seed": 42}
    return {"candidate_id": candidate, "selection_source": "shared_human_only_validation",
        "final_test_accessed": False, "control_fingerprint": controls, "cadt_rows_available": 100,
        "cadt_rows_retained": 60, "validation_metrics": {"macro_f1": score, "accuracy": score + .01}}


def all_records():
    return [record(candidate, .60 + index * .01) for index, candidate in enumerate(EXPECTED_CANDIDATES)]


def test_validation_table_uses_macro_f1_and_requires_identical_controls(tmp_path):
    records = all_records(); frame = build_sensitivity_validation_table(records)
    assert frame.iloc[0]["candidate_id"] == "reduced_metadata_indicator_emphasis"
    assert frame.iloc[0]["validation_macro_f1_rank"] == 1
    assert set(frame.attrs["control_fingerprint"]) == set(CONTROL_FIELDS)
    paths = write_sensitivity_validation_results(frame, tmp_path / "results")
    assert set(paths) == {"json", "csv", "markdown"}
    assert json.loads(paths["json"].read_text())["final_test_accessed"] is False
    changed = all_records(); changed[1]["control_fingerprint"] = {**changed[1]["control_fingerprint"], "seed": 123}
    with pytest.raises(ReliabilityCoefficientSensitivityError, match="must match"):
        build_sensitivity_validation_table(changed)


def test_rejects_test_fields_incomplete_candidates_and_nonvalidation_source():
    records = all_records(); records[0]["final_test_macro_f1"] = .99
    with pytest.raises(ValueError): build_sensitivity_validation_table(records)
    with pytest.raises(ReliabilityCoefficientSensitivityError): build_sensitivity_validation_table(all_records()[:-1])
    records = all_records(); records[0]["selection_source"] = "final_test"
    with pytest.raises(ReliabilityCoefficientSensitivityError): build_sensitivity_validation_table(records)
