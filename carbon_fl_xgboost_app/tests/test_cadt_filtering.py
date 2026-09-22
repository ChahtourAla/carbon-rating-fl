import copy
import json

import pandas as pd
import pytest

from carbon_fl_xgboost.cadt_filtering import (
    CadtFilteringError, filter_cadt_rows, load_cadt_filtering_config, write_cadt_filter_outputs,
)


def rows(count=6):
    labels = ["Tier 1", "Tier 2", "Tier 3"]
    return pd.DataFrame({"cadt_record_id": [f"c{i}" for i in range(count)],
        "pseudo_label": [labels[i % 3] for i in range(count)],
        "pseudo_label_confidence": [0.5 + i * 0.05 for i in range(count)],
        "pseudo_label_margin": [0.1 + i * 0.02 for i in range(count)],
        "domain_score": [0.2 + i * 0.1 for i in range(count)],
        "cadt_reliability_score": [0.3 + i * 0.1 for i in range(count)]})


def configured(**changes):
    config = copy.deepcopy(load_cadt_filtering_config())
    for section, values in changes.items(): config[section].update(values)
    return config


def test_no_filtering_retains_every_row_and_records_values_version():
    retained, audit, summary = filter_cadt_rows(rows())
    assert len(retained) == len(audit) == 6
    assert set(audit["cadt_filter_status"]) == {"retained"}
    assert audit["cadt_filter_rejection_reason"].eq("").all()
    assert audit["cadt_filter_configuration_version"].eq("cadt_filtering_v1").all()
    assert summary["rejected_rows"] == 0


def test_all_thresholds_are_inclusive_and_reasons_are_explicit():
    config = configured(thresholds={"minimum_teacher_confidence": 0.55,
        "minimum_prediction_margin": 0.12, "minimum_domain_similarity": 0.3,
        "minimum_reliability": 0.4})
    retained, audit, _ = filter_cadt_rows(rows(3), config)
    assert retained["cadt_record_id"].tolist() == ["c1", "c2"]
    rejected = audit.set_index("cadt_record_id").loc["c0", "cadt_filter_rejection_reason"]
    assert rejected.split(";") == ["below_minimum_teacher_confidence", "below_minimum_prediction_margin",
        "below_minimum_domain_similarity", "below_minimum_reliability"]


def test_enabled_threshold_rejects_missing_but_disabled_threshold_does_not():
    frame = rows(2).drop(columns=["pseudo_label_confidence"])
    retained, audit, _ = filter_cadt_rows(frame)
    assert len(retained) == 2 and audit["cadt_filter_value_teacher_confidence"].isna().all()
    config = configured(thresholds={"minimum_teacher_confidence": 0.5})
    retained, audit, _ = filter_cadt_rows(frame, config)
    assert retained.empty
    assert audit["cadt_filter_rejection_reason"].eq("missing_or_invalid_teacher_confidence").all()


def test_zero_participation_produces_empty_output_with_decisions():
    retained, audit, summary = filter_cadt_rows(rows(), configured(selection={"participation_rate": 0.0}))
    assert retained.empty and summary["retained_rows"] == 0
    assert audit["cadt_filter_rejection_reason"].eq("participation_rate").all()


def test_sampling_and_cap_are_deterministic_for_seed():
    config = configured(selection={"maximum_cadt_rows": 4, "participation_rate": 0.5, "seed": 123})
    first = filter_cadt_rows(rows(12), config)
    second = filter_cadt_rows(rows(12), config)
    assert first[0]["cadt_record_id"].tolist() == second[0]["cadt_record_id"].tolist()
    pd.testing.assert_frame_equal(first[1], second[1])
    assert len(first[0]) == 2


def test_class_balanced_cap_is_deterministic_and_represents_classes():
    frame = rows(12); frame["pseudo_label"] = ["Tier 1"] * 8 + ["Tier 2"] * 2 + ["Tier 3"] * 2
    config = configured(selection={"maximum_cadt_rows": 6, "pseudo_label_class_balancing": True, "seed": 777})
    retained, _, _ = filter_cadt_rows(frame, config)
    assert retained["pseudo_label"].value_counts().to_dict() == {"Tier 1": 2, "Tier 2": 2, "Tier 3": 2}
    assert retained["cadt_record_id"].tolist() == filter_cadt_rows(frame, config)[0]["cadt_record_id"].tolist()


def test_invalid_config_duplicate_ids_and_overwrite_fail_loudly(tmp_path):
    invalid = configured(selection={"participation_rate": 1.1})
    with pytest.raises(CadtFilteringError, match="participation_rate"): filter_cadt_rows(rows(), invalid)
    duplicate = rows(2); duplicate["cadt_record_id"] = "same"
    with pytest.raises(CadtFilteringError, match="unique"): filter_cadt_rows(duplicate)
    output = tmp_path / "filtered"
    paths = write_cadt_filter_outputs(rows(2), output)
    assert json.loads(paths["summary"].read_text())["input_rows"] == 2
    with pytest.raises(FileExistsError): write_cadt_filter_outputs(rows(2), output)
