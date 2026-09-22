import json
import numpy as np
import pandas as pd
import pytest

from carbon_fl_xgboost.cadt_federated_teacher import generate_cadt_predictions
from carbon_fl_xgboost.cadt_fl_data import compute_cadt_reliability_audit, load_cadt_reliability_config
from carbon_fl_xgboost.reliability_component_ablations import (COMPONENTS, EXPECTED_VARIANTS,
    ReliabilityComponentAblationError, build_validation_comparison,
    load_reliability_component_ablation_catalog, resolve_reliability_component_policy,
    validate_frozen_base_cadt_policy, write_validation_comparison)
from carbon_fl_xgboost.scenario_b import build_scenario_b_frames
from test_cadt_federated_teacher import FederatedTeacherTests, cadt_frame


def test_catalog_is_validation_only_and_has_exact_variants():
    catalog = load_reliability_component_ablation_catalog()
    assert [row["variant_id"] for row in catalog["variants"]] == EXPECTED_VARIANTS
    assert catalog["common_experiment"]["selection_metric"] == "macro_f1"
    assert catalog["common_experiment"]["final_test_access"] is False


@pytest.mark.parametrize("component", COMPONENTS)
def test_removal_zeroes_component_and_proportionally_renormalizes(component):
    base = load_cadt_reliability_config()
    resolved = resolve_reliability_component_policy(f"remove_{component}", base_policy=base)
    old = {name: base["components"][name]["coefficient"] for name in COMPONENTS}
    new = {name: resolved["components"][name]["coefficient"] for name in COMPONENTS}
    assert new[component] == 0.0 and sum(new.values()) == pytest.approx(1.0)
    for name in COMPONENTS:
        if name != component:
            assert new[name] == pytest.approx(old[name] / (1.0 - old[component]))


def test_equal_and_existing_coefficients_and_score_use_resolved_policy():
    equal = resolve_reliability_component_policy("equal_coefficients")
    existing = resolve_reliability_component_policy("existing_coefficients")
    assert [equal["components"][name]["coefficient"] for name in COMPONENTS] == pytest.approx([0.2] * 5)
    assert [existing["components"][name]["coefficient"] for name in COMPONENTS] == pytest.approx([.4, .25, .15, .1, .1])
    frame = pd.DataFrame({"domain_score": [1.0], "registry_name": [""], "country": [""],
        "project_type": [""], "project_subtype": [""], "status": [""], "methodology_ordinal": [0],
        "methodology_missing": [1], "start_year": [0], "start_date_missing": [1]})
    score = compute_cadt_reliability_audit(frame, config=equal)["cadt_reliability_score"].iloc[0]
    assert score == pytest.approx(0.2)


def _record(variant, score, retained):
    return {"variant_id": variant, "selection_source": "shared_human_only_validation",
        "final_test_accessed": False, "cadt_rows_available": 100, "cadt_rows_retained": retained,
        "validation_metrics": {"macro_f1": score, "accuracy": score + 0.01}}


def _all_records():
    return [_record(variant, .60 + index / 100, 50 + index)
        for index, variant in enumerate(EXPECTED_VARIANTS)]


def test_table_ranks_only_validation_macro_f1_and_records_retention(tmp_path):
    records = _all_records()
    for record in records:
        if record["variant_id"] == "existing_coefficients": record["validation_metrics"] = {"macro_f1": .70, "accuracy": .71}
        if record["variant_id"] == "equal_coefficients": record["validation_metrics"] = {"macro_f1": .75, "accuracy": .76}
        if record["variant_id"] == "remove_domain_similarity": record.update({"cadt_rows_retained": 80})
    frame = build_validation_comparison(records)
    assert frame.iloc[0]["variant_id"] == "equal_coefficients"
    assert frame.loc[0, "validation_macro_f1_rank"] == 1
    assert frame.loc[0, "validation_macro_f1_delta_vs_existing"] == pytest.approx(.05)
    assert frame.loc[0, "cadt_rows_retained"] == 55
    paths = write_validation_comparison(frame, tmp_path / "report")
    assert set(paths) == {"json", "csv", "markdown"}
    assert json.loads(paths["json"].read_text())["final_test_accessed"] is False
    with pytest.raises(FileExistsError):
        write_validation_comparison(frame, tmp_path / "report")


def test_table_rejects_test_metrics_and_nonvalidation_selection():
    records = _all_records(); records[0]["final_test_macro_f1"] = .9
    with pytest.raises((ReliabilityComponentAblationError, ValueError)):
        build_validation_comparison(records)
    records = _all_records(); records[0]["selection_source"] = "final_test"
    with pytest.raises(ReliabilityComponentAblationError):
        build_validation_comparison(records)


def test_frozen_base_policy_requires_validation_only_lineage():
    valid = {"selection_source": "human_validation_only", "final_test_accessed": False,
        "filtering_config": {"policy_id": "f"}, "weighting_config": {"policy_id": "w"}}
    assert validate_frozen_base_cadt_policy(valid) is valid
    with pytest.raises(ReliabilityComponentAblationError):
        validate_frozen_base_cadt_policy({**valid, "selection_source": "final_test"})
    with pytest.raises(ReliabilityComponentAblationError):
        validate_frozen_base_cadt_policy({**valid, "final_test_accessed": True})


def test_scenario_b_uses_injected_reliability_policy_without_test_access(tmp_path):
    bundle, frozen, _ = FederatedTeacherTests()._artifacts(tmp_path)
    generated = generate_cadt_predictions(cadt_raw=cadt_frame(["Tier 1"] * 3),
        scenario_bundle=bundle, frozen_teacher_artifact=frozen,
        output_directory=tmp_path / "teacher_predictions", repo_root=tmp_path)
    equal = resolve_reliability_component_policy("equal_coefficients")
    _, validation, _, audit = build_scenario_b_frames(scenario_a_bundle=bundle,
        cadt_predictions=pd.read_csv(generated["predictions"]), teacher_lineage_path=generated["lineage"],
        frozen_teacher_artifact=frozen, reliability_config=equal, repo_root=tmp_path)
    assert list(audit["summary"]["reliability_coefficients"].values()) == pytest.approx([.2] * 5)
    assert audit["summary"]["final_test_loaded"] is False
    assert validation["has_human_rating"].eq(1).all()
