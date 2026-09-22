import json
from pathlib import Path
import pandas as pd
import pytest

from carbon_fl_xgboost.cadt_ablations import (EXPECTED_VARIANTS, CadtAblationError,
    build_cadt_ablation_frames, build_cadt_ablation_summary, load_cadt_ablation_catalog,
    resolve_cadt_ablation_policy, write_cadt_ablation_summary)
from carbon_fl_xgboost.cadt_federated_teacher import generate_cadt_predictions
from test_cadt_federated_teacher import FederatedTeacherTests, cadt_frame


def test_catalog_has_exact_controlled_variants_and_validation_only_comparison():
    catalog = load_cadt_ablation_catalog()
    assert [v["variant_id"] for v in catalog["variants"]] == EXPECTED_VARIANTS
    assert catalog["common_experiment"]["final_test_access_during_comparison"] is False
    assert catalog["common_experiment"]["development_evaluation"] == "shared_human_only_validation"
    assert all(set(v) == {"variant_id", "display_name", "cadt_policy"} for v in catalog["variants"])


def test_variants_resolve_only_declared_filtering_and_weighting_changes():
    human = resolve_cadt_ablation_policy("human_only")
    raw = resolve_cadt_ablation_policy("human_raw_cadt")
    filtered = resolve_cadt_ablation_policy("human_filtered_cadt")
    weighted = resolve_cadt_ablation_policy("human_weighted_cadt")
    both = resolve_cadt_ablation_policy("human_filtered_weighted_cadt")
    assert human["cadt_enabled"] is False and raw["cadt_enabled"] is True
    assert raw["filtering_config"]["thresholds"]["minimum_domain_similarity"] is None
    assert filtered["filtering_config"]["thresholds"]["minimum_domain_similarity"] == 0.25
    assert both["filtering_config"]["thresholds"]["minimum_domain_similarity"] == 0.25
    assert raw["weighting_config"]["cadt"]["global_influence_factor"] == 1.0
    assert raw["weighting_config"]["cadt"]["reliability"]["enabled"] is False
    assert weighted["weighting_config"]["cadt"]["reliability"]["enabled"] is True


def test_final_variant_requires_human_validation_selected_thresholds():
    with pytest.raises(CadtAblationError, match="human validation only"):
        resolve_cadt_ablation_policy("final_confidence_reliability_aware")
    thresholds = {"minimum_teacher_confidence": 0.7, "minimum_prediction_margin": 0.2,
        "minimum_reliability": 0.5}
    with pytest.raises(CadtAblationError, match="human validation only"):
        resolve_cadt_ablation_policy("final_confidence_reliability_aware",
            selected_thresholds=thresholds, selection_source="final_test")
    resolved = resolve_cadt_ablation_policy("final_confidence_reliability_aware",
        selected_thresholds=thresholds, selection_source="human_validation_only")
    assert resolved["filtering_config"]["thresholds"]["minimum_teacher_confidence"] == 0.7
    assert resolved["weighting_config"]["cadt"]["teacher_confidence"]["enabled"] is True


def test_summary_records_required_distributions_and_refuses_overwrite(tmp_path):
    available = pd.DataFrame({"pseudo_label": ["Tier 1", "Tier 2", "Tier 2"],
        "pseudo_label_confidence": [0.6, 0.8, 1.0], "cadt_reliability_score": [0.2, 0.4, 0.6]})
    retained = available.iloc[[1, 2]].copy()
    clients = {0: pd.DataFrame({"has_cadt_predicted": [0, 1], "sample_weight": [1.0, 0.4]}),
        1: pd.DataFrame({"has_cadt_predicted": [1], "sample_weight": [0.8]})}
    summary = build_cadt_ablation_summary(
        resolved_policy=resolve_cadt_ablation_policy("human_filtered_weighted_cadt"),
        available_cadt=available, retained_cadt=retained, client_frames=clients)
    assert summary["cadt_rows_available"] == 3 and summary["cadt_rows_retained"] == 2
    assert summary["pseudo_label_distribution_retained"] == {"Tier 2": 2}
    assert summary["confidence_distribution_available"]["mean"] == pytest.approx(0.8)
    assert summary["reliability_distribution_retained"]["mean"] == pytest.approx(0.5)
    assert summary["sample_weight_distribution"]["mean"] == pytest.approx(0.6)
    assert summary["final_test_accessed"] is False
    output = tmp_path / "variant"
    path = write_cadt_ablation_summary(summary, output)
    assert json.loads(path.read_text())["variant_id"] == "human_filtered_weighted_cadt"
    with pytest.raises(FileExistsError):
        write_cadt_ablation_summary(summary, output)


def test_human_only_variant_retains_no_cadt_and_never_loads_final_test(tmp_path):
    bundle, frozen, _ = FederatedTeacherTests()._artifacts(tmp_path)
    generated = generate_cadt_predictions(cadt_raw=cadt_frame(["Tier 1"] * 3),
        scenario_bundle=bundle, frozen_teacher_artifact=frozen,
        output_directory=tmp_path / "teacher_predictions", repo_root=tmp_path)
    clients, validation, manifest, audit, resolved = build_cadt_ablation_frames(
        variant_id="human_only", scenario_a_bundle=bundle,
        cadt_predictions=pd.read_csv(generated["predictions"]),
        teacher_lineage_path=generated["lineage"], frozen_teacher_artifact=frozen,
        repo_root=tmp_path)
    assert resolved["cadt_enabled"] is False
    assert sum(int(frame["has_cadt_predicted"].sum()) for frame in clients.values()) == 0
    assert manifest["cadt_count"].sum() == 0
    assert audit["summary"]["ablation_descriptive_summary"]["cadt_rows_available"] == 3
    assert audit["summary"]["ablation_descriptive_summary"]["cadt_rows_retained"] == 0
    assert audit["summary"]["final_test_accessed"] is False
    assert validation["has_human_rating"].eq(1).all()
