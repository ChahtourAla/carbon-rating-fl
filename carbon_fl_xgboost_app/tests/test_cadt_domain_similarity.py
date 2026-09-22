import numpy as np
import pandas as pd
import pytest

from carbon_fl_xgboost.cadt_fl_data import (
    build_domain_overlap_scores, build_domain_similarity_audit, build_tree_dataset, load_domain_similarity_config,
)


def projects(rows):
    defaults = {"project_name": "Project", "project_name_norm": "project", "registry_name": None,
        "country": None, "project_type": None, "project_subtype": None, "status": None,
        "start_date_like": None, "methodology": None, "final_source_agencies": "calyx",
        "num_agencies": 1, "num_ratings": 1, "final_tier": 1, "credits_amount_hint": None}
    return pd.DataFrame([{**defaults, **row} for row in rows])


def test_exact_normalized_matches_score_one_and_save_components():
    human = projects([{"registry_name": "Verra", "country": "ca", "project_type": "ARR",
        "project_subtype": "Forestry", "status": "Preissuance"}])
    cadt = projects([{"registry_name": "VCS", "country": "C-A", "project_type": "arr",
        "project_subtype": " forestry ", "status": "pre issuance"}])
    audit = build_domain_similarity_audit(human, cadt)
    assert audit.columns.tolist() == ["domain_similarity_match_registry_name", "domain_similarity_match_country",
        "domain_similarity_match_project_type", "domain_similarity_match_project_subtype",
        "domain_similarity_match_status", "domain_score"]
    assert audit.iloc[0].tolist() == [1.0] * 6
    np.testing.assert_array_equal(build_domain_overlap_scores(human, cadt), [1.0])


def test_missing_never_receives_overlap_credit_even_when_human_is_missing():
    audit = build_domain_similarity_audit(projects([{}]), projects([{}]))
    assert audit.iloc[0].tolist() == [0.0] * 6


def test_unseen_and_partial_overlap_have_explicit_binary_components():
    human = projects([{"registry_name": "Verra", "country": "CA", "project_type": "ARR",
        "project_subtype": "Forestry", "status": "Registered"}])
    cadt = projects([{"registry_name": "New Registry", "country": "CA", "project_type": "ARR",
        "project_subtype": "Unseen subtype", "status": "Unknown state"}])
    audit = build_domain_similarity_audit(human, cadt)
    assert audit.iloc[0, :5].tolist() == [0.0, 1.0, 1.0, 0.0, 0.0]
    assert audit.iloc[0]["domain_score"] == pytest.approx(0.4)


def test_empty_human_reference_scores_every_cadt_row_zero():
    human = projects([])
    cadt = projects([{"registry_name": "Verra"}, {"country": "CA"}])
    audit = build_domain_similarity_audit(human, cadt)
    assert audit.shape == (2, 6)
    assert (audit == 0.0).all().all()


def test_empty_cadt_returns_typed_empty_audit_and_config_is_explicit():
    audit = build_domain_similarity_audit(projects([{"registry_name": "Verra"}]), projects([]))
    assert audit.empty and audit.shape[1] == 6
    config = load_domain_similarity_config()
    assert [field["name"] for field in config["compared_fields"]] == [
        "registry_name", "country", "project_type", "project_subtype", "status"]
    assert sum(field["weight"] for field in config["compared_fields"]) == pytest.approx(1.0)


def test_component_columns_survive_as_audit_fields():
    frame = projects([{"registry_name": "Verra"}])
    frame["project_group_id"] = "g1"; frame["project_key_primary"] = "vcs:1"
    for name, value in build_domain_similarity_audit(frame, frame).iloc[0].items(): frame[name] = value
    tree, _ = build_tree_dataset(frame)
    component_columns = [name for name in tree if name.startswith("domain_similarity_match_")]
    assert len(component_columns) == 5
    assert tree.loc[0, "domain_similarity_match_registry_name"] == 1.0
    assert tree[[name for name in component_columns if name != "domain_similarity_match_registry_name"]].iloc[0].eq(0.0).all()
