from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
import pytest

from carbon_fl_xgboost.agency_heterogeneity import _training_tables, build_tables, generate


def _fixture(tmp_path: Path, with_splits: bool = False) -> tuple[Path, dict]:
    for agency, rows in {"calyx": 3, "bezero": 2, "sylvera": 2}.items():
        pd.DataFrame({"raw": range(rows)}).to_csv(tmp_path / f"{agency}.csv", index=False)
    mapped = pd.DataFrame([
        ["calyx", "g1", "Tier 1", "Forest", "VCS", "US", "VM1", "2020-01-01"],
        ["bezero", "g1", "Tier 2", "Forest", "VCS", "US", "VM1", "2020-01-01"],
        ["calyx", "g2", "Tier 2", None, "GS", "missing", "", "bad-date"],
        ["sylvera", "g2", "Tier 2", "Cookstove", "GS", "KE", None, None],
        ["sylvera", "g3", "Tier 3", "Forest", "VCS", "BR", "VM2", "2021-02-03T12:30:00Z"],
    ], columns=["source_agency", "match_group_id", "harmonized_tier", "project_type", "registry_name", "country", "methodology", "start_date_like"])
    mapped.to_csv(tmp_path / "mapped.csv", index=False)
    membership = {"split_assignment_registry": None, "seed": None, "group_column": "project_group_id", "split_column": "split", "training_value": "train", "status": "unavailable"}
    if with_splits:
        pd.DataFrame({"project_group_id": ["g1", "g2", "g3"], "split": ["train", "test", "train"]}).to_csv(tmp_path / "splits.csv", index=False)
        membership["split_assignment_registry"] = "splits.csv"
    config = {
        "analysis_version": "test_v1", "agencies": ["calyx", "bezero", "sylvera"],
        "raw_inputs": {a: f"{a}.csv" for a in ["calyx", "bezero", "sylvera"]},
        "mapped_records": "mapped.csv", "agency_column": "source_agency",
        "project_group_column": "match_group_id", "tier_column": "harmonized_tier",
        "distribution_fields": {"tier": "harmonized_tier", "project_type": "project_type", "registry": "registry_name", "country": "country", "methodology": "methodology"},
        "date_field": "start_date_like", "missing_tokens": ["", "missing", "nan", "none", "null", "unknown"],
        "training_membership": membership, "plots": {"top_categories": 10},
        "output_root": "output", "overwrite_allowed": False,
    }
    return tmp_path, config


def test_counts_missingness_and_disagreement(tmp_path: Path) -> None:
    root, config = _fixture(tmp_path)
    tables = build_tables(root, config)
    summary = tables["agency_summary"].set_index("agency")
    assert summary.loc["calyx", "raw_rows"] == 3
    assert summary.loc["calyx", "mapped_rows"] == 2
    assert pd.isna(summary.loc["calyx", "training_rows"])
    project_type = tables["distributions"]
    row = project_type[(project_type.agency == "calyx") & (project_type.field == "project_type")]
    assert row["count"].sum() == 1
    assert row["missing_rows"].iloc[0] == 1
    country_missing = tables["missingness"].query("agency == 'calyx' and field == 'country'").iloc[0]
    assert country_missing.missing_count == 1
    shared = tables["shared_projects"].set_index("project_group_id")
    assert bool(shared.loc["g1", "rating_disagreement"])
    assert not bool(shared.loc["g2", "rating_disagreement"])
    dates = tables["date_coverage"].set_index("agency")
    assert dates.loc["calyx", "date_invalid_rows"] == 1
    assert dates.loc["sylvera", "date_valid_rows"] == 1


def test_training_rows_use_only_explicit_registry(tmp_path: Path) -> None:
    root, config = _fixture(tmp_path, with_splits=True)
    summary = build_tables(root, config)["agency_summary"].set_index("agency")
    assert summary.loc["calyx", "training_rows"] == 1
    assert summary.loc["bezero", "training_rows"] == 1
    assert summary.loc["sylvera", "training_rows"] == 1


def test_generation_is_versioned_and_refuses_overwrite(tmp_path: Path) -> None:
    root, config = _fixture(tmp_path)
    config_path = root / "config.json"
    config_path.write_text(json.dumps(config), encoding="utf-8")
    destination = root / "report"
    assert generate(root, config_path, destination) == destination
    for name in ["agency_summary", "distributions", "missingness", "date_coverage", "shared_projects", "agency_pair_overlap"]:
        assert (destination / f"{name}.csv").exists()
        assert (destination / f"{name}.json").exists()
    assert (destination / "agency_heterogeneity_report.md").exists()
    assert list(destination.glob("*.png"))
    with pytest.raises(FileExistsError):
        generate(root, config_path, destination)


def test_training_tables_reconcile_rows_projects_and_tiers(tmp_path: Path) -> None:
    root, config = _fixture(tmp_path)
    seed_dir = root / "training" / "seed_42"
    seed_dir.mkdir(parents=True)
    pd.DataFrame({
        "agency": ["calyx", "bezero", "sylvera"], "total_rows": [2, 1, 1],
        "tier_1_count": [1, 0, 0], "tier_2_count": [1, 1, 0], "tier_3_count": [0, 0, 1],
    }).to_csv(seed_dir / "summary.csv", index=False)
    pd.DataFrame({
        "agency": ["calyx", "calyx", "bezero", "sylvera"],
        "project_group_id": ["g1", "g2", "g1", "g3"], "y_encoded": [0, 1, 1, 2],
    }).to_csv(seed_dir / "observations.csv", index=False)
    config["training_partitions"] = {
        "root": "training", "seeds": [42], "seed_directory_pattern": "seed_{seed}",
        "agency_summary_file": "summary.csv", "observation_registry_file": "observations.csv",
    }
    summary, tiers = _training_tables(root, config)
    assert summary.query("agency == 'calyx'").iloc[0].to_dict() == {
        "seed": 42, "agency": "calyx", "training_rows": 2, "training_projects": 2,
    }
    assert tiers.query("agency == 'sylvera' and tier == 'Tier 3'")["count"].iloc[0] == 1


def test_missing_markers_remain_missing_not_zero(tmp_path: Path) -> None:
    root, config = _fixture(tmp_path)
    tables = build_tables(root, config)
    country = tables["distributions"].query("field == 'country' and agency == 'calyx'")
    assert "missing" not in set(country["value"].astype(str).str.casefold())
    assert country["missing_rows"].iloc[0] == 1
    missing = tables["missingness"].query("field == 'country' and agency == 'calyx'").iloc[0]
    assert missing["missing_count"] == 1
