from __future__ import annotations

import json

import pytest

from carbon_fl_xgboost.feature_schema import REPO_ROOT
from carbon_fl_xgboost.validation_smoke import ValidationSmokeError, load_smoke_config


CONFIG = REPO_ROOT / "configs/validation_smoke_seed42_v1.json"


def test_smoke_config_is_validation_only_and_has_tiny_fair_budgets():
    config = load_smoke_config(CONFIG)
    assert config["final_test_access"] is False
    assert config["centralized_boosting_rounds"] <= 3
    assert config["local_boosting_rounds"] <= 3
    assert config["federated_comparison_cycles"] == 1
    assert config["federated_local_boosting_rounds_per_update"] == 1


def test_smoke_config_rejects_test_data_path(tmp_path):
    config = json.loads(CONFIG.read_text(encoding="utf-8"))
    config["test_path"] = "locked_test.csv"
    path = tmp_path / "bad.json"
    path.write_text(json.dumps(config), encoding="utf-8")
    with pytest.raises(ValidationSmokeError, match="final-test data path"):
        load_smoke_config(path)
