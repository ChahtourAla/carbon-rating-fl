from __future__ import annotations

from carbon_fl_xgboost.experiment_execution_v2 import (
    load_development_frames,
    load_execution_config,
)
from carbon_fl_xgboost.feature_schema import REPO_ROOT


CONFIG = REPO_ROOT / "configs/experiment_execution_v2.json"


def test_v2_loader_returns_only_train_and_validation_and_never_test():
    config = load_execution_config(CONFIG)
    train, validation = load_development_frames(REPO_ROOT, config, 42)
    assert len(train) == 1916
    assert len(validation) == 480
    assert set(train["split"]) == {"train"}
    assert set(validation["split"]) == {"validation"}
    assert "test" not in set(train["split"]) | set(validation["split"])
    assert set(train["project_group_id"]).isdisjoint(validation["project_group_id"])


def test_execution_config_is_approved_v2_and_prohibits_final_test():
    config = load_execution_config(CONFIG)
    assert config["dataset_version"] == "human_only_project_dataset_v2"
    assert config["final_test_access_during_selection"] is False
    assert config["preprocessing_root"].endswith("preprocessing_v2")
