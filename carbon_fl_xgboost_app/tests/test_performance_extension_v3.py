from __future__ import annotations

import json

import numpy as np
import pandas as pd

from carbon_fl_xgboost.centralized_baselines import create_classifier, load_baseline_config
from carbon_fl_xgboost.feature_schema import REPO_ROOT
from carbon_fl_xgboost.federated_execution_v2 import _client_order, _global_class_weights


def test_v3_centralized_search_is_equal_budget_and_validation_only():
    config = load_baseline_config(REPO_ROOT / "configs/centralized_model_selection_v2.json")
    assert config["selection"]["trial_budget_per_model"] == 8
    assert {len(values) for values in config["models"].values()} == {8}
    assert config["data_policy"]["final_test_access"] is False


def test_training_only_weight_directive_is_not_passed_to_xgboost():
    model = create_classifier("xgboost", {
        "candidate_id": "x", "n_estimators": 2, "tree_method": "hist",
        "fit_sample_weight": "balanced",
    }, 42)
    assert "fit_sample_weight" not in model.get_params()


def test_global_balanced_weights_use_only_supplied_training_clients():
    clients = {
        0: pd.DataFrame({"y_encoded": [0, 0, 0, 1]}),
        1: pd.DataFrame({"y_encoded": [1, 1, 2]}),
        2: pd.DataFrame({"y_encoded": [2]}),
    }
    weights = _global_class_weights(clients, "global_balanced")
    assert weights == {0: 8 / 9, 1: 8 / 9, 2: 4 / 3}
    assert _global_class_weights(clients, "none") is None


def test_rotating_cyclic_order_is_deterministic_and_balanced():
    orders = [_client_order([0, 1, 2], cycle=cycle, seed=42, policy="rotating")
              for cycle in range(1, 4)]
    assert orders == [[0, 1, 2], [1, 2, 0], [2, 0, 1]]
    assert [order[0] for order in orders] == [0, 1, 2]


def test_mild_global_class_weighting_is_less_extreme_than_full_balancing():
    clients = {
        0: pd.DataFrame({"y_encoded": [0] * 2 + [1] * 20 + [2] * 8}),
        1: pd.DataFrame({"y_encoded": [1] * 10 + [2] * 5}),
        2: pd.DataFrame({"y_encoded": [1] * 10 + [2] * 5}),
    }
    full = _global_class_weights(clients, "global_balanced")
    mild = _global_class_weights(clients, "global_balanced_power_0.25")
    assert full[0] / full[1] > mild[0] / mild[1] > 1.0


def test_v3_execution_never_authorizes_final_test():
    config = json.loads((REPO_ROOT / "configs/experiment_execution_v3.json").read_text())
    assert config["final_test_access_during_selection"] is False
    assert config["federated"]["training_weight_policy"] == "global_balanced"
    assert config["federated"]["cyclic_client_order"] == "rotating"
