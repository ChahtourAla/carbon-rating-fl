from __future__ import annotations

from carbon_fl_xgboost.experiment_execution_v2 import load_execution_config
from carbon_fl_xgboost.feature_schema import REPO_ROOT
from carbon_fl_xgboost.federated_execution_v2 import build_federated_clients_v2


CONFIG = REPO_ROOT / "configs/experiment_execution_v2.json"


def test_all_v2_partition_families_use_same_training_pool_and_validation():
    config = load_execution_config(CONFIG)
    expected_validation = None
    for partition, alpha in [("agency", None), ("iid", None), ("dirichlet", 1.0),
                             ("dirichlet", 0.5), ("dirichlet", 0.1)]:
        clients, validation, _ = build_federated_clients_v2(
            REPO_ROOT, config, seed=42, partition=partition, alpha=alpha
        )
        assert set(clients) == {0, 1, 2}
        ids = tuple(validation["project_group_id"])
        expected_validation = expected_validation or ids
        assert ids == expected_validation
        if partition != "agency":
            assert sum(len(frame) for frame in clients.values()) == 1916
