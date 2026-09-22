from __future__ import annotations
import json
import numpy as np
import pytest
import xgboost as xgb
from flwr.common import ArrayRecord, Message, MetricRecord, RecordDict
from flwr.serverapp.strategy import FedXgbBagging, FedXgbCyclic

from carbon_fl_xgboost.federated_xgboost_strategies import (
    DeterministicMulticlassFedXgbCyclic, FederatedStrategyError, build_federated_strategy,
    load_federated_strategy_config, resolve_strategy_budget, validate_fair_strategy_pair,
    validate_multiclass_cyclic_model)
from carbon_fl_xgboost.multiclass_fedxgb_bagging import _aggregate_multiclass_bagging
from carbon_fl_xgboost.server_app import run_fed_with_early_stopping
from carbon_fl_xgboost.task import local_boost_full_model

PARAMS = {"objective": "multi:softprob", "num_class": 3, "eval_metric": "mlogloss",
    "max_depth": 2, "eta": .2, "tree_method": "hist", "nthread": 1}


def data(seed):
    rng = np.random.default_rng(seed); labels = np.tile(np.array([0, 1, 2]), 15)
    matrix = rng.normal(size=(45, 5)).astype(np.float32); matrix[:, 0] += labels * .7
    return xgb.DMatrix(matrix, label=labels)


def model(raw): return json.loads(raw)["learner"]["gradient_booster"]["model"]


def reply(raw):
    request = Message(dst_node_id=1, message_type="train", content=RecordDict())
    return Message(content=RecordDict({"arrays": ArrayRecord([np.frombuffer(raw, dtype=np.uint8)]),
        "metrics": MetricRecord({"num-examples": 45.0})}), reply_to=request)


def test_installed_flower_api_and_strategy_factory_are_verified():
    config = load_federated_strategy_config()
    assert config["verified_flower_version"] == "1.25.0"
    assert isinstance(build_federated_strategy("fedxgb_bagging", fraction_train=1, fraction_evaluate=1,
        min_train_nodes=3, min_evaluate_nodes=3, min_available_nodes=3), FedXgbBagging)
    assert isinstance(build_federated_strategy("fedxgb_cyclic", fraction_train=1, fraction_evaluate=1,
        min_train_nodes=3, min_evaluate_nodes=3, min_available_nodes=3), FedXgbCyclic)
    with pytest.raises(FederatedStrategyError):
        build_federated_strategy("fedxgb_cyclic", fraction_train=.5, fraction_evaluate=1,
            min_train_nodes=3, min_evaluate_nodes=3, min_available_nodes=3)


def test_fair_budget_has_same_updates_and_local_boosting_steps():
    plans = validate_fair_strategy_pair(local_boosting_rounds=3, comparison_cycles=30)
    assert plans["fedxgb_bagging"]["server_rounds"] == 30
    assert plans["fedxgb_cyclic"]["server_rounds"] == 90
    assert {plan["total_client_updates"] for plan in plans.values()} == {90}
    assert {plan["total_local_boosting_steps"] for plan in plans.values()} == {270}
    assert plans["fedxgb_cyclic"]["central_validation_interval_server_rounds"] == 3


class NodeGrid:
    def get_node_ids(self): return [91, 12, 44]


def test_cyclic_client_order_is_sorted_and_repeats_deterministically():
    strategy = DeterministicMulticlassFedXgbCyclic(min_available_nodes=3)
    observed = [strategy._make_sampling(NodeGrid(), round_number, "train")[0] for round_number in range(1, 7)]
    assert observed == [12, 44, 91, 12, 44, 91]
    assert strategy.deterministic_node_order == [12, 44, 91]


def test_three_class_bagging_and_cyclic_paths_preserve_all_expected_rounds_and_serialize(tmp_path):
    local_rounds = 2
    bagging = None
    for seed in (11, 22, 33):
        update = bytes(xgb.train({**PARAMS, "seed": seed}, data(seed), num_boost_round=local_rounds).save_raw("json"))
        bagging = _aggregate_multiclass_bagging(bagging, update)
    assert model(bagging)["iteration_indptr"] == list(range(0, 19, 3))

    cyclic = bytes(xgb.train({**PARAMS, "seed": 11}, data(11), num_boost_round=local_rounds).save_raw("json"))
    validate_multiclass_cyclic_model(cyclic)
    strategy = DeterministicMulticlassFedXgbCyclic(min_available_nodes=3)
    arrays, _ = strategy.aggregate_train(1, [reply(cyclic)])
    cyclic = arrays["0"].numpy().tobytes()
    for round_number, seed in enumerate((22, 33), start=2):
        booster = xgb.Booster(params={**PARAMS, "seed": seed}); booster.load_model(bytearray(cyclic))
        cyclic = bytes(local_boost_full_model(booster, local_rounds, data(seed)).save_raw("json"))
        arrays, _ = strategy.aggregate_train(round_number, [reply(cyclic)])
        cyclic = arrays["0"].numpy().tobytes()
    assert model(cyclic)["iteration_indptr"] == list(range(0, 19, 3))
    assert model(cyclic)["tree_info"] == [0, 1, 2] * 6
    assert len(model(cyclic)["trees"]) == len(model(bagging)["trees"]) == 18
    evaluation = data(99); booster = xgb.Booster(params=PARAMS); booster.load_model(bytearray(cyclic))
    predictions = booster.predict(evaluation)
    assert predictions.shape == (45, 3) and np.isfinite(predictions).all()
    path = tmp_path / "cyclic_multiclass.json"; booster.save_model(path)
    reloaded = xgb.Booster(params=PARAMS); reloaded.load_model(path)
    np.testing.assert_allclose(predictions, reloaded.predict(evaluation), rtol=0, atol=0)


def test_cyclic_rejects_non_multiclass_model():
    matrix = np.arange(24, dtype=float).reshape(12, 2); labels = np.array([0, 1] * 6)
    raw = bytes(xgb.train({"objective": "binary:logistic", "nthread": 1},
        xgb.DMatrix(matrix, label=labels), 1).save_raw("json"))
    with pytest.raises(FederatedStrategyError, match="not a multiclass model"):
        validate_multiclass_cyclic_model(raw)
    strategy = DeterministicMulticlassFedXgbCyclic(min_available_nodes=3)
    with pytest.raises(FederatedStrategyError): strategy.aggregate_train(1, [reply(raw)])


class FakeGrid:
    def send_and_receive(self, messages, timeout): return []


class FakeStrategy:
    def configure_train(self, server_round, arrays, config, grid): return []
    def aggregate_train(self, server_round, replies): return ArrayRecord([np.array([server_round], dtype=np.uint8)]), None
    def configure_evaluate(self, server_round, arrays, config, grid): return []
    def aggregate_evaluate(self, server_round, replies): return None


def test_cyclic_central_validation_occurs_once_per_complete_three_client_cycle():
    evaluated = []
    def evaluate(round_number, arrays):
        if round_number == 0: return None
        evaluated.append(round_number); return MetricRecord({"val_f1_macro": round_number / 10, "val_accuracy": .5})
    _, _, best_round, _ = run_fed_with_early_stopping(FakeStrategy(), FakeGrid(),
        ArrayRecord([np.array([], dtype=np.uint8)]), 6, evaluate_fn=evaluate,
        patience=10, min_rounds=10, central_evaluation_interval=3)
    assert evaluated == [3, 6] and best_round == 6
