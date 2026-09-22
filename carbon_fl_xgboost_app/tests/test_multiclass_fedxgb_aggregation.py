from __future__ import annotations

import copy
import json
import tempfile
import unittest
from pathlib import Path

import numpy as np
import xgboost as xgb

from carbon_fl_xgboost.multiclass_fedxgb_bagging import (
    AggregationValidationError,
    _aggregate_multiclass_bagging,
)
from carbon_fl_xgboost.task import local_boost_and_slice


PARAMS = {
    "objective": "multi:softprob", "num_class": 3, "eval_metric": "mlogloss",
    "max_depth": 2, "eta": 0.2, "subsample": 1.0, "colsample_bytree": 1.0,
    "tree_method": "hist", "nthread": 1,
}


def data(seed: int) -> xgb.DMatrix:
    rng = np.random.default_rng(seed)
    matrix = rng.normal(size=(45, 5)).astype(np.float32)
    labels = np.tile(np.array([0, 1, 2]), 15)
    matrix[:, 0] += labels * 0.7
    return xgb.DMatrix(matrix, label=labels)


def train_update(seed: int, rounds: int = 2) -> bytes:
    return bytes(xgb.train({**PARAMS, "seed": seed}, data(seed), num_boost_round=rounds).save_raw("json"))


def model(raw: bytes) -> dict:
    return json.loads(raw)["learner"]["gradient_booster"]["model"]


def tree_without_id(tree: dict) -> dict:
    copied = copy.deepcopy(tree); copied.pop("id", None); return copied


class MulticlassAggregationTests(unittest.TestCase):
    def test_three_clients_two_local_rounds_retain_all_class_trees(self):
        updates = [train_update(seed, rounds=2) for seed in (11, 22, 33)]
        aggregated: bytes | None = None
        for update in updates:
            aggregated = _aggregate_multiclass_bagging(aggregated, update)
        self.assertIsNotNone(aggregated)
        output = model(aggregated)
        self.assertEqual(int(output["gbtree_model_param"]["num_trees"]), 18)
        self.assertEqual(output["iteration_indptr"], [0, 3, 6, 9, 12, 15, 18])
        self.assertEqual(output["tree_info"], [0, 1, 2] * 6)
        ids = [tree["id"] for tree in output["trees"]]
        self.assertEqual(ids, list(range(18)))
        expected_trees = [tree_without_id(tree) for update in updates for tree in model(update)["trees"]]
        actual_trees = [tree_without_id(tree) for tree in output["trees"]]
        self.assertEqual(actual_trees, expected_trees)

    def test_multiple_round_slices_from_global_model_aggregate_and_reload(self):
        dmat = data(90)
        first_updates = [train_update(seed, rounds=2) for seed in (1, 2, 3)]
        global_raw: bytes | None = None
        for update in first_updates:
            global_raw = _aggregate_multiclass_bagging(global_raw, update)
        round_start = global_raw
        for seed in (4, 5, 6):
            booster = xgb.Booster(params={**PARAMS, "seed": seed})
            booster.load_model(bytearray(round_start))
            sliced = local_boost_and_slice(booster, 2, data(seed))
            update = bytes(sliced.save_raw("json"))
            self.assertEqual(model(update)["iteration_indptr"], [0, 3, 6])
            global_raw = _aggregate_multiclass_bagging(global_raw, update)
        output = model(global_raw)
        self.assertEqual(int(output["gbtree_model_param"]["num_trees"]), 36)
        self.assertEqual(output["tree_info"], [0, 1, 2] * 12)
        self.assertEqual(output["iteration_indptr"], list(range(0, 37, 3)))
        before = xgb.Booster(params=PARAMS); before.load_model(bytearray(global_raw))
        prediction_before = before.predict(dmat)
        self.assertEqual(prediction_before.shape, (45, 3))
        self.assertTrue(np.isfinite(prediction_before).all())
        serialized = bytes(before.save_raw("json"))
        after = xgb.Booster(params=PARAMS); after.load_model(bytearray(serialized))
        prediction_after = after.predict(dmat)
        np.testing.assert_allclose(prediction_before, prediction_after, rtol=0, atol=0)
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "aggregated_model.json"
            before.save_model(path)
            disk = xgb.Booster(params=PARAMS); disk.load_model(path)
            np.testing.assert_allclose(prediction_before, disk.predict(dmat), rtol=0, atol=0)

    def test_malformed_updates_fail_clearly_including_first_client(self):
        valid = train_update(7, rounds=2)
        base = json.loads(valid)
        gbm = base["learner"]["gradient_booster"]["model"]
        cases: dict[str, bytes] = {"invalid_json": b"not-json"}
        missing_info = copy.deepcopy(base); del missing_info["learner"]["gradient_booster"]["model"]["tree_info"]
        cases["missing_tree_info"] = json.dumps(missing_info).encode()
        wrong_count = copy.deepcopy(base); wrong_count["learner"]["gradient_booster"]["model"]["gbtree_model_param"]["num_trees"] = "99"
        cases["wrong_tree_count"] = json.dumps(wrong_count).encode()
        duplicate_ids = copy.deepcopy(base); duplicate_ids["learner"]["gradient_booster"]["model"]["trees"][1]["id"] = 0
        cases["duplicate_tree_ids"] = json.dumps(duplicate_ids).encode()
        bad_pointer = copy.deepcopy(base); bad_pointer["learner"]["gradient_booster"]["model"]["iteration_indptr"] = [0, 4, 6]
        cases["bad_iteration_pointer"] = json.dumps(bad_pointer).encode()
        bad_class = copy.deepcopy(base); bad_class["learner"]["gradient_booster"]["model"]["tree_info"][1] = 0
        cases["bad_class_metadata"] = json.dumps(bad_class).encode()
        for name, update in cases.items():
            with self.subTest(name=name), self.assertRaisesRegex(AggregationValidationError, ".+"):
                _aggregate_multiclass_bagging(None, update)

    def test_incompatible_client_metadata_fails(self):
        previous = train_update(13)
        incompatible = json.loads(train_update(14))
        incompatible["learner"]["learner_model_param"]["num_feature"] = "999"
        with self.assertRaisesRegex(AggregationValidationError, "Incompatible"):
            _aggregate_multiclass_bagging(previous, json.dumps(incompatible).encode())


if __name__ == "__main__": unittest.main()
