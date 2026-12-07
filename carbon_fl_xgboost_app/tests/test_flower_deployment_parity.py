"""Regression checks for the opt-in emulation-parity primitives."""
from types import SimpleNamespace
import hashlib
import json
from pathlib import Path

import numpy as np
import pytest
import xgboost as xgb
from flwr.common import ArrayRecord, MetricRecord, Message, RecordDict

from carbon_fl_xgboost.multiclass_fedxgb_bagging import _ordered_partition_replies, _aggregate_multiclass_bagging, MulticlassFedXgbBagging
from carbon_fl_xgboost.server_app import run_fed_with_early_stopping
from carbon_fl_xgboost.deployment_bundle import assert_isolated_client, verified_preprocessor
from carbon_fl_xgboost.federated_selection import persist_and_freeze_federated_run
from carbon_fl_xgboost.task import local_boost_and_slice
from scripts.flower_deployment.split_bundle_per_agency import split_bundle
from scripts.flower_deployment.verify_parity import compare
from scripts.flower_deployment.verify_final_metrics import verify
from flwr.cli.build import get_fab_exclude_pathspec
from carbon_fl_xgboost.embedded_deployment_config import CONFIGS


def reply(partition):
    records = {"metrics": {"partition-id": partition}}
    return SimpleNamespace(content=SimpleNamespace(metric_records=records))


def test_partition_order_and_invalid_replies():
    ordered = _ordered_partition_replies([reply(2), reply(0), reply(1)])
    assert [x.content.metric_records["metrics"]["partition-id"] for x in ordered] == [0, 1, 2]
    diagnostic = _ordered_partition_replies([reply(2), reply(0), reply(1)], (1, 0, 2))
    assert [x.content.metric_records["metrics"]["partition-id"] for x in diagnostic] == [1, 0, 2]
    for parts in ([0, 0, 2], [0, 1], [0, 1, 3]):
        with pytest.raises(ValueError):
            _ordered_partition_replies([reply(i) for i in parts])


def test_two_round_updates_match_shuffled_reply_aggregation():
    rng = np.random.default_rng(42)
    matrices = [xgb.DMatrix(rng.normal(size=(18, 3)), label=np.tile([0, 1, 2], 6)) for _ in range(3)]
    params = {"objective": "multi:softprob", "num_class": 3, "seed": 42,
              "base_score": .5, "tree_method": "hist", "nthread": 1}
    reference, actual = None, None
    strategy = MulticlassFedXgbBagging()
    strategy.parity_order = True
    for _ in range(2):
        assert reference == actual
        updates = []
        for index, matrix in enumerate(matrices):
            if reference is None:
                model = xgb.train(params, matrix, num_boost_round=1)
            else:
                model = xgb.Booster(params=params)
                model.load_model(bytearray(reference))
                model = local_boost_and_slice(model, 1, matrix)
            item = reply(index)
            item.raw = bytes(model.save_raw("json"))
            updates.append(item)
        for item in updates:
            reference = _aggregate_multiclass_bagging(reference, item.raw)
        strategy.current_bst = actual
        messages = [Message(content=RecordDict({"arrays": ArrayRecord([np.frombuffer(updates[i].raw, dtype=np.uint8)]),
                    "metrics": MetricRecord({"num-examples": 18.0, "partition-id": i})}),
                    dst_node_id=i + 2, message_type="train") for i in (2, 0, 1)]
        arrays, _ = strategy.aggregate_train(1, messages)
        actual = arrays["0"].numpy().tobytes()
    assert reference == actual
    left, right = xgb.Booster(), xgb.Booster()
    left.load_model(bytearray(reference)); right.load_model(bytearray(actual))
    np.testing.assert_array_equal(left.predict(matrices[0]), right.predict(matrices[0]))


class Grid:
    def send_and_receive(self, messages, timeout):
        return []


class Strategy:
    def configure_train(self, server_round, arrays, config, grid):
        return []

    def aggregate_train(self, server_round, replies):
        return ArrayRecord([np.array([server_round], dtype=np.uint8)]), None

    def configure_evaluate(self, server_round, arrays, config, grid):
        return []

    def aggregate_evaluate(self, server_round, replies):
        return None, None


def test_parity_stale_count_includes_rounds_before_minimum():
    scores = [None, .5, .5, .5, .6]

    def evaluate(round_number, arrays):
        if round_number == 0:
            return None
        return MetricRecord({"val_f1_macro": scores[round_number], "val_accuracy": round_number / 10})

    _, arrays, best_round, stopped = run_fed_with_early_stopping(
        Strategy(), Grid(), ArrayRecord([np.array([], dtype=np.uint8)]), 4,
        evaluate_fn=evaluate, min_rounds=3, patience=2, min_delta=1e-12, parity_mode=True,
    )
    assert stopped and best_round == 1 and arrays["0"].numpy().tolist() == [1]


def test_isolated_bundle_rejects_another_agency(tmp_path):
    directory = tmp_path / "clients"
    directory.mkdir()
    (directory / "0_calyx_train.csv").write_text("x\n1\n")
    assert_isolated_client(tmp_path, 0, "calyx")
    (directory / "1_bezero_train.csv").write_text("x\n2\n")
    with pytest.raises(ValueError, match="only its own"):
        assert_isolated_client(tmp_path, 0, "calyx")


def test_preprocessor_path_is_hash_checked(tmp_path):
    path = tmp_path / "preprocessor.joblib"
    path.write_bytes(b"known")
    snapshot = {"preprocessor_path": "missing", "preprocessor_sha256": hashlib.sha256(b"known").hexdigest()}
    assert verified_preprocessor(snapshot, path) == path
    path.write_bytes(b"changed")
    with pytest.raises(ValueError, match="SHA-256"):
        verified_preprocessor(snapshot, path)


def test_flower_bundle_excludes_local_data_and_other_project():
    ignore = (Path(__file__).resolve().parents[1] / ".gitignore").read_bytes()
    excluded = get_fab_exclude_pathspec(ignore)
    for path in [".venv/Lib/site-packages/a.py", "artifacts/old/source.py",
                 "rizemind-carbon-blueprint/src/client.py", "data/private.py", "tests/test_x.py"]:
        assert excluded.match_file(path), path
    assert not excluded.match_file("carbon_fl_xgboost/client_app.py")


def test_embedded_deployment_configs_match_repository():
    root = Path(__file__).resolve().parents[2]
    for name, embedded in CONFIGS.items():
        assert embedded == json.loads((root / "configs" / f"{name}.json").read_text(encoding="utf-8"))


@pytest.mark.parametrize("scenario", ["A", "B"])
def test_split_bundle_copies_one_agency_per_directory(tmp_path, scenario):
    source = tmp_path / "source"
    (source / "clients").mkdir(parents=True)
    preprocessor = source / "source.joblib"
    preprocessor.write_bytes(b"preprocessor")
    snapshot = {"preprocessor_path": str(preprocessor),
                "preprocessor_sha256": hashlib.sha256(b"preprocessor").hexdigest()}
    (source / f"scenario_{scenario.lower()}_config_snapshot.json").write_text(json.dumps(snapshot))
    (source / "client_manifest.csv").write_text("partition_id,agency\n0,calyx\n1,bezero\n2,sylvera\n")
    for name in ("shared_human_validation.csv", "locked_test_reference.json"):
        (source / name).write_text("fixture")
    for index, agency in enumerate(("calyx", "bezero", "sylvera")):
        (source / "clients" / f"{index}_{agency}_train.csv").write_text("fixture")
    output = tmp_path / "output"
    split_bundle(source, output, scenario)
    for index, agency in enumerate(("calyx", "bezero", "sylvera")):
        assert_isolated_client(output / f"{index}_{agency}", index, agency)
    with pytest.raises(FileExistsError):
        split_bundle(source, output, scenario)


def test_parity_verifier_detects_hash_and_prediction_mismatch(tmp_path):
    paths = [tmp_path / "flower", tmp_path / "emulation"]
    config = {"seed": 42, "scenario-a-artifact-root": "fake-bundle", "parity-params-json": "{}", "parity-partition-order": "0,1,2",
              "local-epochs": 1, "strategy-comparison-cycles": 1, "early-stop-patience": 2,
              "early-stop-min-rounds": 1, "early-stop-min-delta": 1e-12, "class-weight-enabled": False}
    frozen = {"scenario": "fully_federated_human_only", "best_round": 1,
              "trial_config": {"run_config": config}}
    for path in paths:
        (path / "frozen").mkdir(parents=True)
        (path / "frozen" / "frozen_configuration.json").write_text(json.dumps(frozen))
        (path / "round_telemetry.json").write_text(json.dumps([
            {"round": 1, "validation_macro_f1": .5, "model_sha256": "abc"}]))
        np.save(path / "validation_probabilities.npy", np.array([[.2, .3, .5]]))
    assert compare(*paths)["status"] == "PASS"
    modified = json.loads((paths[1] / "frozen" / "frozen_configuration.json").read_text())
    modified["trial_config"]["run_config"]["local-epochs"] = 2
    (paths[1] / "frozen" / "frozen_configuration.json").write_text(json.dumps(modified))
    assert compare(*paths)["checks"]["same_training_configuration"] is False
    (paths[1] / "frozen" / "frozen_configuration.json").write_text(json.dumps(frozen))
    np.save(paths[1] / "validation_probabilities.npy", np.array([[.5, .3, .2]]))
    assert compare(*paths)["checks"]["same_predicted_labels"] is False
    (paths[1] / "round_telemetry.json").write_text(json.dumps([
        {"round": 1, "validation_macro_f1": .5, "model_sha256": "different"}]))
    assert compare(*paths)["checks"]["per_round_models_equal"] is False


def test_parity_verifier_accepts_only_verified_numeric_json_equivalence(tmp_path):
    paths = [tmp_path / "flower", tmp_path / "emulation"]
    config = {"seed": 42, "scenario-a-artifact-root": "fake-bundle", "parity-params-json": "{}", "parity-partition-order": "0,1,2",
              "local-epochs": 1, "strategy-comparison-cycles": 1, "early-stop-patience": 2,
              "early-stop-min-rounds": 1, "early-stop-min-delta": 1e-12, "class-weight-enabled": False}
    frozen = {"scenario": "fully_federated_human_only", "best_round": 1,
              "trial_config": {"run_config": config}}
    for path, raw in zip(paths, (b'{"value":1.00}', b'{"value":1.0}')):
        (path / "frozen").mkdir(parents=True)
        (path / "round_models").mkdir()
        (path / "frozen" / "frozen_configuration.json").write_text(json.dumps(frozen))
        (path / "round_models" / "round_0001.json").write_bytes(raw)
        (path / "round_telemetry.json").write_text(json.dumps([{"round": 1,
            "validation_macro_f1": .5, "model_sha256": hashlib.sha256(raw).hexdigest()}]))
        np.save(path / "validation_probabilities.npy", np.array([[.2, .3, .5]]))
    report = compare(*paths)
    assert report["status"] == "PASS" and report["model_hashes_equal"] is False
    (paths[1] / "round_models" / "round_0001.json").write_bytes(b'{"value":2.0}')
    with pytest.raises(ValueError, match="do not match"):
        compare(*paths)


def test_final_metric_comparison_requires_correct_seed_and_values(tmp_path):
    final = tmp_path / "final.csv"
    reference = tmp_path / "reference.csv"
    final.write_text("seed,accuracy,macro_f1,weighted_f1,balanced_accuracy\n42,.7,.5,.6,.4\n")
    reference.write_text("experiment_family,method,seed,accuracy,macro_f1,weighted_f1,balanced_accuracy\n"
                         "agency_federation,fedxgb_bagging,42,.7,.5,.6,.4\n")
    assert verify(final, reference, 42, "A")["status"] == "PASS"
    with pytest.raises(ValueError, match="wrong seed"):
        verify(final, reference, 123, "A")
    reference.write_text("experiment_family,method,seed,accuracy,macro_f1,weighted_f1,balanced_accuracy\n"
                         "agency_federation,fedxgb_bagging,42,.7,.51,.6,.4\n")
    assert verify(final, reference, 42, "A")["status"] == "FAIL"


def test_strict_selection_freezes_first_tied_round(tmp_path):
    matrix = xgb.DMatrix(np.array([[0], [1], [2]], dtype=np.float32), label=[0, 1, 2])
    model = xgb.train({"objective": "multi:softprob", "num_class": 3, "nthread": 1}, matrix, 1)
    history = [{"round": 1, "val_f1_macro": .5, "val_accuracy": .4, "val_f1_weighted": .5},
               {"round": 2, "val_f1_macro": .5, "val_accuracy": .6, "val_f1_weighted": .5}]
    outputs = persist_and_freeze_federated_run(
        run_directory=tmp_path, best_booster=model, history=history, resolved_run_config={"seed": 42},
        best_round=1, scenario="fully_federated_human_only", strict_improvement_delta=1e-12,
    )
    assert outputs["frozen_configuration"].is_file()
