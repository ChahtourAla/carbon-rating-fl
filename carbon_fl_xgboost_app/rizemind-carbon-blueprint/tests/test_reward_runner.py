from __future__ import annotations

import os
import tempfile
import unittest
from contextlib import ExitStack
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import joblib
import numpy as np
import pandas as pd
import xgboost as xgb
from sklearn.preprocessing import StandardScaler

from src.rewards.evidence import digest, json_bytes, read_json, validate_round_evidence
from src.rewards.registry import create_registry
from src.rewards.runner import run_offline
from src.rewards.schema import (
    CalculationScope,
    IdentityEvidenceKind,
    RewardValidationError,
    RunIdentity,
    TrainingStatus,
)
from src.v7_bundle import METHOD, Bundle

AGENCIES = ("calyx", "bezero", "sylvera")


def make_bundle(root: Path, *, rounds=3, early_stop=False) -> str:
    """Small, train-only-fitted synthetic portable bundle. No real dataset used."""
    root.mkdir()
    (root / "clients").mkdir()
    frames = []
    for index, agency in enumerate(AGENCIES):
        rng = np.random.default_rng(42 + index)
        labels = np.tile(np.arange(3), 8)
        values = rng.normal(size=(24, 3)) + labels[:, None] * np.array([1.0, -0.4, 0.2])
        frame = pd.DataFrame(values, columns=["f0", "f1", "f2"])
        frame["y_encoded"] = labels
        frame["project_group_id"] = [f"training_{index}_{j}" for j in range(24)]
        frame["split"] = "train"
        frame["sample_weight"] = 1.0 + (np.arange(24) % 3) * 0.25
        frame.to_csv(root / "clients" / f"{index}_{agency}_train.csv", index=False)
        frames.append(frame)
    rng = np.random.default_rng(91)
    labels = np.tile(np.arange(3), 6)
    values = rng.normal(size=(18, 3)) + labels[:, None] * np.array([1.0, -0.4, 0.2])
    validation = pd.DataFrame(values, columns=["f0", "f1", "f2"])
    validation["y_encoded"] = labels
    validation["project_group_id"] = [f"validation_{j}" for j in range(18)]
    validation["split"] = "validation"
    validation["has_human_rating"] = 1
    validation["has_cadt_predicted"] = 0
    validation.to_csv(root / "shared_human_validation.csv", index=False)
    joblib.dump(
        StandardScaler().fit(pd.concat(frames).loc[:, ["f0", "f1", "f2"]]),
        root / "preprocessor.joblib",
    )
    (root / "feature_schema.json").write_bytes(
        json_bytes({"included_numeric": ["f0", "f1", "f2"], "included_categorical": []})
    )
    params = {
        "objective": "multi:softprob",
        "num_class": 3,
        "eval_metric": "mlogloss",
        "max_depth": 2,
        "eta": 0.0 if early_stop else 0.2,
        "subsample": 1.0,
        "colsample_bytree": 1.0,
        "tree_method": "hist",
        "nthread": 1,
        "seed": 42,
    }
    config = {
        "params": params,
        "comparison-cycles": rounds,
        "local-boosting-rounds": 1,
        "federated-strategy": "fedxgb_bagging",
    }
    manifest = {
        "seed": 42,
        "method": METHOD,
        "resolved_run_config": config,
        "final_test_features_included": False,
        "stopping": {
            "patience": 1 if early_stop else 20,
            "minimum_cycles": 2 if early_stop else 10,
        },
        "files": {
            p.relative_to(root).as_posix(): digest(p.read_bytes())
            for p in sorted(root.rglob("*"))
            if p.is_file()
        },
    }
    raw = json_bytes(manifest)
    (root / "manifest.json").write_bytes(raw)
    return digest(raw)


def synthetic_context():
    identity = RunIdentity(
        "synthetic_evidence",
        "attempt_1",
        "adaptive_v1",
        CalculationScope.SIMULATION,
        42,
    )
    registry = create_registry(
        "synthetic_registry_v1",
        participant_identities={a: f"synthetic:{a}" for a in AGENCIES},
    )
    return identity, registry


def ordinary_v7_reference(bundle_root: Path, expected: str, output: Path):
    """Existing comparison.equivalence pattern, independent of the new runner."""
    from flwr.common import (
        Code,
        FitRes,
        Status,
        ndarrays_to_parameters,
        parameters_to_ndarrays,
    )
    from rizemind.authentication.authenticated_client_properties import (
        AuthenticatedClientProperties,
    )
    from rizemind.strategies.contribution.sampling.all_sets import AllSets

    from src.client import FlowerClient
    from src.v7_runtime import V7Shapley, V7Strategy

    bundle = Bundle(bundle_root, expected)
    stop = bundle.manifest["stopping"]
    clients = [
        FlowerClient(
            partition_id=i,
            num_partitions=3,
            run_config={
                "v7-bundle-root": str(bundle_root),
                "v7-manifest-sha256": expected,
            },
        )
        for i in range(3)
    ]
    strategy = V7Strategy(
        bundle=bundle,
        params=dict(bundle.params),
        dval=bundle.validation(),
        dtest=None,
        num_class=3,
        output_dir=output,
        experiment_name="reference",
        run_name="reference",
        partition_type="agency",
        active_agencies="calyx,bezero,sylvera",
        agency_test_scope="all",
        agency_data_mode="v7",
        agency_nodes_per_agency=1,
        num_rounds=bundle.config["comparison-cycles"],
        local_epochs=1,
        early_stop_enabled=True,
        early_stop_metric="val_f1_macro",
        early_stop_patience=stop["patience"],
        early_stop_min_delta=1e-12,
        early_stop_min_rounds=stop["minimum_cycles"],
        fraction_fit=1.0,
        fraction_evaluate=1.0,
        min_fit_clients=3,
        min_evaluate_clients=3,
        min_available_clients=3,
        accept_failures=False,
    )
    cycle = 0
    wrapper = V7Shapley(
        strategy,
        SimpleNamespace(current_round=lambda: cycle),
        shapley_sampling_strat=AllSets(),
    )
    proxies = []
    for i in range(3):
        proxy = SimpleNamespace(properties={})
        # Explicit synthetic tags, never signatures or real authentication.
        AuthenticatedClientProperties(
            trainer_address="0x" + f"{i + 1:040x}"
        ).tag_client(proxy)
        proxies.append(proxy)
    arrays = [np.array([], dtype=np.uint8)]
    hashes, predictions = [], []
    for cycle in range(1, bundle.config["comparison-cycles"] + 1):
        wrapper.last_round_parameters = ndarrays_to_parameters(arrays)
        results = []
        for client in reversed(clients):
            values, count, metrics = client.fit(arrays, {})
            results.append(
                (
                    proxies[client.partition_id],
                    FitRes(
                        status=Status(Code.OK, ""),
                        parameters=ndarrays_to_parameters(values),
                        num_examples=count,
                        metrics=metrics,
                    ),
                )
            )
        parameters, _ = wrapper.aggregate_fit(cycle, results, [])
        arrays = parameters_to_ndarrays(parameters)
        strategy.evaluate(cycle, parameters)
        model = xgb.Booster()
        model.load_model(bytearray(strategy.global_model))
        hashes.append(digest(strategy.global_model))
        predictions.append(model.predict(bundle.validation()).tolist())
        if strategy.stopped_early:
            break
    return strategy, tuple(hashes), tuple(predictions)


class RewardRunnerTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name)
        self.bundle = self.root / "inputs"
        self.expected = make_bundle(self.bundle)
        self.identity, self.registry = synthetic_context()
        self.environment = patch.dict(os.environ, {"V7_PHASE_GATEWAY": ""})
        self.environment.start()
        self.addCleanup(self.environment.stop)

    def run_training(self, name="captured", **changes):
        args = dict(
            bundle_root=self.bundle,
            expected_manifest_sha256=self.expected,
            identity=self.identity,
            registry=self.registry,
            output=self.root / name,
        )
        args.update(changes)
        return run_offline(**args)

    def test_successful_rounds_capture_all_three_updates_and_order(self):
        result = self.run_training()
        self.assertIs(result.status, TrainingStatus.SUCCESS_FULL)
        self.assertEqual(result.completed_rounds, 3)
        self.assertEqual(len(result.round_manifests), 3)
        matrix = Bundle(self.bundle, self.expected).validation()
        for round_id, reference in enumerate(result.round_manifests, 1):
            evidence = validate_round_evidence(
                self.root / "captured",
                round_id,
                identity=self.identity,
                expected_run_manifest_sha256=result.run_manifest.sha256,
                expected_round_manifest_sha256=reference.sha256,
                validation_matrix=matrix,
            )
            self.assertEqual(
                tuple((u.agency_id, u.partition_id) for u in evidence.updates),
                tuple(zip(AGENCIES, range(3))),
            )
            self.assertTrue(evidence.completed)
            self.assertTrue(
                all(
                    p.basic_eligible
                    and not p.identity_verified
                    and p.identity_evidence_kind is IdentityEvidenceKind.SIMULATED
                    for p in evidence.participation
                )
            )
        self.assertIsNone(
            validate_round_evidence(
                self.root / "captured", 1, identity=self.identity
            ).starting_model
        )

    def test_reference_v7_models_predictions_history_and_selection_match_exactly(self):
        actual = self.run_training()
        reference, hashes, predictions = ordinary_v7_reference(
            self.bundle, self.expected, self.root / "reference"
        )
        self.assertEqual(actual.round_model_sha256, hashes)
        self.assertEqual(actual.round_predictions, predictions)
        self.assertEqual(actual.final_model, reference.global_model)
        self.assertEqual(actual.best_model, reference.best_model)
        self.assertEqual(actual.best_round, reference.best_round)
        self.assertEqual(actual.completed_rounds, reference.rounds_completed)
        self.assertEqual(actual.validation_history, tuple(reference.history))
        self.assertEqual(
            read_json(actual.final_model), read_json(reference.global_model)
        )

    def test_capture_enabled_disabled_have_identical_training_results(self):
        captured = self.run_training()
        disabled = self.run_training("disabled", capture_evidence=False)
        for field in (
            "final_model",
            "best_model",
            "best_round",
            "completed_rounds",
            "validation_history",
            "round_model_sha256",
            "round_predictions",
        ):
            self.assertEqual(getattr(captured, field), getattr(disabled, field), field)
        self.assertEqual(disabled.round_manifests, ())
        self.assertFalse((self.root / "disabled/rounds").exists())

    def test_identical_inputs_produce_identical_immutable_round_evidence(self):
        first = self.run_training("first")
        second = self.run_training("second")
        self.assertEqual(first.run_manifest, second.run_manifest)
        self.assertEqual(first.round_manifests, second.round_manifests)
        self.assertEqual(
            (self.root / "first/run_result.json").read_bytes(),
            (self.root / "second/run_result.json").read_bytes(),
        )

    def test_pre_round_is_previous_post_round_and_updates_are_only_new_trees(self):
        self.run_training()
        base = self.root / "captured/rounds"
        self.assertFalse((base / "round_000001/starting_model.json").exists())
        for round_id in (2, 3):
            current = base / f"round_{round_id:06d}"
            previous = base / f"round_{round_id - 1:06d}/aggregated_model.json"
            self.assertEqual(
                (current / "starting_model.json").read_bytes(), previous.read_bytes()
            )
        for round_id in (1, 2, 3):
            for i, agency in enumerate(AGENCIES):
                update = read_json(
                    (
                        base / f"round_{round_id:06d}/updates/{i}_{agency}.json"
                    ).read_bytes()
                )
                self.assertEqual(
                    update["learner"]["gradient_booster"]["model"]["iteration_indptr"],
                    [0, 3],
                )

    def test_successful_early_stopping_matches_existing_rule(self):
        early = self.root / "early_inputs"
        expected = make_bundle(early, rounds=5, early_stop=True)
        actual = self.run_training(bundle_root=early, expected_manifest_sha256=expected)
        reference, hashes, _ = ordinary_v7_reference(
            early, expected, self.root / "early_reference"
        )
        self.assertIs(actual.status, TrainingStatus.SUCCESS_EARLY_STOP)
        self.assertEqual(actual.completed_rounds, 2)
        self.assertEqual(actual.round_model_sha256, hashes)
        self.assertEqual(actual.best_round, reference.best_round)

    def test_wrong_client_partition_cannot_change_controller_binding(self):
        from src.client import FlowerClient

        original = FlowerClient.fit

        def wrong(client, arrays, config):
            values, count, metrics = original(client, arrays, config)
            return values, count, {**metrics, "partition_id": 1}

        with (
            patch.object(FlowerClient, "fit", wrong),
            self.assertRaises(RewardValidationError),
        ):
            self.run_training()
        self.assertFalse((self.root / "captured/rounds/round_000001").exists())

    def test_missing_client_update_is_not_a_successful_two_agency_round(self):
        from src.client import FlowerClient

        original = FlowerClient.fit

        def missing(client, arrays, config):
            if client.partition_id == 2:
                return [], 24, {"partition_id": 2}
            return original(client, arrays, config)

        with (
            patch.object(FlowerClient, "fit", missing),
            self.assertRaises(RewardValidationError),
        ):
            self.run_training()
        self.assertFalse((self.root / "captured/run_result.json").exists())
        self.assertEqual(
            read_json((self.root / "captured/run_status.json").read_bytes())["status"],
            "failed",
        )

    def test_interruption_keeps_partial_updates_without_completed_round(self):
        from src.client import FlowerClient

        original = FlowerClient.fit

        def interrupt(client, arrays, config):
            if client.partition_id == 2:
                raise KeyboardInterrupt()
            return original(client, arrays, config)

        with (
            patch.object(FlowerClient, "fit", interrupt),
            self.assertRaises(KeyboardInterrupt),
        ):
            self.run_training()
        partial = self.root / "captured/.staging/round_000001"
        self.assertTrue((partial / "updates/0_calyx.json").exists())
        self.assertTrue((partial / "updates/1_bezero.json").exists())
        self.assertFalse((partial / "manifest.json").exists())
        self.assertFalse((self.root / "captured/rounds/round_000001").exists())
        self.assertEqual(
            read_json((self.root / "captured/run_status.json").read_bytes())["status"],
            "interrupted",
        )

    def test_evidence_write_failure_preserves_prior_round_only(self):
        from src.rewards import evidence

        original = evidence._write_new

        def fail(root, relative, raw):
            if root.name == "round_000002" and relative.endswith("_acceptance.json"):
                raise OSError("synthetic write failure")
            return original(root, relative, raw)

        with patch.object(evidence, "_write_new", fail), self.assertRaises(OSError):
            self.run_training()
        self.assertTrue(
            (self.root / "captured/rounds/round_000001/manifest.json").exists()
        )
        self.assertFalse((self.root / "captured/rounds/round_000002").exists())
        self.assertFalse((self.root / "captured/run_result.json").exists())
        self.assertTrue(
            validate_round_evidence(
                self.root / "captured", 1, identity=self.identity
            ).completed
        )

    def test_network_and_blockchain_functions_are_never_called(self):
        # Import before guarding: the run itself must do no network/signing work.
        import src.v7_runtime  # noqa: F401

        targets = (
            "src.v7_runtime.server_components",
            "src.server._safe_swarm_distribute",
            "src.server._submit_contract_transaction",
            "src.server._get_or_deploy_swarm",
            "src.server.StableDecentralShapleyValueStrategy.close_round",
            "src.v7_runtime.V7Shapley.aggregate_evaluate",
            "src.v7_runtime.V7Shapley.create_coalitions",
            "web3.eth.Eth.send_transaction",
            "web3.eth.Eth.send_raw_transaction",
            "eth_account.Account.sign_transaction",
            "eth_account.Account.sign_message",
            "socket.socket.connect",
            "socket.socket.connect_ex",
            "urllib.request.urlopen",
        )
        with ExitStack() as stack:
            mocks = [
                stack.enter_context(
                    patch(target, side_effect=AssertionError(f"forbidden: {target}"))
                )
                for target in targets
            ]
            self.run_training()
            for mocked in mocks:
                mocked.assert_not_called()

    def test_telemetry_environment_is_rejected_before_execution(self):
        with (
            patch.dict(os.environ, {"V7_PHASE_GATEWAY": "http://must-not-be-called"}),
            self.assertRaises(RewardValidationError),
        ):
            self.run_training()
        self.assertFalse((self.root / "captured").exists())

    def test_input_hash_seed_and_existing_output_are_checked(self):
        for changes in (
            {"expected_manifest_sha256": "0" * 64},
            {"identity": replace(self.identity, seed=123)},
        ):
            with (
                self.subTest(changes=changes),
                self.assertRaises(RewardValidationError),
            ):
                self.run_training(**changes)
        self.run_training()
        with self.assertRaises(RewardValidationError):
            self.run_training()

    def test_unconfigured_identity_is_held_without_fake_authentication(self):
        with self.assertRaisesRegex(RewardValidationError, "participation held"):
            self.run_training(registry=create_registry("unconfigured"))
        self.assertFalse((self.root / "captured").exists())

    def test_final_test_reference_is_not_a_license_to_read_final_test_features(self):
        manifest = read_json((self.bundle / "manifest.json").read_bytes())
        manifest["files"]["locked_final_test.csv"] = "0" * 64
        raw = json_bytes(manifest)
        (self.bundle / "manifest.json").write_bytes(raw)
        with self.assertRaisesRegex(RewardValidationError, "forbidden"):
            self.run_training(expected_manifest_sha256=digest(raw))
        self.assertFalse((self.root / "captured").exists())


if __name__ == "__main__":
    unittest.main()
