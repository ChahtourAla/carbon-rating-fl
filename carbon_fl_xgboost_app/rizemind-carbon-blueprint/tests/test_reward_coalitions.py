import os
import shutil
import tempfile
import unittest
from contextlib import ExitStack
from dataclasses import FrozenInstanceError, replace
from pathlib import Path
from unittest.mock import patch

import numpy as np
import xgboost as xgb

from src.rewards.coalitions import (
    COALITIONS,
    CoalitionStatus,
    build_coalition_model,
    reconstruct_coalitions,
)
from src.rewards.evidence import digest, json_bytes, model_metadata, read_json
from src.rewards.runner import run_offline
from src.rewards.schema import RewardValidationError
from src.v7_bundle import Bundle
from tests.test_reward_runner import make_bundle, synthetic_context


class RewardCoalitionTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.temporary = tempfile.TemporaryDirectory()
        root = Path(cls.temporary.name)
        cls.bundle = root / "inputs"
        cls.pin = make_bundle(cls.bundle, rounds=3)
        cls.identity, cls.registry = synthetic_context()
        cls.original = root / "original"
        with patch.dict(os.environ, {"V7_PHASE_GATEWAY": ""}):
            cls.training_result = run_offline(
                bundle_root=cls.bundle,
                expected_manifest_sha256=cls.pin,
                identity=cls.identity,
                registry=cls.registry,
                output=cls.original,
            )
        cls.matrix = Bundle(cls.bundle, cls.pin).validation()

    @classmethod
    def tearDownClass(cls):
        cls.temporary.cleanup()

    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name) / "copy"
        shutil.copytree(self.original, self.root)
        self.directory = self.root / "rounds/round_000002"

    def reconstruct(self, round_id=2, **changes):
        args = dict(
            evidence_root=self.root,
            identity=self.identity,
            registry=self.registry,
            round_id=round_id,
            expected_run_manifest_sha256=self.training_result.run_manifest.sha256,
            expected_round_manifest_sha256=self.training_result.round_manifests[
                round_id - 1
            ].sha256,
        )
        args.update(changes)
        return reconstruct_coalitions(**args)

    def raw_inputs(self):
        start = (self.directory / "starting_model.json").read_bytes()
        updates = tuple(
            (a, (self.directory / f"updates/{p}_{a}.json").read_bytes())
            for a, p in (("calyx", 0), ("bezero", 1), ("sylvera", 2))
        )
        return start, updates

    def assert_held(self, **changes):
        result = self.reconstruct(**changes)
        self.assertIs(result.status, CoalitionStatus.HELD)
        self.assertEqual(result.models, ())
        self.assertTrue(result.failure_reason)

    def test_exactly_eight_unique_canonical_coalitions(self):
        result = self.reconstruct()
        self.assertIs(result.status, CoalitionStatus.VERIFIED)
        self.assertEqual(tuple(m.agency_ids for m in result.models), COALITIONS)
        self.assertEqual(
            [m.coalition_id for m in result.models],
            [
                "empty",
                "calyx",
                "bezero",
                "sylvera",
                "calyx+bezero",
                "calyx+sylvera",
                "bezero+sylvera",
                "calyx+bezero+sylvera",
            ],
        )
        self.assertEqual(len(set(m.coalition_id for m in result.models)), 8)

    def test_all_tree_slices_and_start_prefix_exactly_once(self):
        start, updates = self.raw_inputs()
        start_model = read_json(start)["learner"]["gradient_booster"]["model"]
        sources = {
            a: read_json(raw)["learner"]["gradient_booster"]["model"]["trees"]
            for a, raw in updates
        }
        for coalition in self.reconstruct().models:
            with self.subTest(coalition=coalition.coalition_id):
                actual = read_json(coalition.model)["learner"]["gradient_booster"][
                    "model"
                ]
                expected = list(start_model["trees"])
                for agency in coalition.agency_ids:
                    for tree in sources[agency]:
                        expected.append({**tree, "id": len(expected)})
                self.assertEqual(actual["trees"], expected)
                self.assertEqual(coalition.metadata["num_trees"], len(expected))
                self.assertEqual(
                    actual["iteration_indptr"], list(range(0, len(expected) + 1, 3))
                )
                self.assertEqual(actual["tree_info"], [0, 1, 2] * (len(expected) // 3))

    def test_empty_bytes_metadata_and_predictions_exact(self):
        start, _ = self.raw_inputs()
        empty = self.reconstruct().models[0]
        self.assertEqual(empty.model, start)
        self.assertEqual(empty.metadata, model_metadata(start))
        left, right = xgb.Booster(), xgb.Booster()
        left.load_model(bytearray(start))
        right.load_model(bytearray(empty.model))
        np.testing.assert_array_equal(
            left.predict(self.matrix), right.predict(self.matrix)
        )

    def test_full_exact_v7_bytes_metadata_and_predictions(self):
        for round_id in (2, 3):
            with self.subTest(round_id=round_id):
                models = self.reconstruct(round_id).models
                raw = (
                    self.root / f"rounds/round_{round_id:06d}/aggregated_model.json"
                ).read_bytes()
                self.assertEqual(models[-1].model, raw)
                self.assertEqual(models[-1].metadata, model_metadata(raw))
                booster = xgb.Booster()
                booster.load_model(bytearray(models[-1].model))
                np.testing.assert_array_equal(
                    booster.predict(self.matrix),
                    self.training_result.round_predictions[round_id - 1],
                )

    def test_actual_previous_round_not_selected_model(self):
        for r in (2, 3):
            self.assertEqual(
                self.reconstruct(r).models[0].model,
                (
                    self.root / f"rounds/round_{r - 1:06d}/aggregated_model.json"
                ).read_bytes(),
            )
        (self.root / "selected_model.json").write_bytes(b"not used")
        self.assertIs(self.reconstruct().status, CoalitionStatus.VERIFIED)

    def test_arrival_order_and_member_order_do_not_change_models(self):
        start, updates = self.raw_inputs()
        for members in COALITIONS:
            self.assertEqual(
                build_coalition_model(start, updates, members),
                build_coalition_model(
                    start, tuple(reversed(updates)), tuple(reversed(members))
                ),
            )

    def test_duplicate_or_unknown_members_rejected(self):
        start, updates = self.raw_inputs()
        for members in (("calyx", "calyx"), ("calyx-1",), ("unknown",)):
            with (
                self.subTest(members=members),
                self.assertRaises(RewardValidationError),
            ):
                build_coalition_model(start, updates, members)

    def test_duplicate_or_unknown_update_entries_rejected(self):
        start, updates = self.raw_inputs()
        for entries in (
            updates + (updates[0],),
            updates + (("calyx-1", updates[0][1]),),
        ):
            with self.assertRaises(RewardValidationError):
                build_coalition_model(start, entries, ("calyx",))

    def test_missing_selected_update_rejected(self):
        start, updates = self.raw_inputs()
        with self.assertRaises(RewardValidationError):
            build_coalition_model(start, updates[:1], ("sylvera",))

    def test_round1_is_not_applicable(self):
        with self.assertRaises(RewardValidationError):
            self.reconstruct(1)

    def test_missing_start_holds(self):
        (self.directory / "starting_model.json").unlink()
        self.assert_held()

    def test_incomplete_or_missing_manifest_holds(self):
        path = self.directory / "manifest.json"
        manifest = read_json(path.read_bytes())
        manifest["status"] = "incomplete"
        raw = json_bytes(manifest)
        path.write_bytes(raw)
        self.assert_held(expected_round_manifest_sha256=digest(raw))
        path.unlink()
        self.assert_held()

    def test_duplicate_update_evidence_holds(self):
        path = self.directory / "manifest.json"
        manifest = read_json(path.read_bytes())
        manifest["updates"].append(manifest["updates"][0])
        raw = json_bytes(manifest)
        path.write_bytes(raw)
        self.assert_held(expected_round_manifest_sha256=digest(raw))

    def test_missing_controller_identity_holds(self):
        (self.directory / "updates/0_calyx_identity.json").unlink()
        self.assert_held()

    def test_changed_previous_round_model_holds(self):
        (self.root / "rounds/round_000001/aggregated_model.json").write_bytes(b"{}")
        self.assert_held()

    def test_wrong_policy_reference_holds(self):
        from decimal import Decimal

        from src.rewards.policy import load_policy

        policy = load_policy(
            Path(__file__).resolve().parents[1] / "reward_configs/adaptive_v1.json"
        )
        self.assert_held(policy=replace(policy, precision=Decimal("0.001")))
        with self.assertRaises(RewardValidationError):
            self.reconstruct(identity=replace(self.identity, policy_version="wrong"))

    def test_all_subsets_load_and_predict_without_scoring(self):
        for coalition in self.reconstruct().models:
            with self.subTest(coalition=coalition.coalition_id):
                model = xgb.Booster()
                model.load_model(bytearray(coalition.model))
                predictions = model.predict(self.matrix)
                self.assertEqual(predictions.shape, (self.matrix.num_row(), 3))
                self.assertTrue(np.isfinite(predictions).all())

    def test_missing_update_holds(self):
        (self.directory / "updates/1_bezero.json").unlink()
        self.assert_held()

    def test_modified_update_holds(self):
        (self.directory / "updates/1_bezero.json").write_bytes(b"{}")
        self.assert_held()

    def test_modified_start_holds(self):
        (self.directory / "starting_model.json").write_bytes(b"{}")
        self.assert_held()

    def test_modified_post_model_holds(self):
        (self.directory / "aggregated_model.json").write_bytes(b"{}")
        self.assert_held()

    def test_wrong_hash_pins_hold(self):
        self.assert_held(expected_run_manifest_sha256="0" * 64)
        self.assert_held(expected_round_manifest_sha256="0" * 64)

    def test_wrong_run_and_scope_hold(self):
        self.assert_held(identity=replace(self.identity, run_id="other"))
        from src.rewards.schema import CalculationScope

        self.assert_held(
            identity=replace(self.identity, scope=CalculationScope.COMPARISON)
        )

    def test_wrong_round_update_reference_holds(self):
        path = self.directory / "manifest.json"
        manifest = read_json(path.read_bytes())
        manifest["updates"][0]["round_id"] = 3
        raw = json_bytes(manifest)
        path.write_bytes(raw)
        self.assert_held(expected_round_manifest_sha256=digest(raw))

    def test_wrong_registry_holds(self):
        self.assert_held(registry=replace(self.registry, registry_version="wrong"))

    def test_unsupported_and_incompatible_metadata_rejected(self):
        start, updates = self.raw_inputs()
        for change in ("version", "score", "classes", "pointers"):
            raw = read_json(updates[0][1])
            if change == "version":
                raw["version"] = [2, 0, 0]
            elif change == "score":
                raw["learner"]["learner_model_param"]["base_score"] = "[0.1,0.2,0.3]"
            elif change == "classes":
                raw["learner"]["gradient_booster"]["model"]["tree_info"][0] = 2
            else:
                raw["learner"]["gradient_booster"]["model"]["iteration_indptr"] = [0, 1]
            with self.subTest(change=change), self.assertRaises(RewardValidationError):
                build_coalition_model(start, (("calyx", json_bytes(raw)),), ("calyx",))

    def test_deterministic_immutable_results(self):
        a, b = self.reconstruct(), self.reconstruct()
        self.assertEqual(a, b)
        with self.assertRaises(FrozenInstanceError):
            a.models = ()
        metadata = a.models[0].metadata
        metadata["iteration_indptr"].clear()
        self.assertTrue(a.models[0].metadata["iteration_indptr"])

    def test_reconstruction_mismatch_cannot_be_verified(self):
        from src.multiclass_fedxgb_bagging import _aggregate_multiclass_bagging

        calls = 0

        def damaged(start, update):
            nonlocal calls
            calls += 1
            raw = _aggregate_multiclass_bagging(start, update)
            # Evidence verification's first three calls are unchanged.
            if calls > 3:
                data = read_json(raw)
                data["learner"]["attributes"]["unexpected"] = "changed"
                return json_bytes(data)
            return raw

        with patch(
            "src.multiclass_fedxgb_bagging._aggregate_multiclass_bagging",
            side_effect=damaged,
        ):
            self.assert_held()

    def test_no_training_scoring_blockchain_dataset_reads_or_writes(self):
        before = {
            p.relative_to(self.root): p.read_bytes()
            for p in self.root.rglob("*")
            if p.is_file()
        }
        targets = (
            "xgboost.train",
            "src.client.FlowerClient.fit",
            "src.task.local_boost_and_slice",
            "src.task.evaluate_booster",
            "pandas.read_csv",
            "joblib.load",
            "src.v7_runtime.server_components",
            "src.v7_runtime.V7Shapley.close_round",
            "src.v7_runtime.V7Shapley.create_coalitions",
            "src.server._safe_swarm_distribute",
            "src.server._submit_contract_transaction",
            "src.server._get_or_deploy_swarm",
            "web3.eth.Eth.send_transaction",
            "web3.eth.Eth.send_raw_transaction",
            "eth_account.Account.sign_transaction",
            "eth_account.Account.sign_message",
            "socket.socket.connect",
            "socket.socket.connect_ex",
            "urllib.request.urlopen",
        )
        with ExitStack() as stack:
            guards = [
                stack.enter_context(
                    patch(t, side_effect=AssertionError("forbidden: " + t))
                )
                for t in targets
            ]
            self.assertIs(self.reconstruct().status, CoalitionStatus.VERIFIED)
            for guard in guards:
                guard.assert_not_called()
        after = {
            p.relative_to(self.root): p.read_bytes()
            for p in self.root.rglob("*")
            if p.is_file()
        }
        self.assertEqual(before, after)
