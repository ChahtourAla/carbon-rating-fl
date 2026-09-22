from __future__ import annotations

import copy
import json
import unittest
from pathlib import Path

from carbon_fl_xgboost.experimental_protocol import ProtocolError, load_and_validate_protocol, validate_protocol

REPO_ROOT = Path(__file__).resolve().parents[2]
PROTOCOL_PATH = REPO_ROOT / "configs" / "experimental_protocol_v1.json"
PROTOCOL_V2_PATH = REPO_ROOT / "configs" / "experimental_protocol_v2.json"


class ExperimentalProtocolTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.protocol = json.loads(PROTOCOL_PATH.read_text(encoding="utf-8"))

    def changed(self) -> dict:
        return copy.deepcopy(self.protocol)

    def test_repository_protocol_is_valid(self) -> None:
        loaded = load_and_validate_protocol(PROTOCOL_PATH, repo_root=REPO_ROOT)
        self.assertEqual(loaded["protocol_id"], "federated_carbon_rating_protocol_v1")

    def test_v2_repository_protocol_is_valid_and_uses_approved_artifacts(self) -> None:
        loaded = load_and_validate_protocol(PROTOCOL_V2_PATH, repo_root=REPO_ROOT)
        self.assertEqual(loaded["protocol_id"], "federated_carbon_rating_protocol_v2")
        self.assertEqual(loaded["dataset"]["human_only_dataset_version"], "human_only_project_dataset_v2")
        self.assertEqual(
            loaded["duplicate_resolution"]["multi_rating_resolution"]["primary_policy"],
            "majority_vote",
        )
        self.assertEqual(loaded["splits"]["configuration_reference"], "configs/project_group_splits_v2.json")

    def test_missing_section_fails(self) -> None:
        protocol = self.changed()
        del protocol["cadt"]
        with self.assertRaises(ProtocolError):
            validate_protocol(protocol)

    def test_wrong_seed_set_fails(self) -> None:
        protocol = self.changed()
        protocol["randomness"]["experiment_seeds"] = [42]
        with self.assertRaises(ProtocolError):
            validate_protocol(protocol)

    def test_wrong_split_seed_set_fails(self) -> None:
        protocol = self.changed()
        protocol["splits"]["split_seeds"] = [42]
        with self.assertRaises(ProtocolError):
            validate_protocol(protocol)

    def test_splits_must_be_common_within_seed(self) -> None:
        protocol = self.changed()
        protocol["splits"]["shared_across_all_models_and_partitions_within_seed"] = False
        with self.assertRaises(ProtocolError):
            validate_protocol(protocol)

    def test_test_tuning_fails(self) -> None:
        protocol = self.changed()
        protocol["splits"]["human_test"]["tuning_allowed"] = True
        with self.assertRaises(ProtocolError):
            validate_protocol(protocol)

    def test_final_test_without_frozen_configuration_fails(self) -> None:
        protocol = self.changed()
        protocol["final_test_access"]["frozen_configuration_required"] = False
        with self.assertRaises(ProtocolError):
            validate_protocol(protocol)

    def test_cadt_in_test_fails(self) -> None:
        protocol = self.changed()
        protocol["cadt"]["allowed_in_human_test"] = True
        with self.assertRaises(ProtocolError):
            validate_protocol(protocol)

    def test_inconsistent_partition_client_count_fails(self) -> None:
        protocol = self.changed()
        protocol["federation"]["controlled_partitions"][1]["client_count"] = 8
        with self.assertRaises(ProtocolError):
            validate_protocol(protocol)

    def test_incomplete_metrics_fail(self) -> None:
        protocol = self.changed()
        protocol["evaluation"]["metrics"].remove("balanced_accuracy")
        with self.assertRaises(ProtocolError):
            validate_protocol(protocol)

    def test_overwriting_outputs_fails(self) -> None:
        protocol = self.changed()
        protocol["outputs"]["reuse_nonempty_directory_allowed"] = True
        with self.assertRaises(ProtocolError):
            validate_protocol(protocol)


if __name__ == "__main__":
    unittest.main()
