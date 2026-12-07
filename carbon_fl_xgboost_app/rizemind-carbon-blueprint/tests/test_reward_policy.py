from __future__ import annotations

import copy
import json
import subprocess
import sys
import tempfile
import unittest
from dataclasses import FrozenInstanceError, replace
from decimal import Decimal
from pathlib import Path

from src.rewards.policy import load_policy, policy_from_dict, validate_policy
from src.rewards.schema import RewardValidationError

POLICY_PATH = Path(__file__).resolve().parents[1] / "reward_configs/adaptive_v1.json"


class RewardPolicyTests(unittest.TestCase):
    def setUp(self):
        self.data = json.loads(POLICY_PATH.read_text(encoding="utf-8"))
        self.policy = load_policy(POLICY_PATH)

    def test_round1_is_equal_and_has_no_attribution(self):
        self.assertEqual(self.policy.round1.method, "equal_basic")
        self.assertEqual(self.policy.round1.basic_fraction, Decimal("1"))
        self.assertFalse(self.policy.round1.use_shapley)
        self.assertFalse(self.policy.round1.use_contribution_gini)
        self.assertFalse(self.policy.round1.use_adaptive_split)
        self.assertTrue(self.policy.round1.require_successful_round)

    def test_adaptive_metric_bounds_and_population(self):
        adaptive = self.policy.adaptive
        self.assertEqual(adaptive.starts_at_round, 2)
        self.assertEqual(adaptive.contribution_metric, "macro_f1")
        self.assertEqual(adaptive.classes, (0, 1, 2))
        self.assertEqual(adaptive.zero_division, 0)
        self.assertEqual(adaptive.basic_min_fraction, Decimal("0.20"))
        self.assertEqual(adaptive.basic_max_fraction, Decimal("0.40"))
        self.assertEqual(adaptive.contribution_gini_weight, Decimal("0.20"))
        self.assertEqual(adaptive.gini_input, "nonnegative_bonus_scores")
        self.assertEqual(adaptive.gini_population, "basic_eligible_including_zeros")
        self.assertTrue(adaptive.normalized_gini)
        self.assertTrue(adaptive.preserve_signed_contributions)
        self.assertTrue(adaptive.require_all_coalitions)
        self.assertTrue(adaptive.verify_all_agency_predictions)

    def test_negative_and_zero_contributors_keep_basic_eligibility(self):
        self.assertTrue(self.policy.participation.basic_for_zero_contribution)
        self.assertTrue(self.policy.participation.basic_for_negative_contribution)
        self.assertTrue(self.policy.participation.bonus_requires_positive_contribution)
        self.assertEqual(
            self.policy.participation.rejected_or_ineligible_reward, "none"
        )
        self.assertTrue(self.policy.participation.record_zero_negative_history)
        self.assertFalse(self.policy.participation.automatic_penalties)
        self.assertFalse(self.policy.participation.automatic_bans)
        self.assertIsNone(self.policy.participation.consecutive_warning_threshold)

    def test_fallback_retains_eighty_percent_and_does_not_fill_missing_evidence(self):
        fallback = self.policy.fallback
        self.assertEqual(fallback.no_positive_basic_fraction, Decimal("0.20"))
        self.assertEqual(fallback.no_positive_retained_fraction, Decimal("0.80"))
        self.assertEqual(fallback.no_positive_bonus_fraction, Decimal(0))
        self.assertEqual(fallback.contribution_gini_status, "unavailable")
        self.assertEqual(fallback.no_eligible_action, "retain_full_budget")
        self.assertEqual(fallback.missing_evidence_action, "hold")
        self.assertEqual(fallback.applies_from_round, 2)

    def test_no_threshold_and_no_per_round_transfer(self):
        self.assertIsNone(self.policy.adaptive.minimum_contribution_threshold)
        self.assertFalse(self.policy.accounting.transfers_per_round)
        self.assertEqual(
            self.policy.accounting.accumulation_source, "sum_finalized_round_records"
        )
        self.assertEqual(
            self.policy.accounting.round_allocation_status, "finalized_unpaid"
        )
        self.assertTrue(self.policy.accounting.settlement_requires_explicit_approval)
        self.assertTrue(self.policy.accounting.settlement_requires_run_success)
        self.assertTrue(self.policy.accounting.settlement_requires_all_round_rewards)
        self.assertTrue(self.policy.accounting.verified_v7_early_stop_is_success)
        self.assertFalse(self.policy.accounting.merge_failed_run_rewards)

    def test_policy_is_immutable_and_does_not_alias_input_lists(self):
        with self.assertRaises(FrozenInstanceError):
            self.policy.policy_version = "other"
        with self.assertRaises(FrozenInstanceError):
            self.policy.adaptive.starts_at_round = 1
        loaded = policy_from_dict(self.data)
        self.data["adaptive"]["classes"].append(3)
        self.assertEqual(loaded.adaptive.classes, (0, 1, 2))

    def test_other_decimal_precisions_are_supported(self):
        for value in ("1", "0.1", "0.001", "0.0100"):
            with self.subTest(value=value):
                data = copy.deepcopy(self.data)
                data["precision"] = value
                self.assertEqual(policy_from_dict(data).precision, Decimal(value))

    def test_invalid_precision_is_rejected(self):
        for value in (
            "0",
            "-0.01",
            "NaN",
            "Infinity",
            "0.03",
            "2",
            "",
            0.01,
            True,
            None,
        ):
            with self.subTest(value=value):
                data = copy.deepcopy(self.data)
                data["precision"] = value
                with self.assertRaises(RewardValidationError):
                    policy_from_dict(data)

    def test_every_required_setting_must_be_present(self):
        for key in self.data:
            with self.subTest(section=key):
                data = copy.deepcopy(self.data)
                del data[key]
                with self.assertRaises(RewardValidationError):
                    policy_from_dict(data)
        for section in (
            "round1",
            "adaptive",
            "participation",
            "fallback",
            "accounting",
            "operations",
        ):
            for key in self.data[section]:
                with self.subTest(section=section, key=key):
                    data = copy.deepcopy(self.data)
                    del data[section][key]
                    with self.assertRaises(RewardValidationError):
                        policy_from_dict(data)

    def test_unknown_fields_are_rejected(self):
        for section in (None, "adaptive", "operations"):
            with self.subTest(section=section):
                data = copy.deepcopy(self.data)
                (data if section is None else data[section])["unexpected"] = True
                with self.assertRaises(RewardValidationError):
                    policy_from_dict(data)

    def test_conflicting_policy_choices_are_rejected(self):
        mutations = (
            ("round1", "use_shapley", True),
            ("round1", "basic_fraction", "0.20"),
            ("adaptive", "starts_at_round", 1),
            ("adaptive", "contribution_metric", "loss"),
            ("adaptive", "gini_input", "reward_gini"),
            ("adaptive", "basic_max_fraction", "0.50"),
            ("adaptive", "minimum_contribution_threshold", "0.00001"),
            ("adaptive", "classes", [False, 1, 2]),
            ("participation", "basic_for_negative_contribution", False),
            ("participation", "automatic_bans", True),
            ("fallback", "no_positive_retained_fraction", "0.70"),
            ("fallback", "contribution_gini_status", "zero"),
            ("fallback", "missing_evidence_action", "fallback"),
            ("accounting", "settlement_requires_run_success", False),
            ("accounting", "accumulation_source", "mutable_balance"),
            ("accounting", "transfers_per_round", True),
        )
        for section, key, value in mutations:
            with self.subTest(section=section, key=key):
                data = copy.deepcopy(self.data)
                data[section][key] = value
                with self.assertRaises(RewardValidationError):
                    policy_from_dict(data)

    def test_boolean_integer_and_decimal_types_are_strict(self):
        for section, key, value in (
            ("round1", "use_shapley", 0),
            ("adaptive", "starts_at_round", 2.0),
            ("adaptive", "zero_division", False),
            ("adaptive", "normalized_gini", 1),
            ("adaptive", "basic_min_fraction", 0.2),
        ):
            with self.subTest(key=key):
                data = copy.deepcopy(self.data)
                data[section][key] = value
                with self.assertRaises(RewardValidationError):
                    policy_from_dict(data)

    def test_warning_threshold_is_optional_and_never_a_penalty(self):
        self.data["participation"]["consecutive_warning_threshold"] = 3
        policy = policy_from_dict(self.data)
        self.assertEqual(policy.participation.consecutive_warning_threshold, 3)
        self.assertFalse(policy.participation.automatic_penalties)
        for value in (0, -1, True, "3", 2.5):
            with self.subTest(value=value):
                self.data["participation"]["consecutive_warning_threshold"] = value
                with self.assertRaises(RewardValidationError):
                    policy_from_dict(self.data)

    def test_all_real_payment_settings_remain_disabled(self):
        for key, original in self.data["operations"].items():
            with self.subTest(key=key):
                data = copy.deepcopy(self.data)
                data["operations"][key] = (
                    True if type(original) is bool else "configured"
                )
                with self.assertRaises(RewardValidationError):
                    policy_from_dict(data)

    def test_direct_dataclass_construction_is_validated_too(self):
        with self.assertRaises(RewardValidationError):
            replace(
                self.policy, adaptive=replace(self.policy.adaptive, starts_at_round=1)
            )
        with self.assertRaises(RewardValidationError):
            replace(
                self.policy,
                operations=replace(self.policy.operations, blockchain_execution=True),
            )
        validate_policy(self.policy)

    def test_duplicate_agency_configuration_is_rejected(self):
        self.data["registered_agencies"] = ["calyx", "calyx", "sylvera"]
        with self.assertRaises(RewardValidationError):
            policy_from_dict(self.data)

    def test_malformed_duplicate_or_nonfinite_json_is_rejected(self):
        for payload in ('{"policy_version":', '{"x":1,"x":2}', '{"x":NaN}', "[]"):
            with self.subTest(payload=payload), tempfile.TemporaryDirectory() as tmp:
                path = Path(tmp) / "policy.json"
                path.write_text(payload, encoding="utf-8")
                with self.assertRaises(RewardValidationError):
                    load_policy(path)

    def test_import_and_load_do_not_import_training_or_network_packages(self):
        script = """
import sys
from src.rewards import load_policy
load_policy(sys.argv[1])
for name in ('src.server', 'src.client', 'src.v7_runtime', 'sqlite3',
             'xgboost', 'flwr', 'web3', 'rizemind', 'socket'):
    assert name not in sys.modules, name
"""
        result = subprocess.run(
            [sys.executable, "-c", script, str(POLICY_PATH)],
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(result.returncode, 0, result.stderr)


if __name__ == "__main__":
    unittest.main()
