"""Approved minimum-one protocol; synthetic data only, historical rules unchanged."""

import copy
import unittest
from fractions import Fraction
from unittest.mock import patch

from scripts import agency_data_restriction_v1 as original
from scripts import agency_data_restriction_v2 as revised
from src.rewards.schema import RewardValidationError
from tests import test_reward_agency_data_restriction as previous


class MinimumOneSamplingTests(previous.AgencySamplingTests):
    def setUp(self):
        self.enterContext(patch.object(previous, "tool", revised))

    def test_no_implicit_minimum_one_adjustment(self):
        # Explicitly approved v2 retains the rare stratum; v1 still refuses it.
        data = previous.rows("calyx")
        data.append(
            {**data[0], "project_group_id": "rare", "label_source_type": "rare"}
        )
        result = revised.nested_groups(data, 42, agency="calyx")
        for condition, selected in result.items():
            self.assertIn("rare", selected)
            self.assertEqual(
                len(selected),
                len(data)
                * revised.RATIOS[condition].numerator
                // revised.RATIOS[condition].denominator,
            )
        with self.assertRaises(RewardValidationError):
            original.nested_groups(data, 42, agency="calyx")

    def test_valid_condition_can_be_checked_independently(self):
        data = previous.rows("calyx")
        data += [
            {**data[0], "project_group_id": f"rare{i}", "label_source_type": "rare"}
            for i in range(2)
        ]
        result = revised.nested_groups(data, 42, agency="calyx")
        for condition in revised.RATIOS:
            self.assertEqual(
                result[condition],
                revised.nested_groups(
                    data, 42, agency="calyx", conditions=(condition,)
                )[condition],
            )
            self.assertEqual(len(result[condition] & {"rare0", "rare1"}), 1)


class MinimumOneBundleTests(previous.AgencyBundleTests):
    def setUp(self):
        self.enterContext(patch.object(previous, "tool", revised))
        super().setUp()


class BoundedQuotaTests(unittest.TestCase):
    def test_zero_filled_without_changing_total(self):
        sizes = {"a": 220, "b": 201, "c": 60, "d": 812, "rare": 2}
        for ratio in revised.RATIOS.values():
            bounded, hamilton = revised.project_quotas(sizes, ratio)
            self.assertEqual(
                sum(bounded.values()),
                sum(sizes.values()) * ratio.numerator // ratio.denominator,
            )
            self.assertGreaterEqual(min(bounded.values()), 1)
            self.assertEqual(sum(bounded[k] - hamilton[k] for k in sizes), 0)
            if ratio <= Fraction(1, 4):
                self.assertEqual(bounded["rare"], 1)
                self.assertEqual(hamilton["rare"], 0)
                self.assertEqual(sum(abs(bounded[k] - hamilton[k]) for k in sizes), 2)

    def test_original_hamilton_unchanged_when_already_positive(self):
        for ratio in revised.RATIOS.values():
            bounded, hamilton = revised.project_quotas(
                {"a": 100, "b": 150, "c": 250}, ratio
            )
            self.assertEqual(bounded, hamilton)

    def test_order_invariant_donation(self):
        sizes = {"a": 201, "b": 220, "rare": 2, "d": 812, "c": 60}
        self.assertEqual(
            revised.project_quotas(sizes, Fraction(1, 20)),
            revised.project_quotas(
                dict(reversed(list(sizes.items()))), Fraction(1, 20)
            ),
        )

    def test_infeasible_requested_total_rejected(self):
        with self.assertRaisesRegex(
            RewardValidationError, "cannot retain every stratum"
        ):
            revised.project_quotas({"a": 1, "b": 1, "c": 1}, Fraction(1, 20))

    def test_invalid_sizes_and_ratios_rejected(self):
        for sizes in ({}, {"a": 0}, {"a": -1}, {"a": True}, {"a": 1.5}):
            with self.assertRaises(RewardValidationError):
                revised.project_quotas(sizes, Fraction(1, 2))
        for ratio in (0.5, Fraction(0), Fraction(1), Fraction(-1)):
            with self.assertRaises(RewardValidationError):
                revised.project_quotas({"a": 100}, ratio)

    def test_selection_does_not_mutate_inputs(self):
        data = previous.rows("bezero")
        before = copy.deepcopy(data)
        revised.nested_groups(data, 42, agency="bezero")
        self.assertEqual(data, before)

    def test_explicit_distinct_experiment_and_protocol(self):
        self.assertNotEqual(revised.EXPERIMENT, original.EXPERIMENT)
        self.assertNotEqual(revised.VERSION, original.VERSION)


if __name__ == "__main__":
    unittest.main()
