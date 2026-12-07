"""Synthetic low-data sampling checks; never execute training or attribution."""

import copy
import hashlib
import unittest
from collections import Counter
from fractions import Fraction
from unittest.mock import patch

from scripts import sylvera_restriction_v1 as original
from scripts import sylvera_restriction_v2 as low
from src.rewards.schema import RewardValidationError


def fixture(n=600):
    return [
        dict(
            project_group_id=f"p{i}",
            split="train",
            agency_name="sylvera",
            y_encoded=str(i % 3),
            has_human_rating=str(i % 2),
            has_cadt_predicted=str(1 - i % 2),
            label_source_type=str(i % 2),
            sample_weight="0.75",
            feature=str(i),
        )
        for i in range(n)
    ]


class LowDataTests(unittest.TestCase):
    def test_conditions_and_version_are_distinct(self):
        self.assertEqual(
            low.RATIOS, dict(ten_percent=Fraction(1, 10), five_percent=Fraction(1, 20))
        )
        self.assertNotEqual(low.EXPERIMENT, original.EXPERIMENT)
        self.assertEqual(
            original.RATIOS, dict(moderate=Fraction(1, 2), strong=Fraction(1, 4))
        )

    def test_exact_floor_project_counts(self):
        selected = low.nested_groups(fixture(607), 42)
        self.assertEqual(len(selected["ten_percent"]), 60)
        self.assertEqual(len(selected["five_percent"]), 30)

    def test_nesting_in_original_quarter(self):
        for seed in low.SEEDS:
            with self.subTest(seed=seed):
                rows = fixture()
                new, old = (
                    low.nested_groups(rows, seed),
                    original.nested_groups(rows, seed),
                )
                self.assertLess(new["five_percent"], new["ten_percent"])
                self.assertLess(new["ten_percent"], old["strong"])

    def test_preserves_original_hash_order(self):
        rows = fixture()
        selected = low.nested_groups(rows, 42)["five_percent"]
        expected = set()
        for key in {low.stratum(r) for r in rows}:
            values = sorted(
                (r["project_group_id"] for r in rows if low.stratum(r) == key),
                key=lambda g: hashlib.sha256(
                    f"sylvera_data_restriction_v1:42:{g}".encode()
                ).hexdigest(),
            )
            expected.update(values[:5])
        self.assertEqual(selected, expected)

    def test_input_order_independence(self):
        self.assertEqual(
            low.nested_groups(fixture(), 123), low.nested_groups(fixture()[::-1], 123)
        )

    def test_seed_changes_membership(self):
        self.assertNotEqual(
            low.nested_groups(fixture(), 42), low.nested_groups(fixture(), 123)
        )

    def test_project_duplicates_kept_together(self):
        rows = fixture()
        rows += copy.deepcopy(rows)
        selected = low.nested_groups(rows, 777)["five_percent"]
        kept = [r for r in rows if r["project_group_id"] in selected]
        self.assertEqual(len(kept), 60)
        self.assertTrue(
            all(n == 2 for n in Counter(r["project_group_id"] for r in kept).values())
        )

    def test_strata_preserved_and_hamilton_quota(self):
        rows = fixture(607)
        counts = Counter(low.stratum(r) for r in rows)
        for name, groups in low.nested_groups(rows, 1001).items():
            kept = Counter(
                low.stratum(r) for r in rows if r["project_group_id"] in groups
            )
            self.assertEqual(set(kept), set(counts))
            self.assertTrue(
                all(abs(kept[k] - counts[k] * low.RATIOS[name]) < 1 for k in counts)
            )

    def test_no_silent_minimum_one_adjustment(self):
        with self.assertRaisesRegex(
            RewardValidationError, "entire class/source stratum"
        ):
            low.nested_groups(fixture(60), 42)

    def test_wrong_seed_rejected(self):
        for seed in (2026, True, "42"):
            with self.assertRaises(RewardValidationError):
                low.nested_groups(fixture(), seed)

    def test_rows_weights_and_order_remain_original(self):
        rows = fixture()
        before = copy.deepcopy(rows)
        selected = low.nested_groups(rows, 42)["ten_percent"]
        kept = [r for r in rows if r["project_group_id"] in selected]
        self.assertEqual(rows, before)
        self.assertEqual(
            [r["feature"] for r in kept], sorted((r["feature"] for r in kept), key=int)
        )
        self.assertTrue(all(r["sample_weight"] == "0.75" for r in kept))

    def test_preparation_cli_cannot_execute_training(self):
        with patch("sys.argv", ["low_data", "--execute-approved-baseline"]):
            with self.assertRaises(SystemExit):
                low.main()


if __name__ == "__main__":
    unittest.main()
