import unittest

from src.rewards.reproducibility import prepare_seed_plan
from src.rewards.schema import RewardValidationError


class SeedPlanTests(unittest.TestCase):
    def test_uses_declared_seed_order(self):
        plan = prepare_seed_plan(
            {"seeds": [42, 123, 2026, 777, 1001]}, validated_seeds=(42,)
        )
        self.assertEqual(plan["pending_seeds"], (123, 2026, 777, 1001))
        self.assertFalse(plan["execution_enabled"])

    def test_missing_seeds_not_invented(self):
        with self.assertRaises(RewardValidationError):
            prepare_seed_plan({})

    def test_duplicate_seeds_rejected(self):
        with self.assertRaises(RewardValidationError):
            prepare_seed_plan({"seeds": [42, 42]})

    def test_unverified_seed_not_marked_complete(self):
        with self.assertRaises(RewardValidationError):
            prepare_seed_plan({"seeds": [42]}, validated_seeds=(123,))
