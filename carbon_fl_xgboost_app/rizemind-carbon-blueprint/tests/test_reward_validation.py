"""Final checkpoint tests; real research training is never part of unit discovery."""

import unittest
from types import SimpleNamespace

from src.rewards.demo import run_demo
from src.rewards.schema import RewardValidationError
from src.rewards.validation import verify_training_parity


class ParityTests(unittest.TestCase):
    def fixture(self):
        return SimpleNamespace(
            status="success_full",
            completed_rounds=2,
            best_round=1,
            final_model=b"final",
            best_model=b"best",
            validation_history=(1,),
            round_model_sha256=("one", "two"),
            round_predictions=((1, 2),),
        )

    def test_exact_parity(self):
        self.assertEqual(len(verify_training_parity(self.fixture(), self.fixture())), 8)

    def test_each_training_difference_is_rejected(self):
        for name in vars(self.fixture()):
            with self.subTest(name=name):
                changed = self.fixture()
                setattr(changed, name, None)
                with self.assertRaises(RewardValidationError):
                    verify_training_parity(self.fixture(), changed)


class EndToEndTests(unittest.TestCase):
    def test_genuine_normal_pipeline(self):
        report = run_demo().to_dict()
        self.assertTrue(report["nonpayable"])
        self.assertFalse(report["payment_authorized"])
        self.assertEqual(report["result"]["completion"]["status"], "verified_offline")
        self.assertIn("No decision", report["result"]["review"])

    def test_genuine_early_stop_pipeline(self):
        report = run_demo(early_stop=True).to_dict()
        result = report["result"]
        self.assertEqual(result["completion"]["status"], "verified_offline")
        self.assertEqual(len(result["completion"]["executed_round_ids"]), 2)
        self.assertFalse(report["payment_authorized"])

    def test_report_determinism(self):
        from src.rewards.reporting import render

        first, second = run_demo(), run_demo()
        self.assertEqual(render(first, "json"), render(first, "json"))
        left, right = first.to_dict(), second.to_dict()
        # Independent databases have distinct timestamped audit histories. Keep
        # their source identities; compare all calculated outcomes separately.
        for body in (left, right):
            body.pop("result_content_sha256")
            body["result"]["fairness"].pop("audit_snapshot_sha256")
            body["result"]["comparison"]["report"]["source"].pop(
                "audit_snapshot_sha256"
            )
        self.assertEqual(left, right)
