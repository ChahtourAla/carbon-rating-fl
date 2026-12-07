"""Analysis gates do not invoke training or touch the real output directory."""

import inspect
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from scripts import analyze_reward_capture as analysis
from src.rewards.schema import RewardValidationError


class AnalysisOrchestrationTests(unittest.TestCase):
    def test_execution_requires_acknowledgement(self):
        with patch.object(analysis, "preflight") as preflight:
            with self.assertRaises(RewardValidationError):
                analysis.analyze(Path("unused"))
            preflight.assert_not_called()

    def test_historical_output_refused(self):
        with self.assertRaises(RewardValidationError):
            analysis.safe_output(Path("artifacts"))

    def test_capture_output_refused(self):
        with self.assertRaises(RewardValidationError):
            analysis.safe_output(analysis.CAPTURE)

    def test_other_attempt_refused(self):
        with tempfile.TemporaryDirectory() as temporary:
            with self.assertRaises(RewardValidationError):
                analysis.safe_output(Path(temporary))

    def test_no_training_call_in_orchestration(self):
        source = inspect.getsource(analysis)
        self.assertNotIn("run_offline(", source)
        self.assertNotIn(".fit(", source)
        self.assertNotIn("xgboost.train(", source)

    def test_no_review_acceptance(self):
        source = inspect.getsource(analysis)
        self.assertNotIn("submit_review", source)
        self.assertNotIn("ReviewStore", source)

    def test_ledger_only_after_complete_stage_a(self):
        source = inspect.getsource(analysis.analyze)
        self.assertLess(
            source.index('"incomplete Stage A"'), source.index("with RewardLedger")
        )
        self.assertLess(
            source.index('"source changed during calculation"'),
            source.index("with RewardLedger"),
        )

    def test_manifest_expected_pin_is_explicit(self):
        self.assertEqual(
            analysis.BUDGET_PIN,
            "8af8a8b0adebd348545b84e15227aeea68d400ab8ae9bd71a9044dea68a932ef",
        )

    def test_preflight_never_calls_training(self):
        with (
            patch.object(
                analysis,
                "safe_output",
                side_effect=RewardValidationError("synthetic blocker"),
            ),
            patch("src.rewards.runner.run_offline") as train,
        ):
            with self.assertRaises(RewardValidationError):
                analysis.preflight(Path("unused"))
            train.assert_not_called()
