"""Temporary synthetic end-to-end readiness gates; never research-seed execution."""

import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from src.rewards.demo import run_demo
from src.rewards.evidence import digest, read_json
from src.rewards.runner import run_offline
from src.rewards.schema import RewardValidationError
from src.rewards.settlement import prepare_settlement
from src.rewards.shapley import AttributionStatus, calculate_shapley, utility_set_sha256
from tests import test_reward_completion as completion_fixtures
from tests import test_reward_guarded_capture_v4 as guarded_fixtures
from tests.test_reward_runner import make_bundle, synthetic_context
from tests.test_reward_shapley import corrupt, game


class AuditWorkflowSmokeTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        guarded_fixtures.GuardedCaptureV4Tests.setUpClass()
        cls.addClassCleanup(guarded_fixtures.GuardedCaptureV4Tests.doClassCleanups)

    def guarded_case(self):
        case = guarded_fixtures.GuardedCaptureV4Tests()
        case.setUp()
        self.addCleanup(case.doCleanups)
        return case

    def completion_case(self, **kwargs):
        case = completion_fixtures.CompletionTests()
        case.setUp()
        self.addCleanup(case.doCleanups)
        result = case.case(**kwargs)
        return case, result

    def test_maximum_round_run_full_pipeline(self):
        report = run_demo().to_dict()
        self.assertTrue(report["nonpayable"])
        self.assertFalse(report["payment_authorized"])
        self.assertEqual(report["result"]["completion"]["status"], "verified_offline")
        self.assertEqual(len(report["result"]["completion"]["executed_round_ids"]), 3)

    def test_early_stopped_run_full_pipeline(self):
        report = run_demo(early_stop=True).to_dict()
        self.assertFalse(report["payment_authorized"])
        self.assertEqual(report["result"]["completion"]["status"], "verified_offline")
        self.assertEqual(len(report["result"]["completion"]["executed_round_ids"]), 2)

    def test_missing_baseline_blocks_capture(self):
        case = self.guarded_case()
        (case.baseline / "run_result.json").unlink()
        with self.assertRaises(FileNotFoundError):
            case.check()
        self.assertFalse(case.attempt.exists())

    def test_wrong_source_pin_blocks_capture(self):
        case = self.guarded_case()
        case.config["source_sha256"]["src/v7_runtime.py"] = "0" * 64
        case.write()
        with self.assertRaisesRegex(RewardValidationError, "source pin changed"):
            case.check()
        self.assertFalse(case.attempt.exists())

    def test_wrong_budget_authorization_blocks_capture(self):
        case = self.guarded_case()
        case.config["prospective_reference"]["sha256"] = "0" * 64
        case.write()
        with self.assertRaises(RewardValidationError):
            case.check()
        self.assertFalse(case.attempt.exists())

    def test_missing_coalition_holds_attribution(self):
        source = game(5)
        invalid = corrupt(source, scores=source.scores[:-1])
        result = calculate_shapley(
            invalid,
            expected_request=source.evidence.request,
            expected_utility_sha256=utility_set_sha256(source),
        )
        self.assertEqual(result.status, AttributionStatus.HELD)
        self.assertFalse(result.efficiency_verified)
        self.assertEqual(result.contributions, ())

    def test_failed_round_four_commit_preserves_staging(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            inputs, output = root / "inputs", root / "captured"
            pin = make_bundle(inputs, rounds=4)
            identity, registry = synthetic_context()
            rename = os.rename

            def fail_round_four(source, destination):
                if Path(source).name == "round_000004":
                    raise PermissionError("synthetic injected commit failure")
                return rename(source, destination)

            with (
                patch("src.rewards.evidence.os.rename", side_effect=fail_round_four),
                patch.dict(os.environ, {"V7_PHASE_GATEWAY": ""}),
            ):
                with self.assertRaises(PermissionError):
                    run_offline(
                        bundle_root=inputs,
                        expected_manifest_sha256=pin,
                        identity=identity,
                        registry=registry,
                        output=output,
                    )
            self.assertTrue((output / ".staging/round_000004/manifest.json").is_file())
            self.assertFalse((output / "rounds/round_000004").exists())
            self.assertEqual(
                read_json((output / "terminal.json").read_bytes())["reason"], "failed"
            )
            self.assertFalse(list(root.rglob("*.sqlite*")))

    def test_incomplete_reward_coverage_blocks_draft(self):
        case, completion = self.completion_case(maximum=3, omit=(2,))
        self.assertFalse(completion.reward_coverage_verified)
        draft = prepare_settlement(
            case.ledger, case.identity, case.adapter, terminal_reference=case.pin
        )
        self.assertEqual(draft.status, "held")
        self.assertIsNone(draft.draft)

    def test_duplicate_allocation_does_not_increase_totals(self):
        case, _ = self.completion_case(maximum=2)
        stored = case.ledger.get_allocation(case.identity, 2)
        before = case.ledger.read_run_snapshot(case.identity)
        self.assertEqual(case.ledger.save_allocation(stored.allocation), stored)
        after = case.ledger.read_run_snapshot(case.identity)
        self.assertEqual(
            [a.content_hash for a in before.allocations],
            [a.content_hash for a in after.allocations],
        )
        self.assertEqual(len(after.allocations), 2)

    def test_missing_terminal_evidence_blocks_settlement(self):
        case, _ = self.completion_case(maximum=2)
        before = (
            digest(case.ledger.path.read_bytes())
            if hasattr(case.ledger, "path")
            else None
        )
        draft = prepare_settlement(case.ledger, case.identity, case.adapter)
        self.assertEqual(draft.status, "held")
        self.assertIsNone(draft.draft)
        if before is not None:
            self.assertEqual(digest(case.ledger.path.read_bytes()), before)
