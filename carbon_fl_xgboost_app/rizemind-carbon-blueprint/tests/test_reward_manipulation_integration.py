"""Actual workflow gates exercised only against disposable synthetic resources."""

import unittest
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from fractions import Fraction as F
from threading import Barrier

from src.rewards.accumulation import accumulate_unpaid
from src.rewards.approval import ReviewStore, inspect_review, submit_review
from src.rewards.comparison import compare_policies
from src.rewards.fairness import analyze_fairness
from src.rewards.framework import ParticipantRegistry
from src.rewards.manipulation import (
    ManipulationReport,
    WorkflowObservation,
    probe_ledger_replay,
    probe_participation,
    probe_review_state,
    probe_settlement,
    wallet_boundary,
)
from src.rewards.schema import RewardValidationError
from src.rewards.storage import RewardLedger
from tests.test_reward_accumulation import adaptive, initial
from tests.test_reward_approval import action_for, policy, submit
from tests.test_reward_framework import observations, registry_for
from tests.test_reward_settlement import make_case, prepare


class WorkflowManipulationTests(unittest.TestCase):
    def fixture(self, **kwargs):
        kwargs.setdefault("maximum", 2)
        helper, _ = make_case(self, **kwargs)
        return helper

    def blocked_submission(self, entries):
        registry = registry_for(3)
        result = probe_participation(registry, 2, entries)
        self.assertEqual(result.outcome, "blocked_by_validation", result)
        self.assertTrue(result.observations)

    def test_identical_submission(self):
        registry = registry_for(3)
        entries = observations(registry, 2)
        result = probe_participation(registry, 2, entries + (entries[0],))
        self.assertEqual(result.outcome, "not_observed")
        self.assertIn("3 canonical slots", result.observations[0])

    def test_conflicting_submission(self):
        registry = registry_for(3)
        entries = observations(registry, 2)
        self.blocked_submission(entries + (replace(entries[0], basic_eligible=False),))

    def test_missing_participant(self):
        registry = registry_for(3)
        self.blocked_submission(observations(registry, 2)[:-1])

    def test_wrong_round(self):
        self.blocked_submission(observations(registry_for(3), 3))

    def test_stale_late_submission(self):
        # A prior-round update is rejected; no invented wall-clock deadline.
        self.blocked_submission(observations(registry_for(3), 1))

    def test_cross_run_submission(self):
        registry = registry_for(3)
        other = replace(registry, identity=replace(registry.identity, run_id="other"))
        self.blocked_submission(observations(other, 2))

    def test_wrong_identity(self):
        entries = observations(registry_for(3), 2)
        self.blocked_submission(
            (replace(entries[0], observed_identity="impostor"),) + entries[1:]
        )

    def test_missing_controller_identity(self):
        entries = observations(registry_for(3), 2)
        self.blocked_submission(
            (replace(entries[0], identity_reference=None),) + entries[1:]
        )

    def test_unknown_alias(self):
        entries = observations(registry_for(3), 2)
        self.blocked_submission(
            (replace(entries[0], participant_id="alias"),) + entries[1:]
        )

    def test_duplicate_registration_id(self):
        registry = registry_for(3)
        with self.assertRaises(RewardValidationError):
            replace(
                registry,
                participants=registry.participants + (registry.participants[0],),
            )

    def test_duplicate_declared_identity(self):
        registry = registry_for(3)
        first, second, third = registry.participants
        with self.assertRaises(RewardValidationError):
            ParticipantRegistry(
                registry.identity,
                registry.registry_version,
                (
                    first,
                    replace(second, expected_identity=first.expected_identity),
                    third,
                ),
            )

    def test_duplicate_client_slot(self):
        registry = registry_for(3)
        first, second, third = registry.participants
        with self.assertRaises(RewardValidationError):
            replace(
                registry,
                participants=(first, replace(second, client_id=first.client_id), third),
            )

    def test_submission_order(self):
        registry = registry_for(5)
        entries = observations(registry, 2)
        self.assertEqual(
            probe_participation(registry, 2, entries),
            probe_participation(registry, 2, entries[::-1]),
        )

    def test_replay_retry_restart_and_conflict(self):
        registry = registry_for(5)
        result = probe_ledger_replay(
            (initial(registry), adaptive(registry)),
            conflicting=adaptive(registry, budget=9999),
        )
        self.assertEqual(result.outcome, "blocked_by_storage_constraint")
        self.assertIn("restart preserved", result.observations[1])

    def test_replay_separate_runs_rejected(self):
        registry = registry_for(2)
        other = registry_for(2, replace(registry.identity, run_id="different_attempt"))
        with self.assertRaisesRegex(RewardValidationError, "cross-run"):
            probe_ledger_replay((initial(registry), adaptive(other)))

    def test_failed_gate_and_preserved_accrual(self):
        helper = self.fixture(maximum=5, rounds=2, reason="failed")
        before = accumulate_unpaid(helper.ledger, helper.identity)
        result = probe_settlement(
            helper.ledger,
            helper.identity,
            helper.adapter,
            terminal_reference=helper.pin,
        )
        self.assertEqual(result.outcome, "blocked_by_completion_gate")
        self.assertEqual(accumulate_unpaid(helper.ledger, helper.identity), before)

    def test_interrupted_gate(self):
        helper = self.fixture(maximum=5, rounds=2, reason="interrupted")
        self.assertEqual(
            probe_settlement(
                helper.ledger,
                helper.identity,
                helper.adapter,
                terminal_reference=helper.pin,
            ).outcome,
            "blocked_by_completion_gate",
        )

    def test_missing_terminal_gate(self):
        helper = self.fixture()
        self.assertEqual(
            probe_settlement(helper.ledger, helper.identity, helper.adapter).outcome,
            "blocked_by_completion_gate",
        )

    def test_unknown_termination_gate(self):
        helper = self.fixture(maximum=5, rounds=2, reason="unknown")
        result = probe_settlement(
            helper.ledger,
            helper.identity,
            helper.adapter,
            terminal_reference=helper.pin,
        )
        self.assertEqual(result.outcome, "blocked_by_completion_gate")

    def test_false_early_stop_before_required_streak(self):
        helper = self.fixture(maximum=5, rounds=2, reason="success_full")
        helper.edit(reason="success_early_stop")
        self.assertIsNone(prepare(helper).draft)

    def test_missing_reward_gate(self):
        helper = self.fixture(omit=(2,))
        self.assertEqual(
            probe_settlement(
                helper.ledger,
                helper.identity,
                helper.adapter,
                terminal_reference=helper.pin,
            ).outcome,
            "blocked_by_completion_gate",
        )

    def test_held_reward_gate(self):
        helper = self.fixture(held=(2,))
        self.assertIsNone(prepare(helper).draft)

    def test_forged_terminal_gate(self):
        helper = self.fixture()
        (helper.root / "terminal.json").write_text(
            '{"reason":"success_full"}', encoding="utf-8"
        )
        self.assertEqual(
            probe_settlement(
                helper.ledger,
                helper.identity,
                helper.adapter,
                terminal_reference=helper.pin,
            ).outcome,
            "blocked_by_completion_gate",
        )

    def test_stale_draft_gate(self):
        helper = self.fixture()
        draft = prepare(helper).draft
        helper.ledger.save_allocation(adaptive(helper.registry, 3))
        result = probe_settlement(
            helper.ledger,
            helper.identity,
            helper.adapter,
            terminal_reference=helper.pin,
            candidate=draft,
        )
        self.assertEqual(result.outcome, "blocked_by_completion_gate")

    def test_earlier_checkpoint_all_executed_rewards(self):
        helper = self.fixture(maximum=10, rounds=4, reason="success_early_stop")
        draft = prepare(helper).draft
        self.assertIsNotNone(draft)
        self.assertEqual(draft.executed_round_ids, (1, 2, 3, 4))
        self.assertEqual(draft.total_allocated_units, 40000)

    def test_unexpected_wallet_input(self):
        helper = self.fixture()
        payload = prepare(helper).draft.to_dict()
        payload["recipient_wallet"] = "untrusted synthetic recipient"
        result = probe_settlement(
            helper.ledger,
            helper.identity,
            helper.adapter,
            terminal_reference=helper.pin,
            candidate=payload,
        )
        self.assertEqual(result.outcome, "blocked_by_completion_gate")
        self.assertEqual(wallet_boundary().outcome, "not_applicable")

    def test_repeated_negative_history_and_four_policies(self):
        helper = self.fixture(maximum=4, weights=(F(1, 10), F(1, 100), F(-1, 100)))
        accumulation = accumulate_unpaid(helper.ledger, helper.identity)
        history = accumulation.participants[-1].history
        self.assertEqual(history.negative_count, 3)
        self.assertEqual(history.current_negative_streak, 3)
        self.assertEqual(history.warnings, ())
        report = compare_policies(
            helper.ledger,
            helper.identity,
            helper.adapter,
            terminal_reference=helper.pin,
        ).report
        self.assertIsNotNone(report)
        for summary in report.primary.policies:
            lines = [r.lines[-1] for r in summary.rounds]
            self.assertTrue(
                all(p.signed_value == F(-1, 100) and p.bonus_units == 0 for p in lines)
            )
            self.assertEqual(
                sum(p.basic_units for p in lines) > 0,
                summary.policy_id != "contribution_only",
            )
        fairness = analyze_fairness(
            helper.ledger,
            helper.identity,
            helper.adapter,
            terminal_reference=helper.pin,
        ).report
        self.assertTrue(
            any(
                r.status == "observed_from_verified_records"
                for r in fairness.manipulation_indicators
            )
        )

    def test_repeated_zero_history(self):
        helper = self.fixture(maximum=4, weights=(F(1, 100), F(1, 100), F()))
        history = (
            accumulate_unpaid(helper.ledger, helper.identity).participants[-1].history
        )
        self.assertEqual(history.current_zero_streak, 3)
        self.assertEqual(len(history.entries), 3)  # Round 1 was not a zero score.


class ReviewManipulationTests(unittest.TestCase):
    def setUp(self):
        self.helper, _ = make_case(self, maximum=2)
        self.draft = prepare(self.helper).draft
        self.path = self.helper.root / "isolated_review.sqlite3"
        self.store = ReviewStore(self.path)
        self.addCleanup(self.store.close)

    def test_identical_retry(self):
        first = submit(self.store, self.helper, self.draft)
        second = submit(self.store, self.helper, self.draft)
        self.assertEqual(first.record, second.record)
        self.assertEqual(len(self.store.list_reviews(self.helper.identity)), 1)

    def test_conflicting_same_request(self):
        first = submit(self.store, self.helper, self.draft)
        conflict = submit(
            self.store,
            self.helper,
            self.draft,
            action_for(self.draft, decision="rejected_nonpayable"),
        )
        self.assertEqual(conflict.verification_status, "conflict")
        self.assertEqual(self.store.get("review-001"), first.record)

    def test_rejection_then_acceptance(self):
        first = submit(
            self.store,
            self.helper,
            self.draft,
            action_for(self.draft, decision="rejected_nonpayable"),
        )
        conflict = submit(
            self.store,
            self.helper,
            self.draft,
            action_for(self.draft, request_id="new"),
        )
        self.assertFalse(conflict.accepted_for_offline_research)
        self.assertEqual(self.store.get("review-001"), first.record)

    def test_unknown_reviewer(self):
        result = submit(
            self.store,
            self.helper,
            self.draft,
            action_for(self.draft, reviewer="unknown"),
        )
        self.assertFalse(result.accepted_for_offline_research)

    def test_modified_amount(self):
        action = replace(
            action_for(self.draft),
            confirmed_total_units=self.draft.total_allocated_units + 1,
        )
        result = submit(self.store, self.helper, self.draft, action)
        self.assertFalse(result.accepted_for_offline_research)

    def test_modified_hash(self):
        action = replace(action_for(self.draft), confirmed_draft_sha256="f" * 64)
        self.assertFalse(
            submit(
                self.store, self.helper, self.draft, action
            ).accepted_for_offline_research
        )

    def test_stale_review_after_evidence_change(self):
        saved = submit(self.store, self.helper, self.draft)
        self.assertTrue(saved.accepted_for_offline_research)
        (self.helper.root / "model_2.json").write_bytes(b"changed")
        current = inspect_review(
            self.store,
            "review-001",
            self.helper.ledger,
            self.helper.identity,
            self.helper.adapter,
            terminal_reference=self.helper.pin,
        )
        self.assertFalse(current.accepted_for_offline_research)
        self.assertEqual(current.verification_status, "historical_not_current")
        self.assertEqual(self.store.get("review-001"), saved.record)

    def test_stale_review_after_ledger_change(self):
        saved = submit(self.store, self.helper, self.draft)
        self.helper.ledger.save_allocation(adaptive(self.helper.registry, 3))
        result = probe_review_state(
            self.store,
            "review-001",
            self.helper.ledger,
            self.helper.identity,
            self.helper.adapter,
            terminal_reference=self.helper.pin,
        )
        self.assertEqual(result.outcome, "detected_not_prevented")
        self.assertEqual(self.store.get("review-001"), saved.record)

    def test_no_automatic_acceptance(self):
        prepare(self.helper)
        self.assertEqual(self.store.list_reviews(self.helper.identity), ())

    def test_concurrent_review_conflict(self):
        barrier = Barrier(2)

        def worker(index):
            with (
                ReviewStore(self.path) as reviews,
                RewardLedger(self.helper.ledger.path) as ledger,
            ):
                barrier.wait(timeout=30)
                return submit_review(
                    reviews,
                    ledger,
                    self.helper.adapter,
                    action=action_for(self.draft, request_id=f"parallel-{index}"),
                    policy=policy(),
                    candidate=self.draft,
                    terminal_reference=self.helper.pin,
                )

        with ThreadPoolExecutor(max_workers=2) as pool:
            outcomes = tuple(pool.map(worker, range(2)))
        self.assertEqual(sum(x.accepted_for_offline_research for x in outcomes), 1)
        self.assertEqual(len(self.store.list_reviews(self.helper.identity)), 1)
        actual = tuple(x.verification_status for x in outcomes)
        observation = WorkflowObservation(
            "concurrent_review",
            "B_workflow",
            "external_caller",
            "Two concurrent explicit review requests in a disposable review database.",
            "blocked_by_review_gate",
            (self.draft.content_sha256,),
            actual,
            "Local claimed reviewer IDs are not cryptographic authentication; no real payment authority.",
        )
        report = ManipulationReport(self.draft.content_sha256, workflow=(observation,))
        self.assertTrue(report.nonpayable)
