"""Explicit offline actions against real synthetic draft/ledger fixtures."""

import sqlite3
import unittest
from concurrent.futures import ThreadPoolExecutor
from dataclasses import FrozenInstanceError, replace
from threading import Barrier
from unittest.mock import patch

from src.rewards.approval import (
    OfflineReviewer,
    ReviewAction,
    ReviewPolicy,
    ReviewStore,
    inspect_review,
    prepare_review,
    submit_review,
)
from src.rewards.review_storage import ReviewStoreError
from src.rewards.schema import RewardValidationError
from src.rewards.storage import MAX_UNITS, RewardLedger
from tests.test_reward_settlement import make_case, prepare


def policy():
    return ReviewPolicy(
        "synthetic-review-v1",
        (
            OfflineReviewer("reviewer-a", True, True),
            OfflineReviewer("reviewer-b", True, True),
            OfflineReviewer("reject-only", False, True),
        ),
    )


def action_for(
    draft,
    *,
    request_id="review-001",
    decision="accepted_nonpayable",
    reviewer="reviewer-a",
):
    return ReviewAction(
        request_id,
        draft.identity,
        reviewer,
        decision,
        draft.content_sha256,
        draft.total_allocated_units,
        "accept_exact_nonpayable_draft"
        if decision == "accepted_nonpayable"
        else "reject_exact_nonpayable_draft",
        "Explicit synthetic research review; not payment authority.",
    )


def submit(store, helper, draft, action=None, review_policy=None):
    return submit_review(
        store,
        helper.ledger,
        helper.adapter,
        action=action or action_for(draft),
        policy=review_policy or policy(),
        candidate=draft,
        terminal_reference=helper.pin,
    )


class ApprovalTests(unittest.TestCase):
    def setUp(self):
        self.helper, self.prior = make_case(self, maximum=2)
        self.draft = prepare(self.helper).draft
        self.path = self.helper.root / "review.sqlite3"
        self.store = ReviewStore(self.path)
        self.addCleanup(self.store.close)

    def counts(self):
        return tuple(
            self.store._connection.execute(f"SELECT count(*) FROM {name}").fetchone()[0]
            for name in ("decisions", "audit_events")
        )

    def test_preparation_does_not_accept(self):
        h = self.helper
        prepared = prepare_review(
            h.ledger, h.identity, h.adapter, terminal_reference=h.pin
        )
        self.assertIsNotNone(prepared.draft)
        self.assertEqual(self.counts(), (0, 0))

    def test_explicit_acceptance(self):
        result = submit(self.store, self.helper, self.draft)
        self.assertTrue(result.accepted_for_offline_research, result.messages)
        self.assertEqual(result.record.action.decision, "accepted_nonpayable")
        self.assertEqual(self.counts(), (1, 1))

    def test_explicit_rejection(self):
        result = submit(
            self.store,
            self.helper,
            self.draft,
            action_for(self.draft, decision="rejected_nonpayable"),
        )
        self.assertEqual(
            result.verification_status, "verified_current", result.messages
        )
        self.assertFalse(result.accepted_for_offline_research)
        self.assertEqual(result.record.action.decision, "rejected_nonpayable")

    def test_create_new_review_database(self):
        self.assertEqual(
            self.store._connection.execute("PRAGMA user_version").fetchone()[0], 1
        )
        self.assertEqual(self.counts(), (0, 0))

    def test_reopen_preserves_record(self):
        record = submit(self.store, self.helper, self.draft).record
        with ReviewStore(self.path) as reopened:
            self.assertEqual(reopened.get(record.action.request_id), record)

    def test_restart_requires_fresh_inspection(self):
        record = submit(self.store, self.helper, self.draft).record
        h = self.helper
        with ReviewStore(self.path) as reopened:
            result = inspect_review(
                reopened,
                record.action.request_id,
                h.ledger,
                h.identity,
                h.adapter,
                terminal_reference=h.pin,
            )
        self.assertTrue(result.accepted_for_offline_research)

    def test_exact_amounts_and_hashes(self):
        record = submit(self.store, self.helper, self.draft).record
        self.assertEqual(
            record.action.confirmed_total_units, self.draft.total_allocated_units
        )
        self.assertEqual(
            record.action.confirmed_draft_sha256, self.draft.content_sha256
        )
        self.assertEqual(
            record.draft.ledger_snapshot_sha256, self.draft.ledger_snapshot_sha256
        )
        self.assertEqual(
            record.draft.total_basic_units + record.draft.total_bonus_units,
            record.action.confirmed_total_units,
        )

    def test_reviewer_and_note_preserved(self):
        action = replace(
            action_for(self.draft), note="Synthetic note: checked totals and evidence."
        )
        record = submit(self.store, self.helper, self.draft, action).record
        self.assertEqual(record.action.reviewer_id, action.reviewer_id)
        self.assertEqual(record.action.note, action.note)
        self.assertEqual(record.policy.version, policy().version)

    def test_canonical_utc_timestamp(self):
        with patch(
            "src.rewards.review_storage._utc_now",
            return_value="2026-01-02T03:04:05.123456Z",
        ):
            record = submit(self.store, self.helper, self.draft).record
        self.assertEqual(record.decision_utc, "2026-01-02T03:04:05.123456Z")

    def test_identical_retry_returns_same_event_and_time(self):
        first = submit(self.store, self.helper, self.draft)
        with patch(
            "src.rewards.review_storage._utc_now",
            side_effect=AssertionError("no new time"),
        ):
            second = submit(self.store, self.helper, self.draft)
        self.assertEqual(first.record, second.record)
        self.assertEqual(self.counts(), (1, 1))

    def test_identical_retry_after_restart(self):
        first = submit(self.store, self.helper, self.draft)
        with ReviewStore(self.path) as reopened:
            second = submit(reopened, self.helper, self.draft)
        self.assertEqual(first.record, second.record)

    def test_conflicting_decision_same_request(self):
        first = submit(self.store, self.helper, self.draft)
        second = submit(
            self.store,
            self.helper,
            self.draft,
            action_for(self.draft, decision="rejected_nonpayable"),
        )
        self.assertEqual(second.verification_status, "conflict")
        self.assertEqual(self.store.get("review-001"), first.record)

    def test_conflicting_reviewer_same_request(self):
        submit(self.store, self.helper, self.draft)
        result = submit(
            self.store,
            self.helper,
            self.draft,
            action_for(self.draft, reviewer="reviewer-b"),
        )
        self.assertEqual(result.verification_status, "conflict")

    def test_conflicting_note_same_request(self):
        submit(self.store, self.helper, self.draft)
        action = replace(
            action_for(self.draft), note="A different immutable review statement."
        )
        self.assertEqual(
            submit(self.store, self.helper, self.draft, action).verification_status,
            "conflict",
        )

    def test_duplicate_conflict_audit_is_not_repeated(self):
        submit(self.store, self.helper, self.draft)
        action = action_for(self.draft, decision="rejected_nonpayable")
        submit(self.store, self.helper, self.draft, action)
        before = self.counts()
        submit(self.store, self.helper, self.draft, action)
        self.assertEqual(self.counts(), before)

    def test_second_acceptance_new_request_blocked(self):
        first = submit(self.store, self.helper, self.draft)
        second = submit(
            self.store,
            self.helper,
            self.draft,
            action_for(self.draft, request_id="review-002"),
        )
        self.assertEqual(second.verification_status, "conflict")
        self.assertEqual(self.store.list_reviews(self.helper.identity), (first.record,))

    def test_rejection_cannot_be_overwritten_by_reconsideration(self):
        rejected = submit(
            self.store,
            self.helper,
            self.draft,
            action_for(self.draft, decision="rejected_nonpayable"),
        )
        result = submit(
            self.store,
            self.helper,
            self.draft,
            action_for(self.draft, request_id="new-request"),
        )
        self.assertEqual(result.verification_status, "conflict")
        self.assertIn("reconsideration", result.messages[0])
        self.assertEqual(self.store.get("review-001"), rejected.record)

    def test_transaction_failure_rolls_back_header_and_audit(self):
        with patch.object(
            self.store,
            "_insert_audit",
            side_effect=RuntimeError("synthetic disk failure"),
        ):
            result = submit(self.store, self.helper, self.draft)
        self.assertFalse(result.accepted_for_offline_research)
        self.assertEqual(self.counts()[0], 0)
        self.assertTrue(
            all(row[3] == "review_blocked" for row in self.store.audit_events())
        )

    def test_failure_after_audit_before_commit_rolls_back(self):
        original = self.store.get

        def fail(request):
            result = original(request)
            if result is not None:
                raise RuntimeError("synthetic failure before commit")
            return result

        with patch.object(self.store, "get", side_effect=fail):
            result = submit(self.store, self.helper, self.draft)
        self.assertIsNone(result.record)
        self.assertEqual(self.counts()[0], 0)

    def concurrent(self, same_request):
        barrier = Barrier(2)

        def worker(index):
            with (
                ReviewStore(self.path) as store,
                RewardLedger(self.helper.ledger.path) as ledger,
            ):
                action = action_for(
                    self.draft, request_id="same" if same_request else f"worker-{index}"
                )
                barrier.wait(timeout=20)
                return submit_review(
                    store,
                    ledger,
                    self.helper.adapter,
                    action=action,
                    policy=policy(),
                    candidate=self.draft,
                    terminal_reference=self.helper.pin,
                )

        with ThreadPoolExecutor(max_workers=2) as pool:
            return tuple(pool.map(worker, range(2)))

    def test_concurrent_identical_requests(self):
        results = self.concurrent(True)
        self.assertTrue(all(r.accepted_for_offline_research for r in results), results)
        self.assertEqual(results[0].record, results[1].record)
        self.assertEqual(self.counts(), (1, 1))

    def test_concurrent_distinct_acceptances_only_one_succeeds(self):
        results = self.concurrent(False)
        self.assertEqual(sum(r.accepted_for_offline_research for r in results), 1)
        self.assertEqual(self.counts()[0], 1)

    def test_sql_immutable_decisions_and_audits(self):
        submit(self.store, self.helper, self.draft)
        for sql in (
            "UPDATE decisions SET reviewer_id='other'",
            "DELETE FROM decisions",
            "UPDATE audit_events SET detail='changed'",
            "DELETE FROM audit_events",
        ):
            with self.assertRaises(sqlite3.IntegrityError):
                self.store._connection.execute(sql)

    def test_invalid_foreign_key_rejected(self):
        with self.assertRaises(sqlite3.IntegrityError):
            self.store._connection.execute(
                "INSERT INTO audit_events VALUES(?,?,?,?,?,?,?)",
                (
                    "event",
                    "request",
                    "missing-record",
                    "kind",
                    "detail",
                    None,
                    "2026-01-02T03:04:05.000000Z",
                ),
            )

    def test_unsupported_schema_version_rejected(self):
        self.store._connection.execute("PRAGMA user_version=88")
        with self.assertRaises(ReviewStoreError):
            ReviewStore(self.path)

    def test_modified_schema_rejected(self):
        self.store._connection.execute("DROP TRIGGER decisions_update")
        with self.assertRaises(ReviewStoreError):
            ReviewStore(self.path)

    def test_corrupt_serialization_detected(self):
        submit(self.store, self.helper, self.draft)
        self.store._connection.execute("DROP TRIGGER decisions_update")
        self.store._connection.execute("UPDATE decisions SET payload='{}'")
        with self.assertRaises(ReviewStoreError):
            self.store.get("review-001")

    def test_tampered_sql_amount_detected(self):
        submit(self.store, self.helper, self.draft)
        self.store._connection.execute("DROP TRIGGER decisions_update")
        self.store._connection.execute("UPDATE decisions SET total_units=1")
        with self.assertRaises(ReviewStoreError):
            self.store.get("review-001")

    def test_audit_missing_detected(self):
        submit(self.store, self.helper, self.draft)
        self.store._connection.execute("DROP TRIGGER audit_events_delete")
        self.store._connection.execute("DELETE FROM audit_events")
        with self.assertRaises(ReviewStoreError):
            self.store.get("review-001")

    def test_no_default_decision(self):
        with self.assertRaises(TypeError):
            ReviewAction(
                request_id="request",
                identity=self.draft.identity,
                reviewer_id="reviewer-a",
            )

    def test_deferred_review_not_implemented(self):
        with self.assertRaises(RewardValidationError):
            replace(action_for(self.draft), decision="deferred_review")

    def test_invalid_missing_reviewer(self):
        with self.assertRaises(RewardValidationError):
            replace(action_for(self.draft), reviewer_id="")

    def test_missing_full_hash_confirmation(self):
        with self.assertRaises(RewardValidationError):
            replace(
                action_for(self.draft),
                confirmed_draft_sha256=self.draft.content_sha256[:12],
            )

    def test_boolean_is_not_confirmation_intent(self):
        with self.assertRaises(RewardValidationError):
            replace(action_for(self.draft), intent=True)

    def test_wrong_exact_amount_blocked(self):
        action = replace(
            action_for(self.draft),
            confirmed_total_units=self.draft.total_allocated_units + 1,
        )
        self.assertIsNone(submit(self.store, self.helper, self.draft, action).record)

    def test_zero_total_can_be_explicitly_reviewed(self):
        helper, _ = make_case(self, maximum=1, budget=0)
        draft = prepare(helper).draft
        with ReviewStore(helper.root / "zero-review.sqlite3") as store:
            result = submit(store, helper, draft)
        self.assertTrue(result.accepted_for_offline_research)
        self.assertEqual(result.record.action.confirmed_total_units, 0)

    def test_maximum_integer_amount_preserved(self):
        helper, _ = make_case(self, maximum=1, budget=MAX_UNITS)
        draft = prepare(helper).draft
        with ReviewStore(helper.root / "max-review.sqlite3") as store:
            result = submit(store, helper, draft)
        self.assertEqual(result.record.action.confirmed_total_units, MAX_UNITS)

    def test_review_record_and_outcome_immutable(self):
        result = submit(self.store, self.helper, self.draft)
        with self.assertRaises(FrozenInstanceError):
            result.record.decision_utc = "changed"
        with self.assertRaises(FrozenInstanceError):
            result.payment_authorized = True

    def test_configuration_order_has_canonical_identity(self):
        original = policy()
        reverse = ReviewPolicy(original.version, tuple(reversed(original.reviewers)))
        self.assertEqual(original.content_sha256, reverse.content_sha256)

    def test_policy_reviewer_duplicates_rejected(self):
        with self.assertRaises(RewardValidationError):
            ReviewPolicy(
                "version",
                (
                    OfflineReviewer("same", True, True),
                    OfflineReviewer("same", False, True),
                ),
            )

    def test_participant_counts(self):
        for n in (1, 2, 3, 4, 5, 10):
            with self.subTest(n=n):
                helper, _ = make_case(self, n=n, maximum=2)
                draft = prepare(helper).draft
                with ReviewStore(helper.root / "review.sqlite3") as store:
                    result = submit(store, helper, draft)
                    self.assertTrue(
                        result.accepted_for_offline_research, result.messages
                    )
                    self.assertEqual(len(result.record.draft.lines), n)

    def test_arbitrary_ids_and_string_clients(self):
        helper, _ = make_case(self, maximum=1, names=("lab/team", "org-X", "node';--"))
        draft = prepare(helper).draft
        with ReviewStore(helper.root / "review.sqlite3") as store:
            result = submit(store, helper, draft)
        self.assertEqual(
            tuple(line.participant_id for line in result.record.draft.lines),
            helper.registry.ids,
        )
        self.assertTrue(
            all(type(p.client_id) is str for p in helper.registry.participants)
        )

    def test_non_v7_five_participant_adapter(self):
        helper, _ = make_case(self, n=5, maximum=2)
        draft = prepare(helper).draft
        with ReviewStore(helper.root / "review.sqlite3") as store:
            result = submit(store, helper, draft)
        self.assertEqual(result.record.draft.adapter_id, "exact_game_fixture")
