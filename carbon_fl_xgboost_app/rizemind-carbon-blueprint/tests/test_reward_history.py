"""Exact contribution history from genuine calculator results saved in SQLite."""

import tempfile
import unittest
from dataclasses import replace
from fractions import Fraction
from pathlib import Path

from src.rewards.accumulation import WarningThresholds, accumulate_unpaid
from src.rewards.schema import RewardValidationError
from src.rewards.storage import RewardLedger
from tests.test_reward_accumulation import adaptive, hold, initial
from tests.test_reward_framework import observations, registry_for


class ContributionHistoryTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.ledger = RewardLedger(Path(self.temp.name) / "ledger.sqlite3")
        self.addCleanup(self.ledger.close)
        self.registry = registry_for(3)
        self.identity = self.registry.identity
        self.ledger.save_allocation(initial(self.registry))

    def add(self, r, score, decisions=None, budget=10000):
        record = adaptive(
            self.registry,
            r,
            (score, Fraction(1, 100), Fraction(1, 100)),
            decisions=decisions,
            budget=budget,
        )
        self.ledger.save_allocation(record)
        return record

    def history(self, **kwargs):
        return (
            accumulate_unpaid(self.ledger, self.identity, **kwargs)
            .participants[0]
            .history
        )

    def test_positive_round(self):
        self.add(2, Fraction(1, 100))
        history = self.history()
        self.assertEqual(
            (history.positive_count, history.zero_count, history.negative_count),
            (1, 0, 0),
        )
        self.assertEqual(history.most_recent_sign, "positive")

    def test_zero_round(self):
        self.add(2, 0)
        history = self.history()
        self.assertEqual(history.zero_count, 1)
        self.assertEqual(history.entries[0].signed_value, Fraction())

    def test_negative_round_preserves_basic_eligibility(self):
        self.add(2, Fraction(-2, 100))
        entry = self.history().entries[0]
        self.assertEqual(entry.signed_value, Fraction(-1, 50))
        self.assertTrue(entry.basic_eligible)
        self.assertTrue(entry.basic_received)
        self.assertFalse(entry.bonus_eligible)
        self.assertFalse(entry.bonus_received)

    def test_three_negative_rounds(self):
        for r in (2, 3, 4):
            self.add(r, Fraction(-r, 100))
        history = self.history()
        self.assertEqual(history.negative_count, 3)
        self.assertEqual(history.current_negative_streak, 3)
        self.assertEqual(history.longest_negative_streak, 3)
        self.assertIn(
            (2, 3, 4), [s.round_ids for s in history.streaks if s.kind == "negative"]
        )

    def test_three_zero_rounds(self):
        for r in (2, 3, 4):
            self.add(r, 0)
        history = self.history()
        self.assertEqual(history.current_zero_streak, 3)
        self.assertEqual(history.longest_zero_streak, 3)

    def test_positive_breaks_negative_streak_but_preserves_history(self):
        for r in (2, 3, 4):
            self.add(r, Fraction(-r, 100))
        self.add(5, Fraction(4, 100))
        history = self.history()
        self.assertEqual(history.current_negative_streak, 0)
        self.assertEqual(history.longest_negative_streak, 3)
        self.assertEqual(history.negative_count, 3)
        self.assertEqual(history.most_recent_sign, "positive")

    def test_zero_breaks_negative_streak(self):
        self.add(2, Fraction(-1, 100))
        self.add(3, 0)
        history = self.history()
        self.assertEqual(history.current_negative_streak, 0)
        self.assertEqual(history.current_zero_streak, 1)
        self.assertEqual(history.current_nonpositive_streak, 2)

    def test_held_round_interrupts_streak(self):
        self.add(2, Fraction(-1, 100))
        hold(self.ledger, adaptive(self.registry, 3))
        self.add(4, Fraction(-2, 100))
        history = self.history()
        self.assertEqual(history.negative_count, 2)
        self.assertEqual(history.longest_negative_streak, 1)
        self.assertEqual(history.current_negative_streak, 1)
        self.assertEqual(history.unknown_round_ids, (3,))

    def test_missing_round_is_unknown_not_zero(self):
        self.add(2, Fraction(-1, 100))
        self.add(4, Fraction(-1, 100))
        history = self.history()
        self.assertEqual(history.zero_count, 0)
        self.assertEqual(history.unknown_round_ids, (3,))
        self.assertEqual(history.longest_negative_streak, 1)

    def test_trailing_missing_round_stops_current_streak(self):
        self.add(2, Fraction(-1, 100))
        history = self.history(through_round=3)
        self.assertEqual(history.current_negative_streak, 0)
        self.assertEqual(history.most_recent_sign, "negative")
        self.assertEqual(history.unknown_round_ids, (3,))

    def test_trailing_held_round_stops_current_streak(self):
        self.add(2, Fraction(-1, 100))
        hold(self.ledger, adaptive(self.registry, 3))
        self.assertEqual(self.history().current_negative_streak, 0)

    def test_round1_excluded_from_history(self):
        history = self.history()
        self.assertEqual(history.entries, ())
        self.assertEqual(history.zero_count, 0)
        self.assertIsNone(history.most_recent_sign)
        self.assertEqual(history.unknown_round_ids, ())

    def test_round1_still_counts_toward_money(self):
        self.add(2, 0)
        result = accumulate_unpaid(self.ledger, self.identity)
        self.assertEqual(result.total_budget_units, 20000)
        self.assertEqual(len(result.participants[0].history.entries), 1)

    def test_exact_tiny_positive_and_negative_scores(self):
        tiny = Fraction(1, 10**40)
        self.add(2, tiny)
        self.add(3, -tiny)
        history = self.history()
        self.assertEqual([e.signed_value for e in history.entries], [tiny, -tiny])
        self.assertEqual([e.sign for e in history.entries], ["positive", "negative"])

    def test_exact_fraction_serialization(self):
        self.add(2, Fraction(-1, 300))
        result = accumulate_unpaid(self.ledger, self.identity)
        score = result.to_dict()["participants"][0]["history"]["entries"][0][
            "signed_value"
        ]
        self.assertEqual(score, {"numerator": -1, "denominator": 300})

    def test_unset_threshold_has_no_warning_cutoff(self):
        for r in (2, 3, 4):
            self.add(r, Fraction(-1, 100))
        history = self.history()
        self.assertFalse(history.warnings_configured)
        self.assertEqual(history.warnings, ())

    def test_configured_negative_warning(self):
        for r in (2, 3, 4):
            self.add(r, Fraction(-1, 100))
        history = self.history(warning_thresholds=WarningThresholds(negative_rounds=3))
        self.assertTrue(history.warnings_configured)
        self.assertEqual(len(history.warnings), 1)
        self.assertEqual(history.warnings[0].streak.round_ids, (2, 3, 4))

    def test_configured_zero_warning(self):
        self.add(2, 0)
        self.add(3, 0)
        history = self.history(warning_thresholds=WarningThresholds(zero_rounds=2))
        self.assertEqual(history.warnings[0].streak.kind, "zero")

    def test_nonpositive_warning_can_span_zero_and_negative(self):
        self.add(2, Fraction(-1, 100))
        self.add(3, 0)
        history = self.history(
            warning_thresholds=WarningThresholds(nonpositive_rounds=2)
        )
        self.assertEqual(history.warnings[0].streak.round_ids, (2, 3))

    def test_gap_cannot_trigger_consecutive_warning(self):
        self.add(2, Fraction(-1, 100))
        self.add(4, Fraction(-1, 100))
        history = self.history(warning_thresholds=WarningThresholds(negative_rounds=2))
        self.assertEqual(history.warnings, ())

    def test_warning_does_not_change_ledger_or_payments(self):
        self.add(2, Fraction(-1, 100))
        before = tuple(self.ledger._connection.iterdump())
        normal = accumulate_unpaid(self.ledger, self.identity)
        warned = accumulate_unpaid(
            self.ledger,
            self.identity,
            warning_thresholds=WarningThresholds(negative_rounds=1),
        )
        self.assertEqual(
            [p.total_units for p in normal.participants],
            [p.total_units for p in warned.participants],
        )
        self.assertEqual(tuple(self.ledger._connection.iterdump()), before)

    def test_ineligible_contributor_keeps_signed_score(self):
        decisions = tuple(
            replace(p, basic_eligible=False) if i == 0 else p
            for i, p in enumerate(observations(self.registry, 2))
        )
        self.add(2, Fraction(1, 100), decisions)
        entry = self.history().entries[0]
        self.assertEqual(entry.signed_value, Fraction(1, 100))
        self.assertFalse(entry.basic_eligible)
        self.assertFalse(entry.bonus_eligible)
        self.assertFalse(entry.basic_received)

    def test_zero_budget_does_not_erase_positive_attribution(self):
        self.add(2, Fraction(1, 100), budget=0)
        entry = self.history().entries[0]
        self.assertTrue(entry.bonus_eligible)
        self.assertFalse(entry.basic_received)
        self.assertFalse(entry.bonus_received)
        self.assertEqual(entry.sign, "positive")

    def test_attribution_allocation_and_evidence_references_preserved(self):
        record = self.add(2, Fraction(-1, 100))
        saved = self.ledger.get_allocation(self.identity, 2)
        entry = self.history().entries[0]
        self.assertEqual(entry.allocation_sha256, saved.content_hash)
        self.assertEqual(entry.attribution_sha256, record.attribution_sha256)
        self.assertEqual(entry.evidence_reference, record.request.evidence_reference)

    def test_invalid_warning_thresholds_rejected(self):
        for threshold in (0, -1, 2.0, True):
            with self.assertRaises(RewardValidationError):
                WarningThresholds(negative_rounds=threshold)

    def test_history_entry_order_independent_of_storage_arrival(self):
        self.add(4, Fraction(-1, 100))
        self.add(2, Fraction(-1, 100))
        self.add(3, Fraction(-1, 100))
        history = self.history()
        self.assertEqual(tuple(e.round_id for e in history.entries), (2, 3, 4))
        self.assertEqual(history.current_negative_streak, 3)
