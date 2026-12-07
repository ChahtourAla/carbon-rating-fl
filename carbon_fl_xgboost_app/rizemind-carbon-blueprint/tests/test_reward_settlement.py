"""Read-only drafts built from actual calculator/SQLite records and pinned evidence."""

import unittest
from dataclasses import FrozenInstanceError, replace
from fractions import Fraction

from src.rewards.schema import CalculationScope
from src.rewards.settlement import prepare_settlement, validate_settlement_draft
from src.rewards.storage import MAX_UNITS, RewardLedger
from tests import test_reward_completion as completion_fixtures
from tests.test_reward_accumulation import adaptive, initial


def make_case(test, **kwargs):
    """Reuse Step 11's genuine synthetic evidence generator, not its result claim."""
    helper = completion_fixtures.CompletionTests()
    helper.setUp()
    test.addCleanup(helper.doCleanups)
    prior = helper.case(**kwargs)
    return helper, prior


def prepare(helper, **kwargs):
    arguments = dict(terminal_reference=helper.pin)
    arguments.update(kwargs)
    return prepare_settlement(
        helper.ledger, helper.identity, helper.adapter, **arguments
    )


class SettlementTests(unittest.TestCase):
    def test_normal_verified_completion(self):
        helper, prior = make_case(self)
        result = prepare(helper, prior_assessment=prior)
        self.assertEqual(result.status, "draft_nonpayable", result.messages)
        self.assertTrue(result.ready_for_offline_review)

    def test_early_stopping_verified(self):
        helper, _ = make_case(self, maximum=10, rounds=4, reason="success_early_stop")
        result = prepare(helper)
        self.assertEqual(result.status, "draft_nonpayable", result.messages)
        self.assertEqual(result.draft.executed_round_ids, (1, 2, 3, 4))

    def test_reference_three_round_example_from_stored_allocations(self):
        helper, _ = make_case(
            self, maximum=3, omit=(2, 3), names=("A/Calyx", "B/BeZero", "C/Sylvera")
        )
        helper.ledger.save_allocation(
            adaptive(
                helper.registry,
                2,
                (Fraction(8, 100), Fraction(1, 100), Fraction(1, 100)),
            )
        )
        helper.ledger.save_allocation(
            adaptive(
                helper.registry,
                3,
                (
                    Fraction(41936, 1000000),
                    Fraction(29032, 1000000),
                    Fraction(29032, 1000000),
                ),
            )
        )
        draft = prepare(helper).draft
        self.assertIsNotNone(draft)
        self.assertEqual([p.total_units for p in draft.lines], [13748, 8126, 8126])
        self.assertEqual(draft.total_allocated_units, 30000)
        self.assertEqual(draft.total_retained_units, 0)

    def test_single_executed_round(self):
        helper, _ = make_case(self, maximum=1)
        draft = prepare(helper).draft
        self.assertEqual(draft.executed_round_ids, (1,))
        self.assertEqual(draft.total_bonus_units, 0)
        self.assertEqual(draft.total_basic_units, 10000)

    def test_preserve_basic_and_bonus_subtotals(self):
        helper, _ = make_case(self, maximum=3)
        result = prepare(helper)
        for line, original in zip(
            result.draft.lines, result.completion.accumulation.participants
        ):
            self.assertEqual(
                (line.basic_units, line.bonus_units, line.total_units),
                (original.basic_units, original.bonus_units, original.total_units),
            )

    def test_one_line_for_every_registered_participant(self):
        helper, _ = make_case(self, n=5, maximum=2)
        draft = prepare(helper).draft
        self.assertEqual(
            tuple(p.participant_id for p in draft.lines), helper.registry.ids
        )
        self.assertEqual(len(draft.lines), 5)

    def test_registered_zero_reward_participant_included(self):
        helper, _ = make_case(self, maximum=1, omit=(1,))
        helper.ledger.save_allocation(
            initial(
                helper.registry,
                exclusions=((helper.registry.ids[1], "declared exclusion"),),
            )
        )
        draft = prepare(helper).draft
        self.assertEqual(len(draft.lines), 3)
        self.assertEqual(draft.lines[1].total_units, 0)
        self.assertEqual(draft.lines[1].executed_round_count, 1)

    def test_zero_budget_rounds_included(self):
        helper, _ = make_case(self, budget=0)
        draft = prepare(helper).draft
        self.assertTrue(all(p.total_units == 0 for p in draft.lines))
        self.assertEqual(draft.total_budget_units, 0)
        self.assertEqual(draft.executed_round_ids, (1, 2, 3, 4, 5))

    def test_retained_budget_reference(self):
        helper, _ = make_case(self, maximum=2, weights=(0, 0, 0))
        draft = prepare(helper).draft
        self.assertEqual(
            (
                draft.total_budget_units,
                draft.total_allocated_units,
                draft.total_retained_units,
            ),
            (20000, 12000, 8000),
        )
        self.assertEqual(sum(p.total_units for p in draft.lines), 12000)

    def test_fully_retained_budget_is_separate(self):
        helper, _ = make_case(self, ineligible=True)
        draft = prepare(helper).draft
        self.assertEqual(draft.total_retained_units, 50000)
        self.assertEqual(draft.total_allocated_units, 0)
        self.assertEqual(len(draft.lines), 3)

    def test_per_participant_and_entire_budget_reconcile(self):
        helper, _ = make_case(self)
        draft = prepare(helper).draft
        self.assertTrue(
            all(p.total_units == p.basic_units + p.bonus_units for p in draft.lines)
        )
        self.assertEqual(
            draft.total_allocated_units, sum(p.total_units for p in draft.lines)
        )
        self.assertEqual(
            draft.total_budget_units,
            draft.total_allocated_units + draft.total_retained_units,
        )

    def test_source_allocations_and_round_counts_preserved(self):
        helper, _ = make_case(self)
        result = prepare(helper)
        self.assertEqual(
            result.draft.source_allocations, result.completion.allocation_references
        )
        for p in result.draft.lines:
            self.assertEqual(p.source_allocations, result.draft.source_allocations)
            self.assertEqual(p.executed_round_count, 5)

    def test_frozen_policy_registry_and_precision_preserved(self):
        helper, prior = make_case(self)
        draft = prepare(helper).draft
        self.assertEqual(draft.policy_sha256, prior.policy_sha256)
        self.assertEqual(draft.registry_sha256, prior.registry_sha256)
        self.assertEqual(draft.precision, prior.accumulation.precision)

    def test_deterministic_body_and_hash(self):
        helper, _ = make_case(self)
        first, second = prepare(helper).draft, prepare(helper).draft
        self.assertEqual(first, second)
        self.assertEqual(first.to_json(), second.to_json())
        self.assertEqual(first.content_sha256, second.content_sha256)

    def test_prior_assessment_does_not_change_draft_hash(self):
        helper, prior = make_case(self)
        self.assertEqual(
            prepare(helper).draft.content_sha256,
            prepare(helper, prior_assessment=prior).draft.content_sha256,
        )

    def test_repeated_generation_does_not_write(self):
        helper, _ = make_case(self)
        before = tuple(helper.ledger._connection.iterdump())
        prepare(helper)
        prepare(helper)
        self.assertEqual(before, tuple(helper.ledger._connection.iterdump()))

    def test_identical_import_retry_does_not_increase_draft(self):
        helper, _ = make_case(self)
        before = prepare(helper).draft
        record = helper.ledger.get_allocation(helper.identity, 2).allocation
        helper.ledger.save_allocation(record)
        self.assertEqual(prepare(helper).draft, before)

    def test_reopen_database_same_draft(self):
        helper, _ = make_case(self)
        before = prepare(helper).draft
        with RewardLedger(helper.ledger.path) as reopened:
            result = prepare_settlement(
                reopened, helper.identity, helper.adapter, terminal_reference=helper.pin
            )
        self.assertEqual(result.draft, before)

    def test_one_participant(self):
        helper, _ = make_case(self, n=1, maximum=2)
        self.assertEqual(len(prepare(helper).draft.lines), 1)

    def test_two_participants(self):
        helper, _ = make_case(self, n=2, maximum=2)
        self.assertEqual(len(prepare(helper).draft.lines), 2)

    def test_three_participants(self):
        helper, _ = make_case(self, n=3, maximum=2)
        self.assertEqual(len(prepare(helper).draft.lines), 3)

    def test_four_participants(self):
        helper, _ = make_case(self, n=4, maximum=2)
        self.assertEqual(len(prepare(helper).draft.lines), 4)

    def test_five_participants_non_v7_fixture(self):
        helper, _ = make_case(self, n=5, maximum=2)
        draft = prepare(helper).draft
        self.assertEqual(len(draft.lines), 5)
        self.assertEqual(draft.adapter_id, "exact_game_fixture")

    def test_ten_participants(self):
        helper, _ = make_case(self, n=10, maximum=2)
        self.assertEqual(len(prepare(helper).draft.lines), 10)

    def test_arbitrary_ids_and_string_clients(self):
        helper, _ = make_case(
            self, n=3, maximum=1, names=("org/z", "lab';--", "client-X")
        )
        self.assertTrue(
            all(type(p.client_id) is str for p in helper.registry.participants)
        )
        self.assertEqual(
            tuple(p.participant_id for p in prepare(helper).draft.lines),
            helper.registry.ids,
        )

    def test_failed_run_held(self):
        helper, _ = make_case(self, maximum=10, rounds=4, reason="failed")
        result = prepare(helper)
        self.assertIsNone(result.draft)
        self.assertEqual(result.status, "held")
        self.assertEqual(result.completion.accumulation.total_budget_units, 40000)

    def test_interrupted_run_held(self):
        helper, _ = make_case(self, maximum=10, rounds=4, reason="interrupted")
        self.assertIsNone(prepare(helper).draft)

    def test_unknown_termination_held(self):
        helper, _ = make_case(self, maximum=10, rounds=4, reason="unknown")
        self.assertIsNone(prepare(helper).draft)

    def test_missing_terminal_evidence_held(self):
        helper, prior = make_case(self)
        result = prepare(helper, terminal_reference=None, prior_assessment=prior)
        self.assertIsNone(result.draft)
        self.assertIn("completion_evidence_missing", result.completion.reason_codes)

    def test_missing_required_allocation_held(self):
        helper, _ = make_case(self, omit=(3,))
        result = prepare(helper)
        self.assertIsNone(result.draft)
        self.assertEqual(result.completion.missing_allocation_round_ids, (3,))

    def test_held_required_allocation_held(self):
        helper, _ = make_case(self, held=(3,))
        self.assertEqual(prepare(helper).completion.held_required_round_ids, (3,))

    def test_old_incomplete_assessment_not_silently_promoted(self):
        helper, prior = make_case(self, omit=(3,))
        helper.ledger.save_allocation(adaptive(helper.registry, 3))
        result = prepare(helper, prior_assessment=prior)
        self.assertIsNone(result.draft)
        self.assertIn("stale_completion_assessment", result.reason_codes)
        self.assertIsNotNone(prepare(helper).draft)

    def test_missing_round_is_not_zero(self):
        helper, _ = make_case(self, omit=(3,))
        result = prepare(helper)
        self.assertFalse(result.ready_for_offline_review)
        self.assertIsNone(result.draft)

    def test_earlier_selected_checkpoint_preserved(self):
        helper, prior = make_case(
            self, maximum=10, rounds=7, reason="success_early_stop"
        )
        draft = prepare(helper).draft
        self.assertEqual(draft.selected_round, 5)
        self.assertEqual(draft.executed_round_ids, tuple(range(1, 8)))
        self.assertEqual(draft.selected_model, prior.termination.selected_model)

    def test_unexecuted_future_budgets_excluded(self):
        helper, _ = make_case(self, maximum=10, rounds=4, reason="success_early_stop")
        draft = prepare(helper).draft
        self.assertEqual(draft.total_budget_units, 40000)
        self.assertEqual(draft.total_retained_units, 0)

    def test_current_source_evidence_rechecked(self):
        helper, prior = make_case(self)
        (helper.root / "model_3.json").write_bytes(b"{}")
        self.assertIsNone(prepare(helper, prior_assessment=prior).draft)

    def test_invalid_early_stop_evidence_blocks_draft(self):
        helper, prior = make_case(
            self, maximum=10, rounds=4, reason="success_early_stop"
        )
        helper.config_edit(enabled=False)
        self.assertIsNone(prepare(helper, prior_assessment=prior).draft)

    def test_comparison_records_not_selected_policy_draft(self):
        from tests.test_reward_framework import registry_for

        identity = replace(registry_for(2).identity, scope=CalculationScope.COMPARISON)
        helper, _ = make_case(self, n=2, maximum=1, identity=identity)
        result = prepare(helper)
        self.assertEqual(result.status, "rejected")
        self.assertIsNone(result.draft)

    def test_large_valid_amount_preserved(self):
        helper, _ = make_case(self, maximum=1, budget=MAX_UNITS)
        self.assertEqual(prepare(helper).draft.total_allocated_units, MAX_UNITS)

    def test_overflow_across_rounds_held(self):
        helper, _ = make_case(self, maximum=2, budget=MAX_UNITS)
        self.assertIsNone(prepare(helper).draft)

    def test_draft_immutable(self):
        helper, _ = make_case(self, maximum=1)
        draft = prepare(helper).draft
        with self.assertRaises(FrozenInstanceError):
            draft.payable = True

    def test_validate_typed_dictionary_and_json_against_current_sources(self):
        helper, _ = make_case(self, maximum=1)
        draft = prepare(helper).draft
        for candidate in (draft, draft.to_dict(), draft.to_json()):
            result = validate_settlement_draft(
                candidate,
                helper.ledger,
                helper.identity,
                helper.adapter,
                terminal_reference=helper.pin,
            )
            self.assertEqual(result.draft, draft)


class V7SettlementIntegrationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        # Reuse genuine Step 3/9/10/11 fixtures, with all training completed here.
        completion_fixtures.V7CompletionTests.setUpClass()
        cls.addClassCleanup(completion_fixtures.V7CompletionTests.doClassCleanups)

    def fixture(self, name="normal"):
        helper = completion_fixtures.V7CompletionTests()
        helper.setUp()
        self.addCleanup(helper.doCleanups)
        prior = helper.load_case(name)
        return helper, prior

    def test_full_v7_evidence_to_consolidated_draft(self):
        helper, prior = self.fixture()
        result = prepare(helper, prior_assessment=prior)
        self.assertIsNotNone(result.draft, result.messages)
        self.assertEqual(len(result.draft.lines), 3)
        self.assertEqual(result.draft.executed_round_ids, (1, 2, 3))
        self.assertEqual(result.draft.total_budget_units, 30000)
        self.assertEqual(
            result.draft.total_allocated_units, prior.accumulation.total_allocated_units
        )

    def test_v7_early_stop_selected_model_is_earlier(self):
        helper, prior = self.fixture("early")
        result = prepare(helper, prior_assessment=prior)
        self.assertIsNotNone(result.draft, result.messages)
        self.assertEqual(result.draft.selected_round, 1)
        self.assertEqual(result.draft.executed_round_ids, (1, 2))
        self.assertEqual(result.draft.total_budget_units, 20000)
        self.assertEqual(result.draft.maximum_rounds, 6)

    def test_v7_repeated_generation_identical(self):
        helper, _ = self.fixture("early")
        first = prepare(helper).draft
        self.assertEqual(prepare(helper).draft.content_sha256, first.content_sha256)
