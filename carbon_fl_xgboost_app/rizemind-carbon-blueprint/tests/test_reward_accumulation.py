"""Real SQLite records from the existing Round 1 and adaptive calculators."""

import json
import os
import subprocess
import sys
import tempfile
import unittest
from dataclasses import FrozenInstanceError, replace
from fractions import Fraction
from pathlib import Path
from unittest.mock import patch

from src.rewards.accumulation import accumulate_unpaid
from src.rewards.framework import (
    FrameworkPolicy,
    RoundRequest,
    VerifiedRound,
    allocate_initial_round,
)
from src.rewards.schema import (
    ArtifactReference,
    CalculationScope,
    RewardValidationError,
)
from src.rewards.shapley import calculate_shapley, utility_set_sha256
from src.rewards.storage import (
    MAX_UNITS,
    LedgerConflict,
    LedgerIntegrityError,
    RewardLedger,
)
from tests.test_reward_adaptive import allocate
from tests.test_reward_framework import observations, registry_for
from tests.test_reward_shapley import game


class InitialFixtureAdapter:
    adapter_id = "exact_game_fixture"

    def verify_round(self, request):
        ref = request.evidence_reference
        return VerifiedRound(request, ref, ref, observations(request.registry, 1))


def initial(registry, budget=10000, exclusions=()):
    ref = ArtifactReference("synthetic_verified_round.json", "1" * 64)
    request = RoundRequest(
        registry.identity,
        1,
        registry,
        FrameworkPolicy(),
        "exact_game_fixture",
        ref,
        ref,
    )
    return allocate_initial_round(
        InitialFixtureAdapter(),
        request,
        budget,
        reference_order=registry.ids,
        exclusions=exclusions,
    )


def adaptive(registry, round_id=2, weights=None, budget=10000, decisions=None):
    weights = weights if weights is not None else (Fraction(1, 100),) * registry.count
    source = game(
        registry.count, weights=tuple(Fraction(w) for w in weights), registry=registry
    )
    request = replace(
        source.evidence.request,
        round_id=round_id,
        evidence_reference=ArtifactReference("round.json", f"{round_id:064x}"),
    )
    decisions = decisions if decisions is not None else source.evidence.participation
    evidence = replace(
        source.evidence,
        request=request,
        participation=tuple(replace(p, round_id=round_id) for p in decisions),
    )
    source = replace(source, evidence=evidence)
    attribution = calculate_shapley(
        source,
        expected_request=request,
        expected_utility_sha256=utility_set_sha256(source),
    )
    return allocate(attribution, budget)


def hold(ledger, record, reason="missing controller evidence"):
    # A real held adaptive result, with no finalized amounts or source attribution.
    held = replace(
        record,
        status="held",
        source_attribution=None,
        gini=None,
        basic_fraction=None,
        exact_basic_units=None,
        exact_bonus_units=None,
        exact_retained_units=None,
        basic_pool_units=None,
        bonus_pool_units=None,
        retained_units=None,
        basic_order=(),
        bonus_order=(),
        pool_order=(),
        payments=(),
        method="held",
        reason=reason,
        reconciled=False,
    )
    ledger.save_allocation(held)
    return held


class AccumulationTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.path = Path(self.temp.name) / "ledger.sqlite3"
        self.ledger = RewardLedger(self.path)
        self.addCleanup(self.ledger.close)
        self.registry = registry_for(3)
        self.identity = self.registry.identity

    def query(self, **kwargs):
        return accumulate_unpaid(self.ledger, self.identity, **kwargs)

    def save_initial(self, **kwargs):
        record = initial(self.registry, **kwargs)
        self.ledger.save_allocation(record)
        return record

    def test_one_finalized_round(self):
        self.save_initial()
        result = self.query()
        self.assertEqual(result.total_budget_units, 10000)
        self.assertEqual(result.total_basic_units, 10000)
        self.assertEqual(result.total_bonus_units, 0)
        self.assertEqual(result.included_round_ids, (1,))

    def test_multiple_rounds_separate_basic_and_bonus(self):
        self.save_initial()
        second = adaptive(self.registry)
        self.ledger.save_allocation(second)
        result = self.query()
        self.assertEqual(result.total_budget_units, 20000)
        self.assertEqual(result.total_basic_units, 12000)
        self.assertEqual(result.total_bonus_units, 8000)
        self.assertTrue(
            all(
                p.total_units == p.basic_units + p.bonus_units
                for p in result.participants
            )
        )

    def test_reference_three_round_example(self):
        registry = replace(
            self.registry,
            participants=tuple(
                replace(p, participant_id=name)
                for p, name in zip(
                    self.registry.participants, ("A/Calyx", "B/BeZero", "C/Sylvera")
                )
            ),
        )
        records = (
            initial(registry),
            adaptive(
                registry, 2, (Fraction(8, 100), Fraction(1, 100), Fraction(1, 100))
            ),
            adaptive(
                registry,
                3,
                (
                    Fraction(41936, 1000000),
                    Fraction(29032, 1000000),
                    Fraction(29032, 1000000),
                ),
            ),
        )
        for record in records:
            self.ledger.save_allocation(record)
        self.assertEqual(
            [p.total_units for p in records[2].payments], [4000, 3000, 3000]
        )
        result = self.query()
        self.assertEqual(
            [p.total_units for p in result.participants], [13748, 8126, 8126]
        )
        self.assertEqual(result.total_allocated_units, 30000)
        self.assertEqual(result.total_retained_units, 0)

    def test_retained_fallback_accumulation(self):
        self.save_initial()
        self.ledger.save_allocation(adaptive(self.registry, weights=(0, 0, 0)))
        result = self.query()
        self.assertEqual(
            (
                result.total_budget_units,
                result.total_allocated_units,
                result.total_retained_units,
            ),
            (20000, 12000, 8000),
        )

    def test_verified_zero_budget(self):
        self.save_initial(budget=0)
        result = self.query()
        self.assertEqual(result.total_allocated_units, 0)
        self.assertEqual(len(result.participants), 3)
        self.assertTrue(all(p.finalized_round_count == 1 for p in result.participants))

    def test_registered_zero_paid_participant_not_omitted(self):
        self.save_initial(exclusions=((self.registry.ids[1], "declared exclusion"),))
        result = self.query()
        self.assertEqual(result.participants[1].total_units, 0)
        self.assertEqual(result.participants[1].finalized_round_count, 1)

    def test_registered_run_without_allocations_is_provisional(self):
        self.ledger.register_run(initial(self.registry).request)
        result = self.query()
        self.assertEqual(result.coverage, "no_finalized_rounds")
        self.assertTrue(all(p.finalized_round_count == 0 for p in result.participants))

    def test_unknown_run_rejected(self):
        with self.assertRaises(LedgerIntegrityError):
            self.query()

    def test_duplicate_import_does_not_increase_total(self):
        record = self.save_initial()
        before = self.query()
        self.ledger.save_allocation(record)
        self.assertEqual(self.query(), before)

    def test_reopening_preserves_results(self):
        self.save_initial()
        before = self.query()
        with RewardLedger(self.path) as reopened:
            self.assertEqual(accumulate_unpaid(reopened, self.identity), before)

    def test_repeated_queries_do_not_write(self):
        self.save_initial()
        before = tuple(self.ledger._connection.iterdump())
        first = self.query()
        self.assertEqual(self.query(), first)
        self.assertEqual(tuple(self.ledger._connection.iterdump()), before)

    def test_exact_sources_and_deterministic_report_hash(self):
        record = self.save_initial()
        stored = self.ledger.get_allocation(self.identity, 1)
        result = self.query()
        self.assertEqual(result.source_allocations, ((1, stored.content_hash),))
        self.assertEqual(
            result.participants[0].source_allocations, result.source_allocations
        )
        self.assertEqual(result.content_sha256, self.query().content_sha256)
        self.assertEqual(result.precision, record.request.policy.precision)
        json.dumps(result.to_dict())

    def test_results_are_immutable(self):
        self.save_initial()
        result = self.query()
        with self.assertRaises(FrozenInstanceError):
            result.total_budget_units = 1

    def test_large_integer_values(self):
        self.save_initial(budget=MAX_UNITS)
        self.assertEqual(self.query().total_budget_units, MAX_UNITS)

    def test_total_budget_overflow_across_valid_rounds(self):
        self.save_initial(budget=MAX_UNITS)
        self.ledger.save_allocation(adaptive(self.registry, budget=1))
        with self.assertRaisesRegex(RewardValidationError, "64-bit"):
            self.query()

    def test_retained_and_allocated_combined_overflow(self):
        self.save_initial(budget=MAX_UNITS)
        self.ledger.save_allocation(
            adaptive(self.registry, weights=(0, 0, 0), budget=1)
        )
        with self.assertRaises(RewardValidationError):
            self.query()

    def test_missing_internal_round_flagged(self):
        self.save_initial()
        self.ledger.save_allocation(adaptive(self.registry, 3))
        result = self.query()
        self.assertEqual(result.missing_round_ids, (2,))
        self.assertEqual(result.coverage, "gaps")
        self.assertEqual(result.total_budget_units, 20000)

    def test_held_round_excluded_and_reported(self):
        self.save_initial()
        hold(self.ledger, adaptive(self.registry, 2))
        self.ledger.save_allocation(adaptive(self.registry, 3))
        result = self.query()
        self.assertEqual(result.included_round_ids, (1, 3))
        self.assertEqual(result.held_rounds, ((2, ("missing controller evidence",)),))
        self.assertEqual(result.missing_round_ids, ())

    def test_resolved_hold_not_reported_as_unresolved(self):
        self.save_initial()
        record = adaptive(self.registry)
        hold(self.ledger, record)
        self.ledger.save_allocation(record)
        self.assertEqual(self.query().held_rounds, ())

    def test_trailing_held_round_extends_observation_horizon(self):
        self.save_initial()
        hold(self.ledger, adaptive(self.registry, 4))
        result = self.query()
        self.assertEqual(result.through_round, 4)
        self.assertEqual(result.missing_round_ids, (2, 3))

    def test_explicit_horizon_only_reports_missing_rounds_not_budgets(self):
        self.save_initial()
        result = self.query(through_round=5)
        self.assertEqual(result.missing_round_ids, (2, 3, 4, 5))
        self.assertEqual(result.total_budget_units, 10000)

    def test_horizon_cannot_hide_known_evidence(self):
        self.save_initial()
        self.ledger.save_allocation(adaptive(self.registry, 3))
        with self.assertRaises(RewardValidationError):
            self.query(through_round=2)

    def test_invalid_horizon_rejected(self):
        self.save_initial()
        for horizon in (-1, 1.0, True):
            with self.assertRaises(RewardValidationError):
                self.query(through_round=horizon)

    def test_dynamic_counts(self):
        for n in (1, 2, 3, 4, 5, 10):
            with self.subTest(n=n):
                identity = replace(self.identity, run_id=f"size-{n}")
                registry = registry_for(n, identity)
                self.ledger.save_allocation(initial(registry))
                self.ledger.save_allocation(adaptive(registry))
                result = accumulate_unpaid(self.ledger, identity)
                self.assertEqual(len(result.participants), n)
                self.assertEqual(result.total_budget_units, 20000)

    def test_arbitrary_ids_string_clients_stable_order(self):
        registry = replace(
            self.registry,
            participants=tuple(
                replace(p, participant_id=name, client_id=f"node/{i}")
                for i, (p, name) in enumerate(
                    zip(self.registry.participants, ("z-org", "a/team", "x';--"))
                )
            ),
        )
        self.ledger.save_allocation(initial(registry))
        result = self.query()
        self.assertEqual(
            tuple(p.participant_id for p in result.participants), registry.ids
        )

    def test_different_experiments_isolated(self):
        self.save_initial()
        identity = replace(self.identity, experiment_id="other-experiment")
        self.ledger.save_allocation(initial(registry_for(3, identity), 500))
        self.assertEqual(self.query().total_budget_units, 10000)
        self.assertEqual(
            accumulate_unpaid(self.ledger, identity).total_budget_units, 500
        )

    def test_same_seed_new_attempt_isolated(self):
        self.save_initial()
        identity = replace(self.identity, run_id="retry-attempt")
        self.ledger.save_allocation(initial(registry_for(3, identity), 700))
        self.assertEqual(
            accumulate_unpaid(self.ledger, identity).total_budget_units, 700
        )
        self.assertEqual(self.query().total_budget_units, 10000)

    def test_scope_and_comparison_separation(self):
        self.save_initial()
        identity = replace(self.identity, scope=CalculationScope.COMPARISON)
        self.ledger.save_allocation(initial(registry_for(3, identity), 900))
        with self.assertRaises(RewardValidationError):
            accumulate_unpaid(self.ledger, identity)
        result = accumulate_unpaid(self.ledger, identity, include_comparison=True)
        self.assertEqual(result.total_budget_units, 900)
        self.assertIs(result.scope, CalculationScope.COMPARISON)
        self.assertEqual(self.query().total_budget_units, 10000)
        self.assertFalse(result.payable)

    def test_no_completion_or_settlement_authorization(self):
        self.save_initial()
        result = self.query()
        self.assertEqual(result.status, "provisional")
        self.assertFalse(result.payable)
        self.assertFalse(result.settlement_ready)

    def test_policy_registry_frozen(self):
        self.save_initial()
        changed = replace(self.registry, registry_version="changed")
        with self.assertRaises(LedgerConflict):
            self.ledger.save_allocation(adaptive(changed))
        self.assertEqual(self.query().total_budget_units, 10000)

    def test_tampered_lines_fail_without_writing(self):
        self.save_initial()
        connection = self.ledger._connection
        connection.execute("DROP TRIGGER lines_delete")
        connection.execute(
            "DELETE FROM allocation_lines WHERE participant_id=?",
            (self.registry.ids[0],),
        )
        before = tuple(connection.iterdump())
        with self.assertRaises(LedgerIntegrityError):
            self.query()
        self.assertEqual(tuple(connection.iterdump()), before)

    def test_tampered_evidence_detected(self):
        self.save_initial()
        self.ledger._connection.execute("DROP TRIGGER round_evidence_update")
        self.ledger._connection.execute(
            "UPDATE round_evidence SET evidence_json='invalid'"
        )
        with self.assertRaises(LedgerIntegrityError):
            self.query()

    def test_tampered_frozen_policy_detected_even_without_allocations(self):
        self.ledger.register_run(initial(self.registry).request)
        self.ledger._connection.execute("DROP TRIGGER policies_update")
        self.ledger._connection.execute("UPDATE policies SET precision='0.1'")
        with self.assertRaises(LedgerIntegrityError):
            self.query()

    def test_wrong_seed_for_same_run_rejected(self):
        self.save_initial()
        with self.assertRaises(LedgerIntegrityError):
            accumulate_unpaid(self.ledger, replace(self.identity, seed=99))

    def test_duplicate_source_round_defensively_rejected(self):
        self.save_initial()
        snapshot = self.ledger.read_run_snapshot(self.identity)
        duplicate = replace(
            snapshot, allocations=snapshot.allocations * 2, lines=snapshot.lines * 2
        )
        with patch.object(self.ledger, "read_run_snapshot", return_value=duplicate):
            with self.assertRaisesRegex(
                RewardValidationError, "duplicate finalized round"
            ):
                self.query()

    def test_duplicate_participant_line_defensively_rejected(self):
        self.save_initial()
        snapshot = self.ledger.read_run_snapshot(self.identity)
        r, lines = snapshot.lines[0]
        duplicate = replace(snapshot, lines=((r, lines + (lines[0],)),))
        with patch.object(self.ledger, "read_run_snapshot", return_value=duplicate):
            with self.assertRaisesRegex(RewardValidationError, "participant lines"):
                self.query()

    def test_missing_participant_line_defensively_rejected(self):
        self.save_initial()
        snapshot = self.ledger.read_run_snapshot(self.identity)
        r, lines = snapshot.lines[0]
        missing = replace(snapshot, lines=((r, lines[:-1]),))
        with patch.object(self.ledger, "read_run_snapshot", return_value=missing):
            with self.assertRaises(RewardValidationError):
                self.query()

    def test_invalid_warning_configuration_rejected(self):
        self.save_initial()
        with self.assertRaises(RewardValidationError):
            self.query(warning_thresholds={"negative_rounds": 3})

    def test_observation_horizon_does_not_assert_run_complete(self):
        self.save_initial()
        result = self.query(through_round=1)
        self.assertEqual(result.coverage, "observed_rounds_contiguous")
        self.assertEqual(result.status, "provisional")
        self.assertFalse(result.settlement_ready)

    def test_empty_registry_is_explicit_not_a_completed_training_claim(self):
        identity = replace(self.identity, run_id="empty-registry")
        record = initial(registry_for(0, identity))
        self.ledger.register_run(record.request)
        result = accumulate_unpaid(self.ledger, identity)
        self.assertEqual(result.participants, ())
        self.assertEqual(result.coverage, "no_finalized_rounds")
        self.assertFalse(result.settlement_ready)

    def test_no_training_dataset_or_network_dependency(self):
        code = "import sys; import src.rewards.accumulation; assert not {'xgboost','flwr','web3','rizemind','src.v7_runtime','src.client'}.intersection(sys.modules)"
        result = subprocess.run(
            [sys.executable, "-c", code], capture_output=True, text=True, check=False
        )
        self.assertEqual(result.returncode, 0, result.stderr)
        self.save_initial()
        with (
            patch("builtins.open", side_effect=AssertionError("dataset access")),
            patch("socket.socket.connect", side_effect=AssertionError("network")),
        ):
            self.assertEqual(self.query().total_budget_units, 10000)

    def test_read_snapshot_is_consistent_during_concurrent_append(self):
        self.save_initial()
        original = self.ledger._read
        appended = False

        def read(*args):
            nonlocal appended
            if not appended:
                appended = True
                with RewardLedger(self.path) as writer:
                    writer.save_allocation(adaptive(self.registry))
            return original(*args)

        with patch.object(self.ledger, "_read", side_effect=read):
            first = self.query()
        self.assertEqual(first.included_round_ids, (1,))
        self.assertEqual(self.query().included_round_ids, (1, 2))


class V7AccumulationIntegrationTests(unittest.TestCase):
    def test_synthetic_v7_round1_and_adaptive_records(self):
        from src.rewards.adapters.v7 import V7Adapter, participant_registry
        from src.rewards.allocation import allocate_round1
        from src.rewards.framework import evaluate_round
        from src.rewards.metrics import EvaluationSpec
        from src.rewards.runner import run_offline
        from tests.test_reward_runner import make_bundle, synthetic_context

        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            bundle, output = root / "inputs", root / "evidence"
            pin = make_bundle(bundle, rounds=2)
            identity, registry = synthetic_context()
            with patch.dict(os.environ, {"V7_PHASE_GATEWAY": ""}):
                training = run_offline(
                    bundle_root=bundle,
                    expected_manifest_sha256=pin,
                    identity=identity,
                    registry=registry,
                    output=output,
                )
            adapter = V7Adapter(output, bundle, registry)
            request = RoundRequest(
                identity,
                1,
                participant_registry(identity, registry),
                FrameworkPolicy(),
                adapter.adapter_id,
                training.run_manifest,
                training.round_manifests[0],
            )
            first = allocate_round1(
                evidence_root=output,
                identity=identity,
                registry=registry,
                budget_units=10000,
                expected_run_manifest_sha256=training.run_manifest.sha256,
                expected_round_manifest_sha256=training.round_manifests[0].sha256,
            )
            request2 = replace(
                request, round_id=2, evidence_reference=training.round_manifests[1]
            )
            utilities = evaluate_round(
                adapter, request2, EvaluationSpec("macro_f1", (0, 1, 2))
            )
            attribution = calculate_shapley(
                utilities,
                expected_request=request2,
                expected_utility_sha256=utility_set_sha256(utilities),
            )
            second = allocate(attribution)
            before = {p: p.read_bytes() for p in output.rglob("*") if p.is_file()}
            with RewardLedger(root / "ledger.sqlite3") as ledger:
                ledger.save_allocation(first, request=request)
                ledger.save_allocation(second)
                database_before = tuple(ledger._connection.iterdump())
                with (
                    patch("xgboost.train", side_effect=AssertionError("training")),
                    patch(
                        "src.client.FlowerClient.fit",
                        side_effect=AssertionError("training"),
                    ),
                    patch(
                        "src.server._safe_swarm_distribute",
                        side_effect=AssertionError("blockchain"),
                    ),
                    patch(
                        "src.server._submit_contract_transaction",
                        side_effect=AssertionError("blockchain"),
                    ),
                    patch(
                        "builtins.open",
                        side_effect=AssertionError("model or dataset read"),
                    ),
                    patch(
                        "socket.socket.connect", side_effect=AssertionError("network")
                    ),
                ):
                    result = accumulate_unpaid(ledger, identity)
                self.assertEqual(result.total_budget_units, 20000)
                self.assertEqual(result.included_round_ids, (1, 2))
                self.assertEqual(
                    result.total_allocated_units + result.total_retained_units, 20000
                )
                self.assertTrue(
                    all(len(p.history.entries) == 1 for p in result.participants)
                )
                self.assertEqual(tuple(ledger._connection.iterdump()), database_before)
                for p in result.participants:
                    original = next(
                        a
                        for a in first.allocations
                        if a.participation.agency_id == p.participant_id
                    )
                    current = next(
                        a
                        for a in second.payments
                        if a.participant_id == p.participant_id
                    )
                    self.assertEqual(
                        p.total_units, original.total_units + current.total_units
                    )
            self.assertEqual(
                before, {p: p.read_bytes() for p in output.rglob("*") if p.is_file()}
            )
