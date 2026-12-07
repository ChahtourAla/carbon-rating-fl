from __future__ import annotations

import unittest
from dataclasses import FrozenInstanceError, replace
from decimal import Decimal

from src.rewards.schema import (
    AccumulatedRewards,
    AgencyAllocation,
    AgencyRegistration,
    AgencyRegistry,
    AgencyTotal,
    AllocationMethod,
    ArtifactReference,
    CalculationScope,
    FinalSettlement,
    GiniMeasurement,
    OfflineSettlementApproval,
    ParticipationEligibility,
    RewardValidationError,
    RoundAllocationReference,
    RoundEvidence,
    RoundRewardAllocation,
    RoundRewardStatus,
    RunIdentity,
    SettlementStatus,
    SignedContribution,
    TrainingCompletionOutcome,
    TrainingRun,
    TrainingStatus,
    TransferStatus,
    UnpaidStatus,
    UpdateReference,
)

AGENCIES = ("calyx", "bezero", "sylvera")


def artifact(name="evidence.json"):
    return ArtifactReference(name, "a" * 64)


def identity(scope=CalculationScope.SIMULATION):
    return RunIdentity("experiment", "attempt_001", "adaptive_v1", scope, 42)


def eligibility(index=0, eligible=True):
    return ParticipationEligibility(
        AGENCIES[index],
        index,
        eligible,
        eligible,
        eligible,
        eligible,
        "synthetic example",
        artifact(),
    )


def round1():
    return RoundRewardAllocation(
        identity(),
        "allocation_1",
        1,
        "snapshot_1",
        artifact(),
        RoundRewardStatus.FINALIZED_UNPAID,
        AllocationMethod.ROUND1_EQUAL,
        10000,
        0,
        tuple(
            AgencyAllocation(eligibility(i), amount, 0, None)
            for i, amount in enumerate((3334, 3333, 3333))
        ),
        None,
        None,
        AGENCIES,
        None,
        round_completed=True,
        required_evidence_complete=True,
    )


def accumulated():
    return AccumulatedRewards(
        identity(),
        UnpaidStatus.UNPAID,
        (RoundAllocationReference(1, "allocation_1", artifact()),),
        tuple(
            AgencyTotal(agency, amount)
            for agency, amount in zip(AGENCIES, (3334, 3333, 3333))
        ),
        10000,
        0,
        None,
    )


def completion(status=TrainingStatus.SUCCESS_FULL):
    return TrainingCompletionOutcome(
        identity(), status, 1, (1,), "synthetic outcome", artifact()
    )


def settlement():
    return FinalSettlement(
        identity(),
        "settlement_1",
        SettlementStatus.DRAFT,
        completion(),
        accumulated(),
        artifact("settlement.json"),
        None,
        None,
    )


class RewardSchemaTests(unittest.TestCase):
    def test_status_groups_are_distinct_even_when_values_overlap(self):
        self.assertNotEqual(TrainingStatus.FAILED, TransferStatus.FAILED)
        self.assertNotEqual(RoundRewardStatus.HELD, SettlementStatus.HELD)
        with self.assertRaises(RewardValidationError):
            replace(round1(), status=SettlementStatus.HELD)
        with self.assertRaises(RewardValidationError):
            replace(completion(), status=TransferStatus.FAILED)

    def test_required_identifiers_seed_and_scope_are_checked(self):
        for field in ("experiment_id", "run_id", "policy_version"):
            for value in ("", "  ", " surrounded ", None, 1):
                with self.subTest(field=field, value=value):
                    with self.assertRaises(RewardValidationError):
                        replace(identity(), **{field: value})
        for value in (-1, True, "42"):
            with self.assertRaises(RewardValidationError):
                replace(identity(), seed=value)
        self.assertIsNone(replace(identity(), seed=None).seed)
        with self.assertRaises(RewardValidationError):
            replace(identity(), scope="simulation")

    def test_comparison_is_separate_and_real_entitlement_is_disabled(self):
        comparison = identity(CalculationScope.COMPARISON)
        self.assertNotEqual(identity(), comparison)
        with self.assertRaises(RewardValidationError):
            identity(CalculationScope.AUTHORIZED_ENTITLEMENT)
        with self.assertRaises(RewardValidationError):
            replace(
                settlement(),
                identity=comparison,
                completion=replace(completion(), identity=comparison),
                accumulated=replace(accumulated(), identity=comparison),
            )

    def test_references_are_relative_and_hashes_are_well_formed(self):
        self.assertEqual(artifact("models/update.json").path, "models/update.json")
        for value in (
            "../private.csv",
            "models/../../secret",
            "C:\\secret",
            "/secret",
            "\\\\host\\share",
            "file:secret",
            ".",
        ):
            with self.subTest(value=value), self.assertRaises(RewardValidationError):
                artifact(value)
        for value in ("", "x" * 64, "A" * 64, None):
            with self.assertRaises(RewardValidationError):
                ArtifactReference("file.json", value)

    def test_registry_and_partitions_are_structurally_validated(self):
        agencies = tuple(
            AgencyRegistration(a, a.title(), i) for i, a in enumerate(AGENCIES)
        )
        registry = AgencyRegistry("registry_v1", agencies)
        self.assertEqual(len(registry.agencies), 3)
        with self.assertRaises(RewardValidationError):
            AgencyRegistry("registry_v1", (agencies[0], agencies[0], agencies[2]))
        with self.assertRaises(RewardValidationError):
            replace(agencies[1], partition_id=0)
        with self.assertRaises(RewardValidationError):
            replace(agencies[0], partition_id=False)
        with self.assertRaises(RewardValidationError):
            AgencyRegistry("registry_v1", agencies[:2])
        with self.assertRaises(RewardValidationError):
            AgencyRegistry("registry_v1", list(agencies))

    def test_conflicting_participant_identities_are_rejected(self):
        agencies = tuple(
            AgencyRegistration(a, a, i, participant_identity="same")
            for i, a in enumerate(AGENCIES)
        )
        with self.assertRaises(RewardValidationError):
            AgencyRegistry("registry_v1", agencies)
        with self.assertRaises(RewardValidationError):
            AgencyRegistration("calyx", "Calyx", 0, registration_verified=True)

    def test_wallet_operations_remain_unconfigured(self):
        for changes in (
            {"wallet_address": "0xnot_a_verified_wallet"},
            {"wallet_ownership_verified": True},
        ):
            with self.assertRaises(RewardValidationError):
                AgencyRegistration("calyx", "Calyx", 0, **changes)

    def test_training_run_integer_budgets_and_precision(self):
        registry = AgencyRegistry(
            "v1", tuple(AgencyRegistration(a, a, i) for i, a in enumerate(AGENCIES))
        )
        run = TrainingRun(
            identity(),
            registry,
            2,
            (10000, 0),
            Decimal("0.01"),
            artifact(),
            artifact(),
            artifact(),
        )
        self.assertEqual(run.round_budgets_units, (10000, 0))
        for budgets in ((-1, 0), (True, 0), (1.0, 0), (10000,), [10000, 0]):
            with (
                self.subTest(budgets=budgets),
                self.assertRaises(RewardValidationError),
            ):
                replace(run, round_budgets_units=budgets)
        for precision in (
            Decimal(0),
            Decimal("-0.01"),
            Decimal("NaN"),
            Decimal("0.03"),
            0.01,
        ):
            with self.assertRaises(RewardValidationError):
                replace(run, precision=precision)

    def test_eligibility_requires_accepted_update_identity_and_evidence(self):
        self.assertTrue(eligibility().basic_eligible)
        for changes in (
            {"identity_verified": False},
            {"update_accepted": False},
            {"evidence_reference": None},
        ):
            with self.assertRaises(RewardValidationError):
                replace(eligibility(), **changes)
        with self.assertRaises(RewardValidationError):
            replace(eligibility(eligible=False), bonus_eligible=True)

    def test_complete_adaptive_round_needs_three_updates_and_starting_model(self):
        updates = tuple(
            UpdateReference(a, i, artifact(f"updates/{a}.json"))
            for i, a in enumerate(AGENCIES)
        )
        evidence = RoundEvidence(
            identity(),
            2,
            "snapshot",
            artifact(),
            artifact("start.json"),
            updates,
            tuple(eligibility(i) for i in range(3)),
            artifact("end.json"),
            True,
            artifact(),
        )
        for changes in (
            {"starting_model": None},
            {"updates": updates[:2]},
            {"completion_reference": None},
            {"resulting_model": None},
            {"participation": ()},
            {"updates": (updates[0], updates[0], updates[2])},
        ):
            with (
                self.subTest(changes=changes),
                self.assertRaises(RewardValidationError),
            ):
                replace(evidence, **changes)
        self.assertIsNone(
            replace(evidence, round_id=1, starting_model=None).starting_model
        )
        incomplete = replace(
            evidence,
            completed=False,
            starting_model=None,
            resulting_model=None,
            completion_reference=None,
            updates=(),
            participation=(),
        )
        self.assertFalse(incomplete.completed)

    def test_signed_negative_is_preserved_with_zero_bonus(self):
        contribution = SignedContribution(
            "calyx", Decimal("-0.03"), True, Decimal(0), artifact()
        )
        allocation = AgencyAllocation(eligibility(), 100, 0, contribution)
        self.assertEqual(allocation.contribution.signed_value, Decimal("-0.03"))
        self.assertTrue(allocation.participation.basic_eligible)
        with self.assertRaises(RewardValidationError):
            replace(allocation, bonus_units=1)
        with self.assertRaises(RewardValidationError):
            replace(contribution, bonus_score=Decimal("0.03"))

    def test_tiny_positive_scores_are_not_thresholded(self):
        tiny = Decimal("0.000000000000000000000000000000000000001")
        contribution = SignedContribution("calyx", tiny, True, tiny, artifact())
        self.assertEqual(contribution.bonus_score, tiny)
        with self.assertRaises(RewardValidationError):
            replace(contribution, bonus_score=Decimal(0))
        self.assertEqual(
            replace(
                contribution, bonus_eligible=False, bonus_score=Decimal(0)
            ).signed_value,
            tiny,
        )

    def test_nonfinite_and_float_contribution_scores_are_rejected(self):
        for value in (Decimal("NaN"), Decimal("Infinity"), 0.01, True):
            with self.assertRaises(RewardValidationError):
                SignedContribution("calyx", value, True, Decimal(0), artifact())

    def test_ineligible_and_wrong_agency_payment_records_are_rejected(self):
        with self.assertRaises(RewardValidationError):
            AgencyAllocation(eligibility(eligible=False), 1, 0, None)
        with self.assertRaises(RewardValidationError):
            AgencyAllocation(
                eligibility(),
                1,
                0,
                SignedContribution("bezero", Decimal(0), True, Decimal(0), artifact()),
            )
        for units in (-1, True, 1.5):
            with self.assertRaises(RewardValidationError):
                AgencyTotal("calyx", units)

    def test_unavailable_gini_is_not_zero(self):
        gini = GiniMeasurement(None, None, AGENCIES, "no positive bonus scores")
        self.assertIsNone(gini.normalized)
        with self.assertRaises(RewardValidationError):
            replace(gini, unavailable_reason=None)
        with self.assertRaises(RewardValidationError):
            replace(gini, standard=Decimal(0))
        with self.assertRaises(RewardValidationError):
            GiniMeasurement(Decimal(0), Decimal(0), AGENCIES, "undefined")
        with self.assertRaises(RewardValidationError):
            GiniMeasurement(Decimal("-0.1"), Decimal(0), AGENCIES, None)

    def test_round1_records_have_no_adaptive_fields(self):
        allocation = round1()
        self.assertEqual(allocation.budget_units, 10000)
        with self.assertRaises(RewardValidationError):
            replace(allocation, method=AllocationMethod.ADAPTIVE)
        with self.assertRaises(RewardValidationError):
            replace(allocation, basic_fraction=Decimal(1))
        with self.assertRaises(RewardValidationError):
            replace(allocation, round_id=2)

    def test_finalized_record_reconciles_budget_and_unique_agencies(self):
        allocation = round1()
        for changes in (
            {"budget_units": -1},
            {"budget_units": 9999},
            {"retained_units": None},
            {"allocations": allocation.allocations[:2]},
            {"hold_reason": "missing"},
            {"allocations": (allocation.allocations[0],) * 3},
            {"tie_break_order": ("calyx",) * 3},
            {"round_completed": False},
            {"required_evidence_complete": False},
        ):
            with (
                self.subTest(changes=changes),
                self.assertRaises(RewardValidationError),
            ):
                replace(allocation, **changes)

    def test_held_record_has_no_finalized_amounts(self):
        held = replace(
            round1(),
            status=RoundRewardStatus.HELD,
            allocations=(),
            retained_units=None,
            hold_reason="required evidence missing",
        )
        self.assertEqual(held.status, RoundRewardStatus.HELD)
        with self.assertRaises(RewardValidationError):
            replace(held, retained_units=0)
        with self.assertRaises(RewardValidationError):
            replace(held, hold_reason=None)

    def test_fallback_record_keeps_signed_values_and_unavailable_gini(self):
        lines = tuple(
            AgencyAllocation(
                eligibility(i),
                amount,
                0,
                SignedContribution(a, Decimal("-0.01"), True, Decimal(0), artifact()),
            )
            for i, (a, amount) in enumerate(zip(AGENCIES, (667, 667, 666)))
        )
        fallback = replace(
            round1(),
            round_id=2,
            method=AllocationMethod.NO_POSITIVE_FALLBACK,
            allocations=lines,
            retained_units=8000,
            basic_fraction=Decimal("0.20"),
            contribution_gini=GiniMeasurement(
                None, None, AGENCIES, "no positive scores"
            ),
        )
        self.assertEqual(fallback.retained_units, 8000)
        with self.assertRaises(RewardValidationError):
            replace(
                fallback,
                contribution_gini=GiniMeasurement(
                    Decimal(0), Decimal(0), AGENCIES, None
                ),
            )
        with self.assertRaises(RewardValidationError):
            replace(fallback, basic_fraction=Decimal("0.40"))
        with self.assertRaises(RewardValidationError):
            replace(
                fallback,
                allocations=tuple(
                    replace(a, basic_units=a.basic_units * 5) for a in lines
                ),
                retained_units=0,
            )

    def test_supplied_adaptive_record_uses_the_gini_rule(self):
        scores = (Decimal("0.08"), Decimal("0.01"), Decimal("0.01"))
        lines = tuple(
            AgencyAllocation(
                eligibility(i),
                basic,
                bonus,
                SignedContribution(a, scores[i], True, scores[i], artifact()),
            )
            for i, (a, basic, bonus) in enumerate(
                zip(AGENCIES, (1134, 1133, 1133), (5280, 660, 660))
            )
        )
        allocation = replace(
            round1(),
            round_id=2,
            method=AllocationMethod.ADAPTIVE,
            allocations=lines,
            basic_fraction=Decimal("0.34"),
            contribution_gini=GiniMeasurement(
                Decimal("0.4666666666666667"), Decimal("0.70"), AGENCIES, None
            ),
        )
        self.assertEqual(
            allocation.allocations[0].basic_units
            + allocation.allocations[0].bonus_units,
            6414,
        )
        with self.assertRaises(RewardValidationError):
            replace(allocation, basic_fraction=Decimal("0.20"))

    def test_round1_equal_payment_consistency_is_checked(self):
        with self.assertRaises(RewardValidationError):
            replace(
                round1(),
                allocations=(
                    AgencyAllocation(eligibility(0), 10000, 0, None),
                    AgencyAllocation(eligibility(1), 0, 0, None),
                    AgencyAllocation(eligibility(2), 0, 0, None),
                ),
            )

    def test_no_eligible_record_retains_the_full_budget(self):
        lines = tuple(
            AgencyAllocation(
                eligibility(i, eligible=False),
                0,
                0,
                SignedContribution(a, Decimal("0.01"), False, Decimal(0), artifact()),
            )
            for i, a in enumerate(AGENCIES)
        )
        allocation = replace(
            round1(),
            round_id=2,
            method=AllocationMethod.NO_ELIGIBLE,
            allocations=lines,
            retained_units=10000,
            contribution_gini=GiniMeasurement(None, None, (), "no eligible agencies"),
        )
        self.assertEqual(allocation.retained_units, allocation.budget_units)
        with self.assertRaises(RewardValidationError):
            replace(allocation, retained_units=0)

    def test_zero_budget_record_is_distinct_from_missing_evidence(self):
        allocation = round1()
        zero = replace(
            allocation,
            budget_units=0,
            allocations=tuple(
                replace(a, basic_units=0) for a in allocation.allocations
            ),
        )
        self.assertIs(zero.status, RoundRewardStatus.FINALIZED_UNPAID)
        with self.assertRaises(RewardValidationError):
            replace(zero, required_evidence_complete=False)

    def test_accumulated_records_require_unique_sources_and_reconciliation(self):
        totals = accumulated()
        self.assertEqual(totals.agency_totals[0].unpaid_units, 3334)
        for changes in (
            {"source_allocations": totals.source_allocations * 2},
            {"source_allocations": ()},
            {"included_budget_units": 9999},
            {"agency_totals": totals.agency_totals[:2]},
            {"status": UnpaidStatus.HELD},
        ):
            with (
                self.subTest(changes=changes),
                self.assertRaises(RewardValidationError),
            ):
                replace(totals, **changes)
        self.assertEqual(
            replace(totals, status=UnpaidStatus.HELD, hold_reason="run failed").status,
            UnpaidStatus.HELD,
        )

    def test_success_and_early_stopping_need_consistent_completion_records(self):
        with self.assertRaises(RewardValidationError):
            replace(completion(), completion_reference=None)
        with self.assertRaises(RewardValidationError):
            replace(completion(), planned_rounds=60)
        early = replace(
            completion(),
            status=TrainingStatus.SUCCESS_EARLY_STOP,
            planned_rounds=60,
            early_stopping_verified=True,
        )
        self.assertEqual(early.completed_rounds, (1,))
        with self.assertRaises(RewardValidationError):
            replace(early, early_stopping_verified=False)
        with self.assertRaises(RewardValidationError):
            replace(early, completed_rounds=(1, 3))
        with self.assertRaises(RewardValidationError):
            replace(early, status=TrainingStatus.FAILED)

    def test_successful_training_can_have_held_rewards(self):
        draft = settlement()
        held = replace(
            draft,
            status=SettlementStatus.HELD,
            accumulated=replace(
                accumulated(),
                status=UnpaidStatus.HELD,
                hold_reason="reward evidence missing",
            ),
            hold_reason="reward evidence missing",
        )
        self.assertEqual(held.completion.status, TrainingStatus.SUCCESS_FULL)
        with self.assertRaises(RewardValidationError):
            replace(held, status=SettlementStatus.DRAFT, hold_reason=None)

    def test_failed_interrupted_running_unknown_runs_cannot_have_ready_settlement(self):
        for status in (
            TrainingStatus.FAILED,
            TrainingStatus.INTERRUPTED,
            TrainingStatus.RUNNING,
            TrainingStatus.UNKNOWN,
        ):
            with self.subTest(status=status):
                outcome = completion(status)
                with self.assertRaises(RewardValidationError):
                    replace(settlement(), completion=outcome)
                totals = accumulated()
                if status in (TrainingStatus.FAILED, TrainingStatus.INTERRUPTED):
                    totals = replace(
                        totals,
                        status=UnpaidStatus.HELD,
                        hold_reason="training did not succeed",
                    )
                held = replace(
                    settlement(),
                    completion=outcome,
                    accumulated=totals,
                    status=SettlementStatus.HELD,
                    hold_reason="not successful",
                )
                self.assertEqual(held.status, SettlementStatus.HELD)

    def test_settlement_requires_all_rounds_and_matching_run(self):
        with self.assertRaises(RewardValidationError):
            replace(
                settlement(),
                completion=replace(
                    completion(), planned_rounds=2, completed_rounds=(1, 2)
                ),
            )
        with self.assertRaises(RewardValidationError):
            replace(
                settlement(),
                accumulated=replace(
                    accumulated(),
                    identity=replace(identity(), run_id="another_attempt"),
                ),
            )

    def test_offline_approval_is_bound_to_exact_snapshot(self):
        draft = settlement()
        approval = OfflineSettlementApproval(
            identity(),
            draft.settlement_id,
            "simulation_reviewer",
            draft.snapshot,
            "2026-11-12T12:00:00+00:00",
        )
        approved = replace(
            draft, status=SettlementStatus.OFFLINE_APPROVED, approval=approval
        )
        self.assertEqual(approved.transfer_status, TransferStatus.NOT_SUBMITTED)
        with self.assertRaises(RewardValidationError):
            replace(draft, status=SettlementStatus.OFFLINE_APPROVED)
        with self.assertRaises(RewardValidationError):
            replace(approved, snapshot=artifact("changed.json"))
        with self.assertRaises(RewardValidationError):
            replace(approved, status=SettlementStatus.HELD, hold_reason="failed later")
        with self.assertRaises(RewardValidationError):
            replace(approval, approved_at="2026-11-12T12:00:00")

    def test_future_transfer_statuses_exist_but_are_not_allowed(self):
        for status in TransferStatus:
            if status is TransferStatus.NOT_SUBMITTED:
                continue
            with self.subTest(status=status), self.assertRaises(RewardValidationError):
                replace(round1(), transfer_status=status)
            with self.subTest(status=status), self.assertRaises(RewardValidationError):
                replace(settlement(), transfer_status=status)

    def test_records_are_immutable(self):
        with self.assertRaises(FrozenInstanceError):
            accumulated().included_budget_units = 20000


if __name__ == "__main__":
    unittest.main()
