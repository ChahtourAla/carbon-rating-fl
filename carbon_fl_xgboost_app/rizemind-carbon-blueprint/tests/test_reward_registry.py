from __future__ import annotations

import ast
import hashlib
import itertools
import subprocess
import sys
import unittest
from dataclasses import FrozenInstanceError, replace
from decimal import Decimal
from pathlib import Path

from src.rewards.registry import (
    ParticipationCheckStatus,
    ReplayParticipationEvidence,
    SubmissionStatus,
    SubmittedUpdate,
    check_round_participation,
    create_registry,
    resolve_bonus_eligibility,
)
from src.rewards.schema import (
    AGENCY_PARTITIONS,
    AgencyRegistry,
    ArtifactReference,
    CalculationScope,
    IdentityEvidenceKind,
    ParticipationEligibility,
    RewardValidationError,
    RoundEvidence,
    RunIdentity,
    UpdateReference,
)

AGENCIES = ("calyx", "bezero", "sylvera")
ROOT = Path(__file__).resolve().parents[1]


def reference(name):
    # Hash of a synthetic fixture label, not a claim about an existing file.
    return ArtifactReference(name, hashlib.sha256(name.encode("utf-8")).hexdigest())


class RewardRegistryTests(unittest.TestCase):
    def setUp(self):
        self.identity = RunIdentity(
            "simulation", "attempt_1", "adaptive_v1", CalculationScope.SIMULATION, 42
        )
        self.registry = create_registry(
            "registry_v1",
            participant_identities={a: f"synthetic:{a}" for a in AGENCIES},
        )
        self.submissions = tuple(
            SubmittedUpdate(
                f"submission_{i}",
                self.identity,
                2,
                agency,
                i,
                f"synthetic:{agency}",
                reference(f"updates/{agency}.json"),
                reference(f"identity/{agency}.json"),
                IdentityEvidenceKind.SIMULATED,
            )
            for i, agency in enumerate(AGENCIES)
        )
        self.evidence = tuple(
            ReplayParticipationEvidence(
                self.identity,
                2,
                self.registry.registry_version,
                agency,
                i,
                f"synthetic:{agency}",
                self.submissions[i].update_reference.sha256,
                self.submissions[i].identity_reference,
                reference(f"validation/{agency}.json"),
                True,
                True,
                "synthetic replay checks accepted update",
            )
            for i, agency in enumerate(AGENCIES)
        )

    def check(self, submissions=None, evidence=None, registry=None, **kwargs):
        return check_round_participation(
            self.registry if registry is None else registry,
            identity=kwargs.pop("identity", self.identity),
            round_id=kwargs.pop("round_id", 2),
            submissions=self.submissions if submissions is None else submissions,
            replay_evidence=self.evidence if evidence is None else evidence,
            **kwargs,
        )

    def test_mapping_matches_actual_v7_without_importing_training(self):
        tree = ast.parse((ROOT / "src/v7_bundle.py").read_text(encoding="utf-8"))
        mapping = next(
            ast.literal_eval(node.value)
            for node in tree.body
            if isinstance(node, ast.Assign)
            and any(
                isinstance(t, ast.Name) and t.id == "AGENCIES" for t in node.targets
            )
        )
        self.assertEqual(
            AGENCY_PARTITIONS, tuple((agency, i) for i, agency in enumerate(mapping))
        )
        self.assertEqual(
            tuple((a.agency_id, a.partition_id) for a in self.registry.agencies),
            AGENCY_PARTITIONS,
        )

    def test_empty_registry_configuration_does_not_invent_identities(self):
        registry = create_registry("unconfigured")
        self.assertTrue(
            all(
                a.participant_identity is None and not a.registration_verified
                for a in registry.agencies
            )
        )
        result = self.check(registry=registry, evidence=())
        self.assertIs(result.status, ParticipationCheckStatus.HELD)
        self.assertTrue(all(not p.basic_eligible for p in result.participation))
        self.assertTrue(
            all(d.reason == "registry_identity_unconfigured" for d in result.decisions)
        )

    def test_duplicate_ids_partitions_and_identities_are_rejected(self):
        with self.assertRaises(RewardValidationError):
            AgencyRegistry(
                "duplicate",
                (
                    self.registry.agencies[0],
                    self.registry.agencies[0],
                    self.registry.agencies[2],
                ),
            )
        with self.assertRaises(RewardValidationError):
            replace(self.registry.agencies[1], partition_id=0)
        for identities in (
            {"calyx": "same", "bezero": "same", "sylvera": "third"},
            {"calyx": "Same", "bezero": "same", "sylvera": "third"},
        ):
            with self.assertRaises(RewardValidationError):
                create_registry("duplicate", participant_identities=identities)

    def test_aliases_and_missing_registry_entries_are_not_registered(self):
        for identities in (
            {"calyx-1": "a", "bezero": "b", "sylvera": "c"},
            {"calyx": "a"},
        ):
            with self.assertRaises(RewardValidationError):
                create_registry("invalid", participant_identities=identities)

    def test_display_names_do_not_determine_identity(self):
        registry = create_registry(
            "registry_v1",
            participant_identities={a: f"synthetic:{a}" for a in AGENCIES},
            display_names={a: "same display name" for a in AGENCIES},
        )
        self.assertEqual(self.check(registry=registry), self.check())

    def test_valid_round_has_three_simulated_slots_and_no_real_verification(self):
        result = self.check()
        self.assertIs(result.status, ParticipationCheckStatus.COMPLETE)
        self.assertEqual(tuple(p.agency_id for p in result.participation), AGENCIES)
        self.assertEqual(
            sum(d.status is SubmissionStatus.ACCEPTED for d in result.decisions), 3
        )
        for participant in result.participation:
            self.assertTrue(participant.update_accepted)
            self.assertTrue(participant.basic_eligible)
            self.assertFalse(participant.bonus_eligible)  # Score has not been supplied.
            self.assertFalse(participant.identity_verified)
            self.assertIs(
                participant.identity_evidence_kind, IdentityEvidenceKind.SIMULATED
            )
            self.assertEqual(participant.identity_context, self.identity)
            self.assertEqual(participant.round_id, 2)

    def test_same_message_retry_is_one_slot_with_occurrence_count(self):
        result = self.check(submissions=self.submissions + (self.submissions[0],) * 3)
        self.assertIs(result.status, ParticipationCheckStatus.COMPLETE)
        self.assertEqual(len(result.decisions), 3)
        self.assertEqual(result.decisions[0].occurrences, 4)
        self.assertEqual(len(result.participation), 3)

    def test_same_update_with_new_message_id_does_not_grant_extra_eligibility(self):
        retry = replace(self.submissions[0], submission_id="another_retry")
        result = self.check(submissions=self.submissions + (retry,))
        self.assertIs(result.status, ParticipationCheckStatus.COMPLETE)
        self.assertEqual(
            sum(d.status is SubmissionStatus.ACCEPTED for d in result.decisions), 3
        )
        duplicate = next(
            d for d in result.decisions if d.status is SubmissionStatus.IDENTICAL_RETRY
        )
        self.assertFalse(duplicate.participation.basic_eligible)
        self.assertFalse(duplicate.participation.bonus_eligible)
        self.assertEqual(sum(p.basic_eligible for p in result.participation), 3)

    def test_identical_content_hash_under_another_path_is_not_an_extra_slot(self):
        retry = replace(
            self.submissions[0],
            submission_id="retry",
            update_reference=ArtifactReference(
                "copied.json", self.submissions[0].update_reference.sha256
            ),
        )
        result = self.check(submissions=self.submissions + (retry,))
        self.assertEqual(
            sum(d.status is SubmissionStatus.IDENTICAL_RETRY for d in result.decisions),
            1,
        )
        self.assertEqual(
            sum(d.status is SubmissionStatus.ACCEPTED for d in result.decisions), 3
        )

    def test_conflicting_accepted_updates_hold_the_agency_without_first_wins(self):
        conflicting = replace(
            self.submissions[0],
            submission_id="conflict",
            update_reference=reference("updates/conflict.json"),
        )
        binding = replace(
            self.evidence[0], update_sha256=conflicting.update_reference.sha256
        )
        result = self.check(
            submissions=self.submissions + (conflicting,),
            evidence=self.evidence + (binding,),
        )
        self.assertIs(result.status, ParticipationCheckStatus.HELD)
        self.assertFalse(result.participation[0].basic_eligible)
        self.assertEqual(
            sum(
                d.status is SubmissionStatus.CONFLICTING_DUPLICATE
                for d in result.decisions
            ),
            2,
        )
        self.assertEqual(
            sum(d.status is SubmissionStatus.ACCEPTED for d in result.decisions), 2
        )

    def test_reused_message_id_with_different_content_is_a_conflict(self):
        conflicting = replace(
            self.submissions[0], update_reference=reference("different.json")
        )
        result = self.check(submissions=self.submissions + (conflicting,))
        self.assertIs(result.status, ParticipationCheckStatus.HELD)
        self.assertEqual(
            sum(
                d.status is SubmissionStatus.CONFLICTING_DUPLICATE
                for d in result.decisions
            ),
            2,
        )
        self.assertFalse(result.participation[0].basic_eligible)

    def test_conflicting_accepted_updates_are_independent_of_arrival_order(self):
        other = replace(
            self.submissions[0],
            submission_id="other_update",
            update_reference=reference("other_update.json"),
        )
        bindings = self.evidence + (
            replace(self.evidence[0], update_sha256=other.update_reference.sha256),
        )
        messages = self.submissions + (other,)
        expected = self.check(submissions=messages, evidence=bindings)
        for permutation in itertools.permutations(messages):
            self.assertEqual(
                self.check(submissions=permutation, evidence=tuple(reversed(bindings))),
                expected,
            )

    def test_two_agencies_cannot_claim_one_partition(self):
        wrong = replace(self.submissions[2], claimed_partition_id=1)
        result = self.check(submissions=self.submissions[:2] + (wrong,))
        self.assertIs(result.status, ParticipationCheckStatus.HELD)
        self.assertEqual(result.decisions[2].reason, "wrong_partition")
        self.assertFalse(result.participation[2].update_accepted)

    def test_partition_alone_cannot_identify_the_submitter(self):
        forged = replace(
            self.submissions[0], claimed_participant_identity="synthetic:bezero"
        )
        result = self.check(submissions=(forged,) + self.submissions[1:])
        self.assertEqual(result.decisions[0].reason, "participant_identity_mismatch")
        self.assertFalse(result.participation[0].basic_eligible)

    def test_unknown_agency_and_alias_cannot_claim_a_slot(self):
        for agency in ("unknown", "calyx-1", "Calyx"):
            with self.subTest(agency=agency):
                submission = replace(self.submissions[0], claimed_agency_id=agency)
                result = self.check(submissions=(submission,) + self.submissions[1:])
                self.assertEqual(result.decisions[0].reason, "unknown_agency")
                self.assertIs(result.status, ParticipationCheckStatus.HELD)
                self.assertFalse(result.participation[0].basic_eligible)

    def test_extra_unknown_or_spoofed_message_does_not_replace_valid_slots(self):
        for changes in (
            {"claimed_agency_id": "calyx-2"},
            {"claimed_participant_identity": "attacker"},
        ):
            with self.subTest(changes=changes):
                forged = replace(self.submissions[0], submission_id="forged", **changes)
                result = self.check(submissions=self.submissions + (forged,))
                self.assertIs(result.status, ParticipationCheckStatus.COMPLETE)
                self.assertEqual(
                    sum(
                        d.status is SubmissionStatus.ACCEPTED for d in result.decisions
                    ),
                    3,
                )
                self.assertIs(
                    next(
                        d
                        for d in result.decisions
                        if d.submission.submission_id == "forged"
                    ).status,
                    SubmissionStatus.REJECTED,
                )

    def test_wrong_run_seed_policy_and_scope_are_rejected(self):
        for changes in (
            {"run_id": "attempt_2"},
            {"experiment_id": "other"},
            {"seed": 123},
            {"policy_version": "other"},
            {"scope": CalculationScope.COMPARISON},
        ):
            with self.subTest(changes=changes):
                submission = replace(
                    self.submissions[0], identity=replace(self.identity, **changes)
                )
                result = self.check(submissions=(submission,) + self.submissions[1:])
                self.assertEqual(result.decisions[0].reason, "wrong_run_or_scope")
                self.assertIs(result.status, ParticipationCheckStatus.HELD)

    def test_wrong_round_is_rejected(self):
        result = self.check(
            submissions=(replace(self.submissions[0], round_id=1),)
            + self.submissions[1:]
        )
        self.assertEqual(result.decisions[0].reason, "wrong_round")
        self.assertIs(result.status, ParticipationCheckStatus.HELD)

    def test_missing_identity_claim_reference_or_update_is_held(self):
        for field, reason in (
            ("claimed_participant_identity", "missing_identity_claim"),
            ("identity_reference", "missing_identity_evidence"),
            ("update_reference", "missing_update_reference"),
        ):
            with self.subTest(field=field):
                submission = replace(self.submissions[0], **{field: None})
                result = self.check(submissions=(submission,) + self.submissions[1:])
                self.assertIs(result.decisions[0].status, SubmissionStatus.HELD)
                self.assertEqual(result.decisions[0].reason, reason)

    def test_simulated_claim_without_controller_evidence_is_not_verified(self):
        result = self.check(evidence=())
        self.assertIs(result.status, ParticipationCheckStatus.HELD)
        self.assertTrue(
            all(
                d.reason == "missing_controller_replay_evidence"
                for d in result.decisions
            )
        )
        self.assertTrue(
            all(
                not p.basic_eligible and not p.identity_verified
                for p in result.participation
            )
        )

    def test_claimed_identity_and_claimed_real_verification_are_not_trusted(self):
        for kind, reason in (
            (IdentityEvidenceKind.CLAIMED, "identity_claim_is_not_verification"),
            (IdentityEvidenceKind.MISSING, "identity_claim_is_not_verification"),
            (
                IdentityEvidenceKind.EXTERNALLY_VERIFIED,
                "external_authentication_adapter_unavailable",
            ),
        ):
            with self.subTest(kind=kind):
                submission = replace(self.submissions[0], claimed_identity_kind=kind)
                result = self.check(submissions=(submission,) + self.submissions[1:])
                self.assertEqual(result.decisions[0].reason, reason)
                self.assertFalse(result.participation[0].identity_verified)
                self.assertFalse(result.participation[0].basic_eligible)

    def test_a_registration_verified_flag_does_not_authenticate_a_submission(self):
        agencies = tuple(
            replace(
                a,
                registration_verified=True,
                verification_reference=reference(f"claimed/{a.agency_id}.json"),
            )
            for a in self.registry.agencies
        )
        result = self.check(
            registry=AgencyRegistry("registry_v1", agencies), evidence=()
        )
        self.assertIs(result.status, ParticipationCheckStatus.HELD)
        self.assertTrue(all(not p.identity_verified for p in result.participation))

    def test_inconsistent_identity_evidence_is_rejected(self):
        submission = replace(
            self.submissions[0], identity_reference=reference("different_identity.json")
        )
        result = self.check(submissions=(submission,) + self.submissions[1:])
        self.assertEqual(result.decisions[0].reason, "identity_evidence_mismatch")
        evidence = (
            replace(self.evidence[0], participant_identity="wrong"),
        ) + self.evidence[1:]
        self.assertEqual(
            self.check(evidence=evidence).decisions[0].reason,
            "controller_identity_mismatch",
        )

    def test_controller_evidence_is_bound_to_run_round_registry_and_update(self):
        for changes in (
            {"identity": replace(self.identity, run_id="another")},
            {"round_id": 3},
            {"registry_version": "another_registry"},
        ):
            with (
                self.subTest(changes=changes),
                self.assertRaises(RewardValidationError),
            ):
                self.check(
                    evidence=(replace(self.evidence[0], **changes),) + self.evidence[1:]
                )
        evidence = (
            replace(
                self.evidence[0], update_sha256=reference("other_update.json").sha256
            ),
        ) + self.evidence[1:]
        result = self.check(evidence=evidence)
        self.assertEqual(
            result.decisions[0].reason, "missing_controller_replay_evidence"
        )

    def test_conflicting_controller_evidence_is_rejected_and_identical_repeats_are_harmless(
        self,
    ):
        self.assertEqual(
            self.check(evidence=self.evidence + (self.evidence[0],)), self.check()
        )
        conflicting = replace(self.evidence[0], basic_participation_allowed=False)
        with self.assertRaises(RewardValidationError):
            self.check(evidence=self.evidence + (conflicting,))

    def test_rejected_update_has_no_basic_or_bonus_eligibility(self):
        evidence = (
            replace(
                self.evidence[0],
                v7_update_accepted=False,
                basic_participation_allowed=False,
            ),
        ) + self.evidence[1:]
        result = self.check(evidence=evidence)
        self.assertEqual(result.decisions[0].reason, "update_rejected_by_replay_checks")
        self.assertFalse(result.decisions[0].participation.basic_eligible)
        self.assertIs(result.status, ParticipationCheckStatus.HELD)

    def test_missing_slot_cannot_gain_bonus_eligibility_from_a_positive_claim(self):
        result = self.check(submissions=self.submissions[1:])
        participant = resolve_bonus_eligibility(
            result.participation[0], round_id=2, signed_contribution=Decimal("0.99")
        )
        self.assertFalse(participant.basic_eligible)
        self.assertFalse(participant.bonus_eligible)

    def test_replay_update_acceptance_needs_validation_reference(self):
        with self.assertRaises(RewardValidationError):
            replace(self.evidence[0], validation_reference=None)
        with self.assertRaises(RewardValidationError):
            replace(self.evidence[0], v7_update_accepted=False)

    def test_accepted_update_can_be_reward_ineligible_without_changing_training(self):
        evidence = tuple(
            replace(e, basic_participation_allowed=False) for e in self.evidence
        )
        result = self.check(evidence=evidence)
        self.assertIs(result.status, ParticipationCheckStatus.COMPLETE)
        self.assertTrue(
            all(
                p.update_accepted and not p.basic_eligible for p in result.participation
            )
        )
        self.assertTrue(
            all(
                not resolve_bonus_eligibility(
                    p, round_id=2, signed_contribution=Decimal("0.1")
                ).bonus_eligible
                for p in result.participation
            )
        )

    def test_basic_eligibility_does_not_depend_on_contribution_sign(self):
        participation = self.check().participation[0]
        for score, bonus in (
            (None, False),
            (Decimal("-0.03"), False),
            (Decimal(0), False),
            (Decimal("0.08"), True),
            (Decimal("1e-100"), True),
        ):
            with self.subTest(score=score):
                result = resolve_bonus_eligibility(
                    participation, round_id=2, signed_contribution=score
                )
                self.assertTrue(result.basic_eligible)
                self.assertEqual(result.bonus_eligible, bonus)
                self.assertFalse(result.identity_verified)
        self.assertFalse(
            participation.bonus_eligible
        )  # Original record was not mutated.

    def test_round1_eligibility_needs_no_scores_and_has_no_bonus(self):
        submissions = tuple(replace(s, round_id=1) for s in self.submissions)
        evidence = tuple(replace(e, round_id=1) for e in self.evidence)
        result = self.check(submissions=submissions, evidence=evidence, round_id=1)
        self.assertIs(result.status, ParticipationCheckStatus.COMPLETE)
        for participant in result.participation:
            checked = resolve_bonus_eligibility(participant, round_id=1)
            self.assertTrue(checked.basic_eligible)
            self.assertFalse(checked.bonus_eligible)
            with self.assertRaises(RewardValidationError):
                resolve_bonus_eligibility(
                    participant, round_id=1, signed_contribution=Decimal("0.1")
                )

    def test_invalid_score_types_and_wrong_bonus_round_are_rejected(self):
        participant = self.check().participation[0]
        for score in (0.1, True, Decimal("NaN"), Decimal("Infinity")):
            with self.assertRaises(RewardValidationError):
                resolve_bonus_eligibility(
                    participant, round_id=2, signed_contribution=score
                )
        with self.assertRaises(RewardValidationError):
            resolve_bonus_eligibility(
                participant, round_id=3, signed_contribution=Decimal(1)
            )

    def test_legacy_eligibility_boolean_is_not_enough_for_bonus_checks(self):
        legacy = ParticipationEligibility(
            "calyx",
            0,
            True,
            True,
            True,
            True,
            "structural fixture",
            reference("legacy.json"),
        )
        with self.assertRaises(RewardValidationError):
            resolve_bonus_eligibility(
                legacy, round_id=2, signed_contribution=Decimal(1)
            )

    def test_two_or_zero_updates_never_satisfy_v7_participation(self):
        for submissions in ((), self.submissions[:2]):
            with self.subTest(count=len(submissions)):
                result = self.check(submissions=submissions)
                self.assertIs(result.status, ParticipationCheckStatus.HELD)
                self.assertEqual(len(result.participation), 3)
                self.assertTrue(result.hold_reasons)

    def test_arrival_order_does_not_change_valid_or_retry_results(self):
        retry = replace(self.submissions[0], submission_id="retry")
        messages = self.submissions + (retry,)
        expected = self.check(submissions=messages)
        for permutation in itertools.permutations(messages):
            self.assertEqual(
                self.check(
                    submissions=permutation, evidence=tuple(reversed(self.evidence))
                ),
                expected,
            )

    def test_arrival_order_does_not_select_a_conflicting_winner(self):
        conflicting = replace(
            self.submissions[0], update_reference=reference("conflict.json")
        )
        messages = self.submissions + (conflicting,)
        expected = self.check(submissions=messages)
        for permutation in itertools.permutations(messages):
            self.assertEqual(self.check(submissions=permutation), expected)

    def test_comparison_scope_stays_comparison_and_cannot_reuse_simulation_evidence(
        self,
    ):
        comparison = replace(self.identity, scope=CalculationScope.COMPARISON)
        submissions = tuple(replace(s, identity=comparison) for s in self.submissions)
        evidence = tuple(replace(e, identity=comparison) for e in self.evidence)
        result = self.check(
            identity=comparison, submissions=submissions, evidence=evidence
        )
        self.assertIs(result.status, ParticipationCheckStatus.COMPLETE)
        self.assertTrue(
            all(
                p.identity_scope is CalculationScope.COMPARISON
                for p in result.participation
            )
        )
        with self.assertRaises(RewardValidationError):
            self.check(identity=comparison, submissions=submissions)

    def test_simulation_cannot_be_promoted_to_external_verification(self):
        participant = self.check().participation[0]
        with self.assertRaises(RewardValidationError):
            replace(participant, identity_verified=True)
        with self.assertRaises(RewardValidationError):
            replace(participant, identity_scope=CalculationScope.COMPARISON)

    def test_participation_cannot_be_grafted_onto_another_round_or_run(self):
        result = self.check()
        evidence = RoundEvidence(
            self.identity,
            2,
            "snapshot",
            reference("validation.csv"),
            reference("start.json"),
            tuple(
                UpdateReference(a, i, self.submissions[i].update_reference)
                for i, a in enumerate(AGENCIES)
            ),
            result.participation,
            reference("end.json"),
            True,
            reference("complete.json"),
        )
        with self.assertRaises(RewardValidationError):
            replace(evidence, round_id=3)
        with self.assertRaises(RewardValidationError):
            replace(evidence, identity=replace(self.identity, run_id="other"))

    def test_records_are_immutable_and_do_not_touch_wallets(self):
        result = self.check()
        with self.assertRaises(FrozenInstanceError):
            result.status = ParticipationCheckStatus.COMPLETE
        self.assertTrue(
            all(
                a.wallet_address is None and not a.wallet_ownership_verified
                for a in self.registry.agencies
            )
        )

    def test_registry_import_does_not_load_training_network_or_ledger(self):
        code = """
import sys
from src.rewards.registry import create_registry
create_registry('unconfigured')
for name in ('src.server', 'src.client', 'src.v7_runtime', 'sqlite3', 'socket',
             'xgboost', 'flwr', 'web3', 'rizemind'):
    assert name not in sys.modules, name
"""
        result = subprocess.run(
            [sys.executable, "-c", code], capture_output=True, text=True, check=False
        )
        self.assertEqual(result.returncode, 0, result.stderr)


if __name__ == "__main__":
    unittest.main()
