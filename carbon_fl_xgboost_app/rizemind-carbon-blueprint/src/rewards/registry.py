"""Offline identity and participation checks; no model, file, or network access.

Replay evidence must be supplied by the trusted experiment controller, separately
from participant messages. This is a trust boundary, not cryptographic proof.
Real authentication and update-file validation are not implemented here.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, replace
from decimal import Decimal
from enum import Enum

from .schema import (
    AGENCY_PARTITIONS,
    AgencyRegistration,
    AgencyRegistry,
    ArtifactReference,
    IdentityEvidenceKind,
    ParticipationEligibility,
    RunIdentity,
    agency_partition,
    boolean,
    decimal_value,
    enum_value,
    integer,
    record,
    records,
    require,
    text,
)


class SubmissionStatus(Enum):
    ACCEPTED = "accepted"
    IDENTICAL_RETRY = "identical_retry"
    REJECTED = "rejected"
    HELD = "held"
    CONFLICTING_DUPLICATE = "conflicting_duplicate"


class ParticipationCheckStatus(Enum):
    COMPLETE = "complete"
    HELD = "held"


@dataclass(frozen=True, slots=True)
class SubmittedUpdate:
    """Untrusted claims. Unknown agencies/partitions are allowed for rejection."""

    submission_id: str
    identity: RunIdentity
    round_id: int
    claimed_agency_id: str
    claimed_partition_id: int
    claimed_participant_identity: str | None
    update_reference: ArtifactReference | None
    identity_reference: ArtifactReference | None
    claimed_identity_kind: IdentityEvidenceKind = IdentityEvidenceKind.CLAIMED

    def __post_init__(self) -> None:
        text(self.submission_id, "submission_id")
        record(self.identity, RunIdentity, "submission identity")
        integer(self.round_id, "round_id", 1)
        text(self.claimed_agency_id, "claimed_agency_id")
        integer(self.claimed_partition_id, "claimed_partition_id")
        if self.claimed_participant_identity is not None:
            text(self.claimed_participant_identity, "claimed_participant_identity")
        for field in ("update_reference", "identity_reference"):
            if getattr(self, field) is not None:
                record(getattr(self, field), ArtifactReference, field)
        enum_value(
            self.claimed_identity_kind, IdentityEvidenceKind, "claimed_identity_kind"
        )


@dataclass(frozen=True, slots=True)
class ReplayParticipationEvidence:
    """Controller-supplied simulated evidence, never supplied as authentication.

    The acceptance flags describe prior replay checks. Step 2 does not open the
    referenced update, prove training, or independently validate XGBoost trees.
    """

    identity: RunIdentity
    round_id: int
    registry_version: str
    agency_id: str
    partition_id: int
    participant_identity: str
    update_sha256: str
    identity_reference: ArtifactReference
    validation_reference: ArtifactReference
    v7_update_accepted: bool
    basic_participation_allowed: bool
    reason: str

    def __post_init__(self) -> None:
        record(self.identity, RunIdentity, "replay identity")
        integer(self.round_id, "round_id", 1)
        text(self.registry_version, "registry_version")
        agency_partition(self.agency_id, self.partition_id)
        text(self.participant_identity, "participant_identity")
        # Reuse the structural SHA-256 check without opening any file.
        ArtifactReference("update.json", self.update_sha256)
        record(self.identity_reference, ArtifactReference, "identity_reference")
        record(self.validation_reference, ArtifactReference, "validation_reference")
        boolean(self.v7_update_accepted, "v7_update_accepted")
        boolean(self.basic_participation_allowed, "basic_participation_allowed")
        text(self.reason, "replay check reason")
        require(
            self.v7_update_accepted or not self.basic_participation_allowed,
            "a rejected update cannot be participation-eligible",
        )


@dataclass(frozen=True, slots=True)
class SubmissionDecision:
    submission: SubmittedUpdate
    status: SubmissionStatus
    reason: str
    identity_evidence_kind: IdentityEvidenceKind
    participation: ParticipationEligibility | None
    occurrences: int = 1

    def __post_init__(self) -> None:
        record(self.submission, SubmittedUpdate, "submission")
        enum_value(self.status, SubmissionStatus, "submission status")
        enum_value(
            self.identity_evidence_kind, IdentityEvidenceKind, "identity evidence kind"
        )
        text(self.reason, "submission decision reason")
        integer(self.occurrences, "occurrences", 1)
        if self.participation is not None:
            record(self.participation, ParticipationEligibility, "participation")
        if self.status is SubmissionStatus.ACCEPTED:
            require(
                self.participation is not None and self.participation.update_accepted,
                "accepted decision requires an accepted participation record",
            )
        if self.status in (
            SubmissionStatus.REJECTED,
            SubmissionStatus.HELD,
            SubmissionStatus.CONFLICTING_DUPLICATE,
            SubmissionStatus.IDENTICAL_RETRY,
        ):
            require(
                self.participation is None or not self.participation.basic_eligible,
                "rejected, held, or conflicting decisions cannot grant eligibility",
            )


@dataclass(frozen=True, slots=True)
class RoundParticipationResult:
    """Participation evidence only. COMPLETE is not proof of training success."""

    identity: RunIdentity
    round_id: int
    registry_version: str
    status: ParticipationCheckStatus
    decisions: tuple[SubmissionDecision, ...]
    participation: tuple[ParticipationEligibility, ...]
    hold_reasons: tuple[str, ...]

    def __post_init__(self) -> None:
        record(self.identity, RunIdentity, "round identity")
        integer(self.round_id, "round_id", 1)
        text(self.registry_version, "registry_version")
        enum_value(self.status, ParticipationCheckStatus, "participation check status")
        records(self.decisions, SubmissionDecision, "decisions")
        records(self.participation, ParticipationEligibility, "participation")
        expected = tuple(a for a, _ in AGENCY_PARTITIONS)
        require(
            tuple(p.agency_id for p in self.participation) == expected,
            "result must contain exactly three canonical agency slots",
        )
        require(
            all(
                p.identity_context == self.identity and p.round_id == self.round_id
                for p in self.participation
            ),
            "participation result must bind every slot to this run and round",
        )
        require(type(self.hold_reasons) is tuple, "hold reasons must be a tuple")
        for reason in self.hold_reasons:
            text(reason, "hold reason")
        if self.status is ParticipationCheckStatus.COMPLETE:
            require(
                not self.hold_reasons
                and all(p.update_accepted for p in self.participation),
                "complete participation requires three accepted updates and no holds",
            )
        else:
            require(
                bool(self.hold_reasons), "held participation requires an explanation"
            )


def create_registry(
    registry_version: str,
    *,
    participant_identities: Mapping[str, str] | None = None,
    display_names: Mapping[str, str] | None = None,
) -> AgencyRegistry:
    """Create the fixed V7 registry; do not invent identities or verify agencies."""
    expected = {a for a, _ in AGENCY_PARTITIONS}
    for values in (participant_identities, display_names):
        if values is not None:
            require(
                isinstance(values, Mapping) and set(values) == expected,
                "registry mappings must contain exactly calyx, bezero, and sylvera",
            )
    names = {"calyx": "Calyx", "bezero": "BeZero", "sylvera": "Sylvera"}
    return AgencyRegistry(
        registry_version,
        tuple(
            AgencyRegistration(
                agency,
                names[agency] if display_names is None else display_names[agency],
                partition,
                participant_identity=None
                if participant_identities is None
                else participant_identities[agency],
            )
            for agency, partition in AGENCY_PARTITIONS
        ),
    )


def _denied_participation(
    agency: AgencyRegistration,
    identity: RunIdentity,
    round_id: int,
    reason: str,
) -> ParticipationEligibility:
    return ParticipationEligibility(
        agency.agency_id,
        agency.partition_id,
        False,
        False,
        False,
        False,
        reason,
        None,
        IdentityEvidenceKind.MISSING,
        identity.scope,
        identity,
        round_id,
    )


def _check_submission(
    submission: SubmittedUpdate,
    agencies: dict[str, AgencyRegistration],
    identity: RunIdentity,
    round_id: int,
    evidence: dict[tuple[str, str], ReplayParticipationEvidence],
) -> SubmissionDecision:
    def deny(reason: str, status: SubmissionStatus = SubmissionStatus.REJECTED):
        return SubmissionDecision(
            submission, status, reason, IdentityEvidenceKind.MISSING, None
        )

    if submission.identity != identity:
        return deny("wrong_run_or_scope")
    if submission.round_id != round_id:
        return deny("wrong_round")
    agency = agencies.get(submission.claimed_agency_id)
    if agency is None:
        return deny("unknown_agency")
    if submission.claimed_partition_id != agency.partition_id:
        return deny("wrong_partition")
    if agency.participant_identity is None:
        return deny("registry_identity_unconfigured", SubmissionStatus.HELD)
    if submission.claimed_participant_identity is None:
        return deny("missing_identity_claim", SubmissionStatus.HELD)
    if submission.claimed_participant_identity != agency.participant_identity:
        return deny("participant_identity_mismatch")
    if submission.update_reference is None:
        return deny("missing_update_reference", SubmissionStatus.HELD)
    if submission.identity_reference is None:
        return deny("missing_identity_evidence", SubmissionStatus.HELD)
    if submission.claimed_identity_kind is IdentityEvidenceKind.EXTERNALLY_VERIFIED:
        return deny(
            "external_authentication_adapter_unavailable", SubmissionStatus.HELD
        )
    if submission.claimed_identity_kind is not IdentityEvidenceKind.SIMULATED:
        return deny("identity_claim_is_not_verification", SubmissionStatus.HELD)
    binding = evidence.get((agency.agency_id, submission.update_reference.sha256))
    if binding is None:
        return deny("missing_controller_replay_evidence", SubmissionStatus.HELD)
    if binding.participant_identity != agency.participant_identity:
        return deny("controller_identity_mismatch")
    if submission.identity_reference != binding.identity_reference:
        return deny("identity_evidence_mismatch")
    participation = ParticipationEligibility(
        agency.agency_id,
        agency.partition_id,
        False,  # Simulated association must never be called external verification.
        binding.v7_update_accepted,
        binding.v7_update_accepted and binding.basic_participation_allowed,
        False,  # A positive contribution is not established by participation checks.
        binding.reason,
        binding.validation_reference,
        IdentityEvidenceKind.SIMULATED,
        identity.scope,
        identity,
        round_id,
    )
    status = (
        SubmissionStatus.ACCEPTED
        if binding.v7_update_accepted
        else SubmissionStatus.REJECTED
    )
    reason = (
        "accepted_simulated_replay"
        if binding.v7_update_accepted
        else "update_rejected_by_replay_checks"
    )
    return SubmissionDecision(
        submission, status, reason, IdentityEvidenceKind.SIMULATED, participation
    )


def check_round_participation(
    registry: AgencyRegistry,
    *,
    identity: RunIdentity,
    round_id: int,
    submissions: tuple[SubmittedUpdate, ...],
    replay_evidence: tuple[ReplayParticipationEvidence, ...] = (),
) -> RoundParticipationResult:
    """Check one round from complete input sets; order does not select a winner.

    Only controller-supplied simulated evidence is supported in Step 2. Real
    authentication is held even when a message labels itself externally verified.
    This stateless function provides no cross-process ledger or replay persistence.
    """
    record(registry, AgencyRegistry, "registry")
    record(identity, RunIdentity, "identity")
    integer(round_id, "round_id", 1)
    records(submissions, SubmittedUpdate, "submissions")
    records(replay_evidence, ReplayParticipationEvidence, "replay_evidence")
    agencies = {a.agency_id: a for a in registry.agencies}
    bindings = {}
    for binding in replay_evidence:
        require(
            binding.identity == identity and binding.round_id == round_id,
            "controller replay evidence belongs to another run, scope, or round",
        )
        require(
            binding.registry_version == registry.registry_version,
            "controller replay evidence belongs to another registry version",
        )
        key = (binding.agency_id, binding.update_sha256)
        require(
            key not in bindings or bindings[key] == binding,
            "conflicting controller evidence for the same agency and update",
        )
        bindings[key] = binding

    # Repeated identical messages are recorded as occurrences, not extra slots.
    messages: dict[str, dict[SubmittedUpdate, int]] = {}
    for submission in submissions:
        variants = messages.setdefault(submission.submission_id, {})
        variants[submission] = variants.get(submission, 0) + 1
    decisions = []
    for submission_id in sorted(messages):
        variants = messages[submission_id]
        if len(variants) > 1:
            # Each conflicting variant stays visible; none wins by arrival order.
            for submission, count in variants.items():
                decisions.append(
                    SubmissionDecision(
                        submission,
                        SubmissionStatus.CONFLICTING_DUPLICATE,
                        "submission_id_reused_with_conflicting_content",
                        IdentityEvidenceKind.MISSING,
                        None,
                        count,
                    )
                )
        else:
            submission, count = next(iter(variants.items()))
            decisions.append(
                replace(
                    _check_submission(
                        submission, agencies, identity, round_id, bindings
                    ),
                    occurrences=count,
                )
            )

    participation = []
    holds = []
    for agency_id, _ in AGENCY_PARTITIONS:
        candidates = [
            i
            for i, d in enumerate(decisions)
            if d.status is SubmissionStatus.ACCEPTED
            and d.submission.claimed_agency_id == agency_id
        ]
        hashes = {decisions[i].submission.update_reference.sha256 for i in candidates}
        if len(hashes) > 1:
            for index in candidates:
                decision = decisions[index]
                decisions[index] = replace(
                    decision,
                    status=SubmissionStatus.CONFLICTING_DUPLICATE,
                    reason="conflicting_updates_for_agency_round",
                    participation=replace(
                        decision.participation,
                        update_accepted=False,
                        basic_eligible=False,
                        bonus_eligible=False,
                        reason="conflicting_updates_for_agency_round",
                    ),
                )
            candidates = []
        if candidates:
            # Canonical representative is selected by ID, not network arrival time.
            chosen = min(
                candidates, key=lambda i: decisions[i].submission.submission_id
            )
            participation.append(decisions[chosen].participation)
            for index in candidates:
                if index != chosen:
                    decisions[index] = replace(
                        decisions[index],
                        status=SubmissionStatus.IDENTICAL_RETRY,
                        reason="identical_update_retry_no_extra_slot",
                        participation=replace(
                            decisions[index].participation,
                            basic_eligible=False,
                            bonus_eligible=False,
                            reason="identical_update_retry_no_extra_slot",
                        ),
                    )
        else:
            reason = "no_accepted_submission"
            related = [
                d for d in decisions if d.submission.claimed_agency_id == agency_id
            ]
            if related:
                reason += ":" + ",".join(sorted({d.reason for d in related}))
            else:
                reason = "missing_required_agency_submission"
            participation.append(
                _denied_participation(agencies[agency_id], identity, round_id, reason)
            )
            holds.append(f"{agency_id}:{reason}")
    # Dataclass fields contain only scalar/enum/reference data. repr is a stable
    # tie-break for diagnostic variants, not a source of identity or trust.
    decisions.sort(key=lambda d: (d.submission.submission_id, repr(d.submission)))
    return RoundParticipationResult(
        identity,
        round_id,
        registry.registry_version,
        ParticipationCheckStatus.HELD if holds else ParticipationCheckStatus.COMPLETE,
        tuple(decisions),
        tuple(participation),
        tuple(holds),
    )


def resolve_bonus_eligibility(
    participation: ParticipationEligibility,
    *,
    round_id: int,
    signed_contribution: Decimal | None = None,
) -> ParticipationEligibility:
    """Apply only the sign gate to an existing simulated participation record.

    The caller must later supply a checked score; this function does not calculate
    or authenticate Shapley values. None means score pending, not zero contribution.
    """
    record(participation, ParticipationEligibility, "participation")
    integer(round_id, "round_id", 1)
    require(
        participation.identity_evidence_kind is not None,
        "legacy records without an explicit identity evidence kind must be rechecked",
    )
    require(
        participation.round_id == round_id,
        "participation bonus check belongs to another round",
    )
    if round_id == 1:
        require(
            signed_contribution is None,
            "Round 1 bonus eligibility does not use contribution scores",
        )
    elif signed_contribution is not None:
        decimal_value(signed_contribution, "signed_contribution")
    eligible = (
        round_id >= 2
        and participation.basic_eligible
        and participation.identity_evidence_kind is IdentityEvidenceKind.SIMULATED
        and signed_contribution is not None
        and signed_contribution > 0
    )
    return replace(participation, bonus_eligible=eligible)
