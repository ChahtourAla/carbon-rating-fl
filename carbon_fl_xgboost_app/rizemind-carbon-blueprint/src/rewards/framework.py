"""Generic offline reward contracts and Round 1 engine, format framework_v1.

Adapters verify external evidence. Records alone are not authentication or proof
of honest training. No model/data/network dependency exists in this module.
"""

import hashlib
import json
from dataclasses import dataclass
from decimal import Decimal
from fractions import Fraction
from itertools import combinations
from typing import Protocol

from .metrics import EvaluationSpec, directed_utility, macro_f1_from_counts
from .rounding import largest_remainder, tie_break_order
from .schema import (
    ArtifactReference,
    IdentityEvidenceKind,
    RunIdentity,
    boolean,
    integer,
    record,
    require,
    text,
    validate_precision,
)


@dataclass(frozen=True, slots=True)
class ApproximationSettings:
    """Reserved configuration only. No sampling algorithm is implemented."""

    enabled: bool = False
    method: str | None = None
    seed: int | None = None
    permutations: int | None = None

    def __post_init__(self):
        require(
            self.enabled is False
            and self.method is None
            and self.seed is None
            and self.permutations is None,
            "approximation settings must remain disabled/unconfigured",
        )


@dataclass(frozen=True, slots=True)
class ExactLimits:
    max_participants: int = 12
    max_coalitions: int = 4096
    method: str = "exact"
    approximation_enabled: bool = False

    def __post_init__(self):
        integer(self.max_participants, "max_participants", 0)
        integer(self.max_coalitions, "max_coalitions", 1)
        require(
            self.method == "exact" and self.approximation_enabled is False,
            "approximate attribution is not implemented; no automatic fallback",
        )


def participant_ids(ids: tuple[str, ...]) -> tuple[str, ...]:
    require(type(ids) is tuple, "participant IDs must be an immutable tuple")
    for identifier in ids:
        text(identifier, "participant ID")
    require(len(set(ids)) == len(ids), "duplicate participant IDs")
    return tuple(sorted(ids))


def canonical_coalition(
    ids: tuple[str, ...], members: tuple[str, ...]
) -> tuple[str, ...]:
    registered, selected = participant_ids(ids), participant_ids(members)
    require(set(selected).issubset(registered), "unknown coalition participant")
    return selected


def coalition_id(members: tuple[str, ...]) -> str:
    return json.dumps(
        participant_ids(members), ensure_ascii=True, separators=(",", ":")
    )


def enumerate_coalitions(
    ids: tuple[str, ...], limits: ExactLimits = ExactLimits()
) -> tuple[tuple[str, ...], ...]:
    ordered = participant_ids(ids)
    record(limits, ExactLimits, "limits")
    require(
        len(ordered) <= limits.max_participants
        and len(ordered) < limits.max_coalitions.bit_length(),
        "exact coalition resource limit exceeded",
    )
    return tuple(
        group
        for size in range(len(ordered) + 1)
        for group in combinations(ordered, size)
    )


@dataclass(frozen=True, slots=True)
class Participant:
    participant_id: str
    expected_identity: str | None
    display_name: str
    client_id: str | int | None = None

    def __post_init__(self):
        text(self.participant_id, "participant_id")
        text(self.display_name, "display_name")
        if self.expected_identity is not None:
            text(self.expected_identity, "expected_identity")
        require(
            self.client_id is None or type(self.client_id) in (str, int),
            "unsupported client identifier",
        )
        if type(self.client_id) is str:
            text(self.client_id, "client_id")


@dataclass(frozen=True, slots=True)
class ParticipantRegistry:
    identity: RunIdentity
    registry_version: str
    participants: tuple[Participant, ...]

    def __post_init__(self):
        record(self.identity, RunIdentity, "identity")
        text(self.registry_version, "registry_version")
        require(
            type(self.participants) is tuple
            and all(type(p) is Participant for p in self.participants),
            "invalid participant registry",
        )
        participant_ids(tuple(p.participant_id for p in self.participants))
        for values in (
            tuple(
                p.expected_identity.casefold()
                for p in self.participants
                if p.expected_identity is not None
            ),
            tuple(p.client_id for p in self.participants if p.client_id is not None),
        ):
            require(
                len(set(values)) == len(values), "duplicate identity or client slot"
            )

    @property
    def ids(self) -> tuple[str, ...]:
        return participant_ids(tuple(p.participant_id for p in self.participants))

    @property
    def count(self) -> int:
        return len(self.participants)


@dataclass(frozen=True, slots=True)
class Participation:
    identity: RunIdentity
    round_id: int
    registry_version: str
    participant_id: str
    observed_identity: str | None
    identity_kind: IdentityEvidenceKind
    identity_reference: ArtifactReference | None
    update_reference: ArtifactReference | None
    accepted: bool
    basic_eligible: bool
    bonus_eligible: bool = False
    # Separate permission from bonus_eligible=False while attribution is pending.
    bonus_allowed: bool = True

    def __post_init__(self):
        record(self.identity, RunIdentity, "identity")
        integer(self.round_id, "round_id", 1)
        text(self.registry_version, "registry_version")
        text(self.participant_id, "participant_id")
        require(
            type(self.identity_kind) is IdentityEvidenceKind,
            "invalid identity evidence kind",
        )
        for flag in (
            self.accepted,
            self.basic_eligible,
            self.bonus_eligible,
            self.bonus_allowed,
        ):
            boolean(flag, "participation flag")
        require(
            not self.bonus_eligible or (self.basic_eligible and self.bonus_allowed),
            "bonus requires basic eligibility",
        )
        if self.observed_identity is not None:
            text(self.observed_identity, "observed_identity")
        for ref in (self.identity_reference, self.update_reference):
            if ref is not None:
                record(ref, ArtifactReference, "participation reference")


def check_participation(
    registry: ParticipantRegistry,
    round_id: int,
    observations: tuple[Participation, ...],
) -> tuple[Participation, ...]:
    """Full snapshot; identical retries collapse, conflicts/missing evidence hold."""
    record(registry, ParticipantRegistry, "registry")
    integer(round_id, "round_id", 1)
    require(type(observations) is tuple, "observations must be a tuple")
    slots = {}
    registered = {p.participant_id: p for p in registry.participants}
    for observed in observations:
        record(observed, Participation, "observation")
        require(
            observed.identity == registry.identity
            and observed.round_id == round_id
            and observed.registry_version == registry.registry_version,
            "wrong participation run, round, scope, or registry",
        )
        require(observed.participant_id in registered, "unknown participant or alias")
        require(
            observed.participant_id not in slots
            or slots[observed.participant_id] == observed,
            "conflicting duplicate participation",
        )
        expected = registered[observed.participant_id].expected_identity
        require(
            expected is not None
            and observed.observed_identity == expected
            and observed.identity_kind is IdentityEvidenceKind.SIMULATED
            and observed.identity_reference is not None
            and observed.update_reference is not None,
            "missing or unsupported identity verification; simulated controller evidence required",
        )
        require(observed.accepted, "required participant update not accepted")
        slots[observed.participant_id] = observed
    require(set(slots) == set(registry.ids), "incomplete required participation")
    return tuple(slots[p] for p in registry.ids)


@dataclass(frozen=True, slots=True)
class FrameworkPolicy:
    policy_version: str = "adaptive_v1"
    precision: Decimal = Decimal("0.01")
    round1_fraction: Fraction = Fraction(1)
    basic_min: Fraction = Fraction(1, 5)
    basic_max: Fraction = Fraction(2, 5)
    gini_weight: Fraction = Fraction(1, 5)
    no_positive_basic: Fraction = Fraction(1, 5)
    no_positive_retained: Fraction = Fraction(4, 5)
    minimum_contribution: None = None
    automatic_penalties: bool = False
    blockchain_execution: bool = False
    approximation_enabled: bool = False
    basic_for_nonpositive: bool = True
    bonus_requires_positive: bool = True
    no_positive_gini: str = "unavailable"
    automatic_bans: bool = False
    payment_timing: str = "after_success_and_explicit_approval"
    gini_population: str = "basic_eligible_including_zeros"

    def __post_init__(self):
        require(self.policy_version == "adaptive_v1", "unsupported allocation policy")
        validate_precision(self.precision)
        require(
            all(
                type(value) is Fraction
                for value in (
                    self.round1_fraction,
                    self.basic_min,
                    self.basic_max,
                    self.gini_weight,
                    self.no_positive_basic,
                    self.no_positive_retained,
                )
            ),
            "policy ratios must be exact fractions",
        )
        require(
            (
                self.round1_fraction,
                self.basic_min,
                self.basic_max,
                self.gini_weight,
                self.no_positive_basic,
                self.no_positive_retained,
            )
            == (
                Fraction(1),
                Fraction(1, 5),
                Fraction(2, 5),
                Fraction(1, 5),
                Fraction(1, 5),
                Fraction(4, 5),
            ),
            "Version 1 allocation rules cannot change",
        )
        require(
            self.minimum_contribution is None
            and self.automatic_penalties is False
            and self.blockchain_execution is False
            and self.approximation_enabled is False,
            "thresholds, penalties, approximation, and blockchain remain disabled",
        )
        require(
            self.basic_for_nonpositive is True
            and self.bonus_requires_positive is True
            and self.no_positive_gini == "unavailable"
            and self.automatic_bans is False
            and self.payment_timing == "after_success_and_explicit_approval"
            and self.gini_population == "basic_eligible_including_zeros",
            "Version 1 eligibility, Gini, and payment timing rules cannot change",
        )


@dataclass(frozen=True, slots=True)
class RoundRequest:
    identity: RunIdentity
    round_id: int
    registry: ParticipantRegistry
    policy: FrameworkPolicy
    adapter_id: str
    run_reference: ArtifactReference
    evidence_reference: ArtifactReference
    schema_version: str = "framework_v1"
    budget_binding: object | None = None

    def __post_init__(self):
        record(self.identity, RunIdentity, "identity")
        require(
            self.schema_version
            in ("framework_v1", "framework_budget_v2", "framework_prospective_v3"),
            "unsupported framework record version",
        )
        integer(self.round_id, "round_id", 1)
        record(self.registry, ParticipantRegistry, "registry")
        record(self.policy, FrameworkPolicy, "policy")
        require(
            self.registry.identity == self.identity
            and self.identity.policy_version == self.policy.policy_version,
            "request context mismatch",
        )
        text(self.adapter_id, "adapter_id")
        record(self.run_reference, ArtifactReference, "run_reference")
        record(self.evidence_reference, ArtifactReference, "evidence_reference")
        from .budget import verify_request_budget

        verify_request_budget(self)


@dataclass(frozen=True, slots=True)
class VerifiedRound:
    request: RoundRequest
    completion_reference: ArtifactReference
    policy_reference: ArtifactReference
    participation: tuple[Participation, ...]

    def __post_init__(self):
        record(self.request, RoundRequest, "request")
        record(self.completion_reference, ArtifactReference, "completion_reference")
        record(self.policy_reference, ArtifactReference, "policy_reference")
        check_participation(
            self.request.registry, self.request.round_id, self.participation
        )


@dataclass(frozen=True, slots=True)
class CoalitionArtifact:
    """Opaque serialized model; its adapter owns decoding and aggregation."""

    members: tuple[str, ...]
    model_format: str
    payload: bytes
    sha256: str

    def __post_init__(self):
        require(
            self.members == participant_ids(self.members),
            "noncanonical model participant set",
        )
        text(self.model_format, "model_format")
        require(
            type(self.payload) is bytes
            and bool(self.payload)
            and hashlib.sha256(self.payload).hexdigest() == self.sha256,
            "invalid serialized model hash",
        )


class FLAdapter(Protocol):
    """Trusted provider: verify source bytes, completion, identity, and context.

    Adapters must be offline/read-only, never refit preprocessing/use final-test
    data, and hold by raising RewardValidationError when evidence is missing.
    A declared class or True flag alone does not verify external evidence.
    """

    adapter_id: str

    def verify_round(self, request: RoundRequest) -> VerifiedRound: ...

    def reconstruct_round(
        self, request: RoundRequest, limits: ExactLimits
    ) -> tuple[CoalitionArtifact, ...]: ...

    def evaluate_round(
        self, request: RoundRequest, spec: EvaluationSpec, limits: ExactLimits
    ) -> "UtilitySet": ...


@dataclass(frozen=True, slots=True)
class UtilityScore:
    members: tuple[str, ...]
    model_reference: ArtifactReference
    metric: Fraction
    utility: Fraction
    confusion_counts: tuple[tuple[int, ...], ...]


@dataclass(frozen=True, slots=True)
class UtilitySet:
    evidence: VerifiedRound
    spec: EvaluationSpec
    validation_reference: ArtifactReference
    preprocessing_reference: ArtifactReference
    sample_fingerprint: str
    scores: tuple[UtilityScore, ...]
    limits: ExactLimits = ExactLimits()

    def __post_init__(self):
        record(self.evidence, VerifiedRound, "verified round")
        require(self.evidence.request.round_id >= 2, "Round 1 has no attribution")
        record(self.spec, EvaluationSpec, "evaluation spec")
        record(self.validation_reference, ArtifactReference, "validation_reference")
        record(
            self.preprocessing_reference, ArtifactReference, "preprocessing_reference"
        )
        ArtifactReference("samples.json", self.sample_fingerprint)
        groups = enumerate_coalitions(self.evidence.request.registry.ids, self.limits)
        require(
            type(self.scores) is tuple
            and all(type(s) is UtilityScore for s in self.scores)
            and tuple(s.members for s in self.scores) == groups,
            "incomplete or noncanonical coalition utility set",
        )
        baseline = self.scores[0].metric
        count = sum(map(sum, self.scores[0].confusion_counts))
        for score in self.scores:
            record(score.model_reference, ArtifactReference, "model reference")
            require(
                type(score.metric) is Fraction
                and type(score.utility) is Fraction
                and score.metric
                == macro_f1_from_counts(score.confusion_counts, self.spec)
                and sum(map(sum, score.confusion_counts)) == count
                and score.utility
                == directed_utility(score.metric, baseline, self.spec.direction),
                "inconsistent exact metric, samples, or utility",
            )


@dataclass(frozen=True, slots=True)
class EqualAllocation:
    request: RoundRequest
    status: str
    budget_units: int
    payments: tuple[tuple[str, int], ...]
    retained_units: int | None
    tie_order: tuple[str, ...]
    allocation_id: str
    reason: str
    exclusions: tuple[tuple[str, str], ...] = ()
    transfer_status: str = "not_submitted"
    verified_evidence: VerifiedRound | None = None

    @property
    def bonus_payments(self) -> tuple[tuple[str, int], ...]:
        return tuple((p, 0) for p, _ in self.payments)

    @property
    def method(self) -> str:
        return "round1_equal"

    @property
    def basic_payments(self) -> tuple[tuple[str, int], ...]:
        return self.payments

    def __post_init__(self):
        record(self.request, RoundRequest, "request")
        require(self.request.round_id == 1, "equal initial allocation requires Round 1")
        integer(self.budget_units, "budget_units")
        from .budget import verify_request_budget

        verify_request_budget(self.request, self.budget_units)
        require(self.transfer_status == "not_submitted", "transfers disabled")
        require(
            type(self.payments) is tuple
            and self.tie_order
            == tie_break_order(self.request.registry.ids, 1, self.tie_order),
            "invalid payment metadata",
        )
        text(self.reason, "reason")
        ArtifactReference("allocation.json", self.allocation_id)
        require(type(self.exclusions) is tuple, "exclusions must be immutable")
        excluded = {}
        for item in self.exclusions:
            require(
                type(item) is tuple
                and len(item) == 2
                and item[0] in self.request.registry.ids
                and item[0] not in excluded,
                "invalid exclusions",
            )
            text(item[1], "exclusion reason")
            excluded[item[0]] = item[1]
        if self.status == "held":
            require(
                not self.payments
                and self.retained_units is None
                and self.verified_evidence is None,
                "held cannot finalize amounts",
            )
        else:
            record(self.verified_evidence, VerifiedRound, "verified_evidence")
            require(
                self.verified_evidence.request == self.request,
                "wrong allocation evidence",
            )
            require(
                self.status == "finalized_unpaid"
                and tuple(p for p, _ in self.payments) == self.request.registry.ids,
                "invalid allocation slots",
            )
            for _, units in self.payments:
                integer(units, "payment")
            integer(self.retained_units, "retained_units")
            require(
                sum(n for _, n in self.payments) + self.retained_units
                == self.budget_units,
                "budget reconciliation failed",
            )
            decisions = check_participation(
                self.request.registry, 1, self.verified_evidence.participation
            )
            eligible = tuple(
                p
                for p in self.tie_order
                if p not in excluded
                and any(d.participant_id == p and d.basic_eligible for d in decisions)
            )
            expected = (
                dict(
                    largest_remainder(
                        self.budget_units, dict.fromkeys(eligible, 1), eligible
                    )
                )
                if eligible
                else {}
            )
            require(
                dict(self.payments)
                == {p: expected.get(p, 0) for p in self.request.registry.ids}
                and self.retained_units == (0 if eligible else self.budget_units),
                "allocation disagrees with eligibility or rounding",
            )


def allocate_initial_round(
    adapter: FLAdapter,
    request: RoundRequest,
    budget_units: int,
    reference_order: tuple[str, ...] | None = None,
    exclusions: tuple[tuple[str, str], ...] = (),
) -> EqualAllocation:
    record(request, RoundRequest, "request")
    require(request.round_id == 1, "Round 1 only")
    integer(budget_units, "budget_units")
    from .budget import verify_request_budget

    verify_request_budget(request, budget_units)
    order = tie_break_order(request.registry.ids, 1, reference_order)
    require(type(exclusions) is tuple, "exclusions must be immutable")
    denied = {}
    for item in exclusions:
        require(
            type(item) is tuple
            and len(item) == 2
            and item[0] in order
            and item[0] not in denied,
            "invalid exclusions",
        )
        text(item[1], "exclusion reason")
        denied[item[0]] = item[1]
    exclusions = tuple(sorted(denied.items()))
    # Registry order/display labels must not affect priority or calculation ID.
    stable = (
        request.schema_version,
        request.identity,
        request.round_id,
        request.registry.registry_version,
        tuple(
            sorted(
                (p.participant_id, p.expected_identity, p.client_id)
                for p in request.registry.participants
            )
        ),
        request.policy,
        request.adapter_id,
        request.run_reference,
        request.evidence_reference,
        budget_units,
        order,
        exclusions,
    )
    if request.budget_binding is not None:
        stable += (request.budget_binding,)
    key = repr(stable)
    identifier = hashlib.sha256(key.encode()).hexdigest()
    try:
        require(adapter.adapter_id == request.adapter_id, "unsupported adapter")
        verified = adapter.verify_round(request)
        record(verified, VerifiedRound, "verified round")
        require(
            verified.request == request, "adapter returned different evidence context"
        )
        observed = check_participation(request.registry, 1, verified.participation)
        eligible = tuple(
            p
            for p in order
            if p not in denied
            and any(o.participant_id == p and o.basic_eligible for o in observed)
        )
        amounts = (
            dict(largest_remainder(budget_units, dict.fromkeys(eligible, 1), eligible))
            if eligible
            else {}
        )
        return EqualAllocation(
            request,
            "finalized_unpaid",
            budget_units,
            tuple((p, amounts.get(p, 0)) for p in request.registry.ids),
            0 if eligible else budget_units,
            order,
            identifier,
            "zero_budget"
            if budget_units == 0
            else "equal_basic"
            if eligible
            else "no_eligible",
            exclusions,
            verified_evidence=verified,
        )
    except (Exception, KeyboardInterrupt) as exc:
        return EqualAllocation(
            request,
            "held",
            budget_units,
            (),
            None,
            order,
            identifier,
            str(exc) or type(exc).__name__,
            exclusions,
        )


def evaluate_round(
    adapter: FLAdapter,
    request: RoundRequest,
    spec: EvaluationSpec,
    limits: ExactLimits = ExactLimits(),
) -> UtilitySet:
    """Errors hold evaluation at the API boundary; never invent missing scores."""
    require(adapter.adapter_id == request.adapter_id, "unsupported adapter")
    require(request.round_id >= 2, "Round 1 has no coalition attribution")
    enumerate_coalitions(request.registry.ids, limits)
    result = adapter.evaluate_round(request, spec, limits)
    record(result, UtilitySet, "utilities")
    require(
        result.evidence.request == request
        and result.spec == spec
        and result.limits == limits,
        "adapter returned incompatible evaluation",
    )
    return result


def reconstruct_round(
    adapter: FLAdapter, request: RoundRequest, limits: ExactLimits = ExactLimits()
) -> tuple[CoalitionArtifact, ...]:
    """Generic enumeration and set checks; no model aggregation in the engine."""
    require(
        request.round_id >= 2 and adapter.adapter_id == request.adapter_id,
        "unsupported attribution request",
    )
    groups = enumerate_coalitions(request.registry.ids, limits)
    verified = adapter.verify_round(request)
    record(verified, VerifiedRound, "verified round")
    require(verified.request == request, "adapter returned another evidence context")
    models = adapter.reconstruct_round(request, limits)
    require(
        type(models) is tuple
        and all(type(m) is CoalitionArtifact for m in models)
        and len(models) == len(groups)
        and set(m.members for m in models) == set(groups),
        "incomplete coalition artifact set",
    )
    by_members = {m.members: m for m in models}
    return tuple(by_members[group] for group in groups)
