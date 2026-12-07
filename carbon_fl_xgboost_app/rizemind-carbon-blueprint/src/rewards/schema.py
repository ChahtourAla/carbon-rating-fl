"""Immutable offline records. Validation checks records, not external evidence.

No files are opened here. Model evaluation, external authentication, rounding,
ledger operations, accumulation, and approval workflows belong to later steps.
Amounts ending in ``_units`` are integer counts of the smallest reward unit.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from datetime import datetime
from decimal import Decimal
from enum import Enum
from fractions import Fraction
from pathlib import PurePosixPath, PureWindowsPath

AGENCY_PARTITIONS = (("calyx", 0), ("bezero", 1), ("sylvera", 2))


class RewardValidationError(ValueError):
    """A reward setting or record is missing, unsafe, or inconsistent."""


class TrainingStatus(Enum):
    RUNNING = "running"
    SUCCESS_FULL = "success_full"
    SUCCESS_EARLY_STOP = "success_early_stop"
    FAILED = "failed"
    INTERRUPTED = "interrupted"
    UNKNOWN = "unknown"


class RoundRewardStatus(Enum):
    EVIDENCE_INCOMPLETE = "evidence_incomplete"
    HELD = "held"
    FINALIZED_UNPAID = "finalized_unpaid"


class SettlementStatus(Enum):
    DRAFT = "draft"
    HELD = "held"
    OFFLINE_APPROVED = "offline_approved"


class TransferStatus(Enum):
    NOT_SUBMITTED = "not_submitted"
    SUBMITTED = "submitted"
    CONFIRMED = "confirmed"
    FAILED = "failed"
    UNCERTAIN = "uncertain"


class CalculationScope(Enum):
    SIMULATION = "simulation"
    COMPARISON = "comparison"
    AUTHORIZED_ENTITLEMENT = "authorized_entitlement"


class IdentityEvidenceKind(Enum):
    MISSING = "missing"
    CLAIMED = "claimed"
    SIMULATED = "simulated"
    EXTERNALLY_VERIFIED = "externally_verified"


class AllocationMethod(Enum):
    ROUND1_EQUAL = "round1_equal"
    ADAPTIVE = "adaptive"
    NO_POSITIVE_FALLBACK = "no_positive_fallback"
    NO_ELIGIBLE = "no_eligible"


class UnpaidStatus(Enum):
    UNPAID = "unpaid"
    HELD = "held"


def require(condition: bool, message: str) -> None:
    if not condition:
        raise RewardValidationError(message)


def text(value: str, field: str) -> None:
    require(
        type(value) is str and bool(value.strip()) and value == value.strip(),
        f"{field} must be nonempty text without surrounding spaces",
    )


def integer(value: int, field: str, minimum: int = 0) -> None:
    require(
        type(value) is int and value >= minimum,
        f"{field} must be an integer >= {minimum}",
    )


def boolean(value: bool, field: str) -> None:
    require(type(value) is bool, f"{field} must be true or false")


def decimal_value(value: Decimal, field: str) -> None:
    require(
        type(value) is Decimal and value.is_finite(),
        f"{field} must be a finite Decimal",
    )


def validate_precision(value: Decimal) -> None:
    decimal_value(value, "precision")
    require(
        Decimal(0) < value <= Decimal(1),
        "precision must be greater than 0 and at most 1",
    )
    # A decimal precision is 1, 0.1, 0.01, ...; not an arbitrary step such as 0.03.
    digits = value.as_tuple().digits
    require(
        digits[0] == 1 and all(d == 0 for d in digits[1:]),
        "precision must be a decimal power of ten",
    )


def enum_value(value: Enum, kind: type[Enum], field: str) -> None:
    require(type(value) is kind, f"{field} must be a {kind.__name__}")


def record(value: object, kind: type, field: str) -> None:
    require(type(value) is kind, f"{field} must be a {kind.__name__}")


def records(values: tuple, kind: type, field: str) -> None:
    require(type(values) is tuple, f"{field} must be an immutable tuple")
    for value in values:
        record(value, kind, field)


def unique(values: tuple, field: str) -> None:
    require(len(set(values)) == len(values), f"{field} must not contain duplicates")


def agency_id(value: str) -> None:
    require(
        type(value) is str and value in dict(AGENCY_PARTITIONS), "unknown agency_id"
    )


def agency_partition(agency: str, partition: int) -> None:
    agency_id(agency)
    integer(partition, "partition_id")
    require(
        dict(AGENCY_PARTITIONS)[agency] == partition, "agency and partition_id disagree"
    )


def offline_transfer(value: TransferStatus) -> None:
    enum_value(value, TransferStatus, "transfer_status")
    require(
        value is TransferStatus.NOT_SUBMITTED,
        "Version 1 cannot submit or record executed transfers",
    )


@dataclass(frozen=True, slots=True)
class ArtifactReference:
    """A relative path and SHA-256, not proof that the file exists or is trusted."""

    path: str
    sha256: str

    def __post_init__(self) -> None:
        text(self.path, "artifact path")
        windows = PureWindowsPath(self.path)
        posix = PurePosixPath(self.path.replace("\\", "/"))
        require(
            not windows.drive
            and not windows.root
            and not posix.is_absolute()
            and ".." not in posix.parts
            and str(posix) != "."
            and ":" not in self.path
            and "\x00" not in self.path,
            "artifact path must stay relative to its declared evidence root",
        )
        require(
            type(self.sha256) is str
            and re.fullmatch(r"[0-9a-f]{64}", self.sha256) is not None,
            "sha256 must be 64 lowercase hexadecimal characters",
        )


@dataclass(frozen=True, slots=True)
class RunIdentity:
    experiment_id: str
    run_id: str
    policy_version: str
    scope: CalculationScope
    seed: int | None = None

    def __post_init__(self) -> None:
        for field in ("experiment_id", "run_id", "policy_version"):
            text(getattr(self, field), field)
        enum_value(self.scope, CalculationScope, "scope")
        require(
            self.scope is not CalculationScope.AUTHORIZED_ENTITLEMENT,
            "real entitlement authorization is not enabled in Version 1",
        )
        if self.seed is not None:
            integer(self.seed, "seed")


@dataclass(frozen=True, slots=True)
class AgencyRegistration:
    agency_id: str
    display_name: str
    partition_id: int
    participant_identity: str | None = None
    registration_verified: bool = False
    verification_reference: ArtifactReference | None = None
    wallet_address: str | None = None
    wallet_ownership_verified: bool = False

    def __post_init__(self) -> None:
        agency_partition(self.agency_id, self.partition_id)
        text(self.display_name, "display_name")
        boolean(self.registration_verified, "registration_verified")
        boolean(self.wallet_ownership_verified, "wallet_ownership_verified")
        if self.participant_identity is not None:
            text(self.participant_identity, "participant_identity")
        if self.verification_reference is not None:
            record(
                self.verification_reference, ArtifactReference, "verification_reference"
            )
        if self.registration_verified:
            require(
                self.participant_identity is not None
                and self.verification_reference is not None,
                "verified registration requires identity and evidence references",
            )
        require(
            self.wallet_address is None and not self.wallet_ownership_verified,
            "wallet registration and ownership verification remain unconfigured in Version 1",
        )


@dataclass(frozen=True, slots=True)
class AgencyRegistry:
    registry_version: str
    agencies: tuple[AgencyRegistration, ...]

    def __post_init__(self) -> None:
        text(self.registry_version, "registry_version")
        records(self.agencies, AgencyRegistration, "agencies")
        unique(tuple(a.agency_id for a in self.agencies), "agency identities")
        unique(tuple(a.partition_id for a in self.agencies), "partitions")
        identities = tuple(
            a.participant_identity.casefold()
            for a in self.agencies
            if a.participant_identity is not None
        )
        unique(identities, "participant identities")
        require(
            set(a.agency_id for a in self.agencies) == set(dict(AGENCY_PARTITIONS)),
            "registry must contain exactly the three V7 agencies",
        )


@dataclass(frozen=True, slots=True)
class TrainingRun:
    identity: RunIdentity
    registry: AgencyRegistry
    planned_rounds: int
    round_budgets_units: tuple[int, ...]
    precision: Decimal
    input_manifest: ArtifactReference
    validation_reference: ArtifactReference
    stopping_policy_reference: ArtifactReference

    def __post_init__(self) -> None:
        record(self.identity, RunIdentity, "identity")
        record(self.registry, AgencyRegistry, "registry")
        integer(self.planned_rounds, "planned_rounds", 1)
        require(
            type(self.round_budgets_units) is tuple
            and len(self.round_budgets_units) == self.planned_rounds,
            "one integer budget is required for every planned round",
        )
        for budget in self.round_budgets_units:
            integer(budget, "round budget")
        validate_precision(self.precision)
        for field in (
            "input_manifest",
            "validation_reference",
            "stopping_policy_reference",
        ):
            record(getattr(self, field), ArtifactReference, field)


@dataclass(frozen=True, slots=True)
class ParticipationEligibility:
    agency_id: str
    partition_id: int
    identity_verified: bool
    update_accepted: bool
    basic_eligible: bool
    bonus_eligible: bool
    reason: str
    evidence_reference: ArtifactReference | None
    identity_evidence_kind: IdentityEvidenceKind | None = None
    identity_scope: CalculationScope | None = None
    identity_context: RunIdentity | None = None
    round_id: int | None = None

    def __post_init__(self) -> None:
        agency_partition(self.agency_id, self.partition_id)
        for field in (
            "identity_verified",
            "update_accepted",
            "basic_eligible",
            "bonus_eligible",
        ):
            boolean(getattr(self, field), field)
        text(self.reason, "eligibility reason")
        if self.evidence_reference is not None:
            record(self.evidence_reference, ArtifactReference, "evidence_reference")
        if self.identity_evidence_kind is not None or self.identity_scope is not None:
            enum_value(
                self.identity_evidence_kind,
                IdentityEvidenceKind,
                "identity_evidence_kind",
            )
            enum_value(self.identity_scope, CalculationScope, "identity_scope")
            require(
                self.identity_scope is not CalculationScope.AUTHORIZED_ENTITLEMENT,
                "real entitlement participation is not enabled in Version 1",
            )
            require(
                self.identity_verified
                == (
                    self.identity_evidence_kind
                    is IdentityEvidenceKind.EXTERNALLY_VERIFIED
                ),
                "simulated or claimed identity must not be marked externally verified",
            )
            record(self.identity_context, RunIdentity, "participation identity_context")
            integer(self.round_id, "participation round_id", 1)
            require(
                self.identity_context.scope is self.identity_scope,
                "participation context and identity scope disagree",
            )
        else:
            require(
                self.identity_context is None and self.round_id is None,
                "explicit participation context requires an identity evidence kind and scope",
            )
        simulated = self.identity_evidence_kind is IdentityEvidenceKind.SIMULATED
        if self.basic_eligible:
            require(
                (self.identity_verified or simulated)
                and self.update_accepted
                and self.evidence_reference is not None,
                "basic eligibility requires checked identity, accepted update, and evidence",
            )
        require(
            not self.bonus_eligible or self.basic_eligible,
            "bonus eligibility requires participation eligibility",
        )


@dataclass(frozen=True, slots=True)
class UpdateReference:
    agency_id: str
    partition_id: int
    artifact: ArtifactReference

    def __post_init__(self) -> None:
        agency_partition(self.agency_id, self.partition_id)
        record(self.artifact, ArtifactReference, "update artifact")


@dataclass(frozen=True, slots=True)
class RoundEvidence:
    identity: RunIdentity
    round_id: int
    evidence_snapshot_id: str
    validation_reference: ArtifactReference
    starting_model: ArtifactReference | None
    updates: tuple[UpdateReference, ...]
    participation: tuple[ParticipationEligibility, ...]
    resulting_model: ArtifactReference | None
    completed: bool
    completion_reference: ArtifactReference | None

    def __post_init__(self) -> None:
        record(self.identity, RunIdentity, "identity")
        integer(self.round_id, "round_id", 1)
        text(self.evidence_snapshot_id, "evidence_snapshot_id")
        boolean(self.completed, "completed")
        record(self.validation_reference, ArtifactReference, "validation_reference")
        for field in ("starting_model", "resulting_model", "completion_reference"):
            if getattr(self, field) is not None:
                record(getattr(self, field), ArtifactReference, field)
        records(self.updates, UpdateReference, "updates")
        records(self.participation, ParticipationEligibility, "participation")
        for participant in self.participation:
            if participant.identity_context is not None:
                require(
                    participant.identity_context == self.identity
                    and participant.round_id == self.round_id,
                    "participation belongs to another run, scope, or round",
                )
        unique(tuple(u.agency_id for u in self.updates), "update agencies")
        unique(tuple(p.agency_id for p in self.participation), "participation agencies")
        if self.completed:
            expected = set(dict(AGENCY_PARTITIONS))
            require(
                set(u.agency_id for u in self.updates) == expected
                and set(p.agency_id for p in self.participation) == expected,
                "completed V7 round requires all three update and participation records",
            )
            require(
                self.resulting_model is not None
                and self.completion_reference is not None,
                "completed round requires resulting model and completion evidence",
            )
            require(
                self.round_id == 1 or self.starting_model is not None,
                "adaptive round requires the actual starting model",
            )


@dataclass(frozen=True, slots=True)
class SignedContribution:
    agency_id: str
    signed_value: Decimal
    bonus_eligible: bool
    bonus_score: Decimal
    evaluation_reference: ArtifactReference

    def __post_init__(self) -> None:
        agency_id(self.agency_id)
        decimal_value(self.signed_value, "signed_value")
        decimal_value(self.bonus_score, "bonus_score")
        boolean(self.bonus_eligible, "bonus_eligible")
        record(self.evaluation_reference, ArtifactReference, "evaluation_reference")
        expected = (
            max(self.signed_value, Decimal(0)) if self.bonus_eligible else Decimal(0)
        )
        require(
            self.bonus_score == expected,
            "bonus_score must preserve positive eligible scores and zero all others",
        )


@dataclass(frozen=True, slots=True)
class GiniMeasurement:
    standard: Decimal | None
    normalized: Decimal | None
    population: tuple[str, ...]
    unavailable_reason: str | None

    def __post_init__(self) -> None:
        require(type(self.population) is tuple, "Gini population must be a tuple")
        for agency in self.population:
            agency_id(agency)
        unique(self.population, "Gini population")
        if self.standard is None or self.normalized is None:
            require(
                self.standard is None and self.normalized is None,
                "both Gini values must be unavailable together",
            )
            text(self.unavailable_reason, "Gini unavailable reason")
        else:
            require(bool(self.population), "available Gini requires a population")
            for value in (self.standard, self.normalized):
                decimal_value(value, "Gini value")
                require(0 <= value <= 1, "Gini must be between 0 and 1")
            require(
                self.unavailable_reason is None,
                "available Gini cannot have an unavailable reason",
            )


@dataclass(frozen=True, slots=True)
class AgencyAllocation:
    participation: ParticipationEligibility
    basic_units: int
    bonus_units: int
    contribution: SignedContribution | None

    @property
    def total_units(self) -> int:
        return self.basic_units + self.bonus_units

    def __post_init__(self) -> None:
        record(self.participation, ParticipationEligibility, "participation")
        integer(self.basic_units, "basic_units")
        integer(self.bonus_units, "bonus_units")
        require(
            self.participation.basic_eligible
            or self.basic_units + self.bonus_units == 0,
            "ineligible or rejected agencies cannot receive rewards",
        )
        if self.contribution is not None:
            record(self.contribution, SignedContribution, "contribution")
            require(
                self.contribution.agency_id == self.participation.agency_id,
                "contribution belongs to a different agency",
            )
            require(
                self.contribution.bonus_eligible == self.participation.bonus_eligible,
                "contribution and participation bonus eligibility disagree",
            )
        if self.bonus_units:
            require(
                self.contribution is not None and self.contribution.bonus_score > 0,
                "bonus payment requires a positive eligible contribution",
            )


@dataclass(frozen=True, slots=True)
class RoundRewardAllocation:
    identity: RunIdentity
    allocation_id: str
    round_id: int
    evidence_snapshot_id: str
    evidence_reference: ArtifactReference
    status: RoundRewardStatus
    method: AllocationMethod
    budget_units: int
    retained_units: int | None
    allocations: tuple[AgencyAllocation, ...]
    contribution_gini: GiniMeasurement | None
    basic_fraction: Decimal | None
    tie_break_order: tuple[str, ...]
    hold_reason: str | None
    round_completed: bool = False
    required_evidence_complete: bool = False
    transfer_status: TransferStatus = TransferStatus.NOT_SUBMITTED
    precision: Decimal = Decimal("0.01")
    rounding_method: str = "largest_remainder"
    outcome_reason: str | None = None
    eligibility_exclusions: tuple[tuple[str, str], ...] = ()

    @property
    def eligible_agency_ids(self) -> tuple[str, ...]:
        return tuple(
            a.participation.agency_id
            for a in self.allocations
            if a.participation.basic_eligible
        )

    def __post_init__(self) -> None:
        record(self.identity, RunIdentity, "identity")
        for field in ("allocation_id", "evidence_snapshot_id"):
            text(getattr(self, field), field)
        integer(self.round_id, "round_id", 1)
        record(self.evidence_reference, ArtifactReference, "evidence_reference")
        enum_value(self.status, RoundRewardStatus, "reward status")
        enum_value(self.method, AllocationMethod, "allocation method")
        integer(self.budget_units, "budget_units")
        boolean(self.round_completed, "round_completed")
        boolean(self.required_evidence_complete, "required_evidence_complete")
        offline_transfer(self.transfer_status)
        validate_precision(self.precision)
        require(
            self.rounding_method == "largest_remainder", "unsupported rounding method"
        )
        if self.outcome_reason is not None:
            text(self.outcome_reason, "outcome_reason")
        require(
            type(self.eligibility_exclusions) is tuple, "exclusions must be a tuple"
        )
        for exclusion in self.eligibility_exclusions:
            require(
                type(exclusion) is tuple and len(exclusion) == 2, "invalid exclusion"
            )
            agency_id(exclusion[0])
            text(exclusion[1], "exclusion reason")
        unique(tuple(a for a, _ in self.eligibility_exclusions), "excluded agencies")
        records(self.allocations, AgencyAllocation, "allocations")
        for allocation in self.allocations:
            participant = allocation.participation
            if participant.identity_context is not None:
                require(
                    participant.identity_context == self.identity
                    and participant.round_id == self.round_id,
                    "allocation participation belongs to another run, scope, or round",
                )
        agencies = tuple(a.participation.agency_id for a in self.allocations)
        unique(agencies, "allocated agencies")
        require(type(self.tie_break_order) is tuple, "tie_break_order must be a tuple")
        for agency in self.tie_break_order:
            agency_id(agency)
        require(
            len(self.tie_break_order) == 3
            and set(self.tie_break_order) == set(dict(AGENCY_PARTITIONS)),
            "tie_break_order must contain each registered agency exactly once",
        )
        if self.round_id == 1:
            require(
                self.method is AllocationMethod.ROUND1_EQUAL
                and self.contribution_gini is None
                and self.basic_fraction is None
                and all(
                    a.contribution is None and a.bonus_units == 0
                    for a in self.allocations
                ),
                "Round 1 has equal basic payments, no contribution scoring, and no adaptive split",
            )
        else:
            require(
                self.method is not AllocationMethod.ROUND1_EQUAL,
                "adaptive rewards start at Round 2",
            )
        if self.status is not RoundRewardStatus.FINALIZED_UNPAID:
            text(self.hold_reason, "hold_reason")
            require(
                not self.allocations
                and self.retained_units is None
                and self.contribution_gini is None
                and self.basic_fraction is None,
                "held allocations must not masquerade as finalized amounts",
            )
            return
        require(
            self.hold_reason is None, "finalized allocation cannot have a hold reason"
        )
        require(
            self.round_completed and self.required_evidence_complete,
            "finalized allocation requires a successful round and complete required evidence",
        )
        require(
            set(agencies) == set(dict(AGENCY_PARTITIONS)),
            "finalized allocations must include all registered agencies, even zero rewards",
        )
        require(
            all(
                not a.participation.basic_eligible
                for a in self.allocations
                if a.participation.agency_id in dict(self.eligibility_exclusions)
            ),
            "excluded agencies cannot remain reward eligible",
        )
        integer(self.retained_units, "retained_units")
        require(
            sum(a.basic_units + a.bonus_units for a in self.allocations)
            + self.retained_units
            == self.budget_units,
            "allocated plus retained units must equal the round budget",
        )
        eligible = tuple(a for a in self.allocations if a.participation.basic_eligible)
        if eligible:
            basic_amounts = tuple(a.basic_units for a in eligible)
            require(
                max(basic_amounts) - min(basic_amounts) <= 1,
                "equal basic payments may differ by at most one smallest unit",
            )
        if not eligible:
            require(
                self.retained_units == self.budget_units,
                "no eligible agencies means the full budget is retained",
            )
        if self.round_id == 1:
            require(
                not eligible or self.retained_units == 0,
                "eligible Round 1 uses the full budget",
            )
            return
        record(self.contribution_gini, GiniMeasurement, "contribution_gini")
        require(
            set(self.contribution_gini.population)
            == set(a.participation.agency_id for a in eligible),
            "Contribution Gini must include all basic-eligible agencies, including zeros",
        )
        require(
            all(a.contribution is not None for a in self.allocations),
            "adaptive round must preserve every original contribution",
        )
        positive = any(a.contribution.bonus_score > 0 for a in eligible)
        if not eligible:
            require(
                self.method is AllocationMethod.NO_ELIGIBLE
                and self.basic_fraction is None
                and self.contribution_gini.normalized is None,
                "no-eligible case must be explicit",
            )
        elif not positive:
            require(
                self.method is AllocationMethod.NO_POSITIVE_FALLBACK
                and self.basic_fraction == Decimal("0.20")
                and self.contribution_gini.normalized is None
                and all(a.bonus_units == 0 for a in self.allocations),
                "no-positive fallback requires a 20% basic split, unavailable Gini, and no bonuses",
            )
        else:
            require(
                self.method is AllocationMethod.ADAPTIVE
                and self.contribution_gini.normalized is not None,
                "positive contributions require the adaptive method and available Contribution Gini",
            )
            decimal_value(self.basic_fraction, "basic_fraction")
            require(
                Decimal("0.20") <= self.basic_fraction <= Decimal("0.40"),
                "adaptive basic fraction must be 20% to 40%",
            )
            require(
                Fraction(self.basic_fraction)
                == Fraction(1, 5)
                + Fraction(1, 5) * Fraction(self.contribution_gini.normalized),
                "basic_fraction must match the declared Contribution Gini rule",
            )
            require(
                self.retained_units == 0,
                "positive contribution allocation uses the whole round budget",
            )
        if eligible:
            # Check supplied pool totals; this does not select a rounding outcome.
            pool = self.budget_units * Fraction(self.basic_fraction)
            lower = pool.numerator // pool.denominator
            upper = -(-pool.numerator // pool.denominator)
            require(
                sum(a.basic_units for a in eligible) in (lower, upper),
                "supplied basic pool does not match its declared fraction within rounding",
            )


@dataclass(frozen=True, slots=True)
class RoundAllocationReference:
    round_id: int
    allocation_id: str
    artifact: ArtifactReference

    def __post_init__(self) -> None:
        integer(self.round_id, "round_id", 1)
        text(self.allocation_id, "allocation_id")
        record(self.artifact, ArtifactReference, "allocation artifact")


@dataclass(frozen=True, slots=True)
class AgencyTotal:
    agency_id: str
    unpaid_units: int

    def __post_init__(self) -> None:
        agency_id(self.agency_id)
        integer(self.unpaid_units, "unpaid_units")


@dataclass(frozen=True, slots=True)
class AccumulatedRewards:
    identity: RunIdentity
    status: UnpaidStatus
    source_allocations: tuple[RoundAllocationReference, ...]
    agency_totals: tuple[AgencyTotal, ...]
    included_budget_units: int
    retained_units: int
    hold_reason: str | None

    def __post_init__(self) -> None:
        record(self.identity, RunIdentity, "identity")
        enum_value(self.status, UnpaidStatus, "unpaid status")
        records(self.source_allocations, RoundAllocationReference, "source_allocations")
        records(self.agency_totals, AgencyTotal, "agency_totals")
        unique(tuple(r.round_id for r in self.source_allocations), "source rounds")
        unique(
            tuple(r.allocation_id for r in self.source_allocations),
            "source allocation IDs",
        )
        unique(tuple(t.agency_id for t in self.agency_totals), "agency totals")
        require(
            set(t.agency_id for t in self.agency_totals)
            == set(dict(AGENCY_PARTITIONS)),
            "totals must include all three registered agencies",
        )
        integer(self.included_budget_units, "included_budget_units")
        integer(self.retained_units, "retained_units")
        require(
            sum(t.unpaid_units for t in self.agency_totals) + self.retained_units
            == self.included_budget_units,
            "unpaid totals plus retained budget must equal included budget",
        )
        require(
            bool(self.source_allocations) or self.included_budget_units == 0,
            "nonzero accumulated amounts require source allocation references",
        )
        if self.status is UnpaidStatus.HELD:
            text(self.hold_reason, "hold_reason")
        else:
            require(self.hold_reason is None, "unheld totals cannot have a hold reason")


@dataclass(frozen=True, slots=True)
class TrainingCompletionOutcome:
    identity: RunIdentity
    status: TrainingStatus
    planned_rounds: int
    completed_rounds: tuple[int, ...]
    reason: str
    completion_reference: ArtifactReference | None
    early_stopping_verified: bool = False

    def __post_init__(self) -> None:
        record(self.identity, RunIdentity, "identity")
        enum_value(self.status, TrainingStatus, "training status")
        integer(self.planned_rounds, "planned_rounds", 1)
        require(
            type(self.completed_rounds) is tuple, "completed_rounds must be a tuple"
        )
        for round_id in self.completed_rounds:
            integer(round_id, "completed round", 1)
        require(
            self.completed_rounds == tuple(range(1, len(self.completed_rounds) + 1))
            and len(self.completed_rounds) <= self.planned_rounds,
            "completed rounds must be contiguous and within the planned limit",
        )
        text(self.reason, "completion reason")
        boolean(self.early_stopping_verified, "early_stopping_verified")
        if self.completion_reference is not None:
            record(self.completion_reference, ArtifactReference, "completion_reference")
        success = self.status in (
            TrainingStatus.SUCCESS_FULL,
            TrainingStatus.SUCCESS_EARLY_STOP,
        )
        require(
            not success or self.completion_reference is not None,
            "success requires completion evidence",
        )
        if self.status is TrainingStatus.SUCCESS_FULL:
            require(
                len(self.completed_rounds) == self.planned_rounds,
                "full success requires all planned rounds",
            )
        if self.status is TrainingStatus.SUCCESS_EARLY_STOP:
            require(
                self.early_stopping_verified
                and 0 < len(self.completed_rounds) < self.planned_rounds,
                "early-stop success requires completed rounds and verified stopping evidence",
            )
        else:
            require(
                not self.early_stopping_verified,
                "early-stopping verification belongs only to early-stop success",
            )


@dataclass(frozen=True, slots=True)
class OfflineSettlementApproval:
    identity: RunIdentity
    settlement_id: str
    reviewer_id: str
    approved_snapshot: ArtifactReference
    approved_at: str
    transfer_status: TransferStatus = TransferStatus.NOT_SUBMITTED

    def __post_init__(self) -> None:
        record(self.identity, RunIdentity, "identity")
        require(
            self.identity.scope is CalculationScope.SIMULATION,
            "only simulation review approval is enabled",
        )
        text(self.settlement_id, "settlement_id")
        text(self.reviewer_id, "reviewer_id")
        record(self.approved_snapshot, ArtifactReference, "approved_snapshot")
        text(self.approved_at, "approved_at")
        try:
            instant = datetime.fromisoformat(self.approved_at)
            require(instant.tzinfo is not None, "approved_at must include a timezone")
        except ValueError as exc:
            raise RewardValidationError(
                "approved_at must be an ISO timestamp with timezone"
            ) from exc
        offline_transfer(self.transfer_status)


@dataclass(frozen=True, slots=True)
class FinalSettlement:
    identity: RunIdentity
    settlement_id: str
    status: SettlementStatus
    completion: TrainingCompletionOutcome
    accumulated: AccumulatedRewards
    snapshot: ArtifactReference
    approval: OfflineSettlementApproval | None
    hold_reason: str | None
    transfer_status: TransferStatus = TransferStatus.NOT_SUBMITTED

    def __post_init__(self) -> None:
        record(self.identity, RunIdentity, "identity")
        text(self.settlement_id, "settlement_id")
        enum_value(self.status, SettlementStatus, "settlement status")
        record(self.completion, TrainingCompletionOutcome, "completion")
        record(self.accumulated, AccumulatedRewards, "accumulated")
        record(self.snapshot, ArtifactReference, "snapshot")
        require(
            self.completion.identity == self.identity == self.accumulated.identity,
            "settlement records must belong to the same run, policy, and scope",
        )
        require(
            self.identity.scope is CalculationScope.SIMULATION,
            "comparison results cannot become settlement records",
        )
        offline_transfer(self.transfer_status)
        if self.status is SettlementStatus.HELD:
            text(self.hold_reason, "hold_reason")
            require(self.approval is None, "held settlement cannot be approved")
            if self.completion.status in (
                TrainingStatus.FAILED,
                TrainingStatus.INTERRUPTED,
            ):
                require(
                    self.accumulated.status is UnpaidStatus.HELD,
                    "failed or interrupted training must hold accumulated rewards",
                )
            return
        require(self.hold_reason is None, "unheld settlement cannot have a hold reason")
        require(
            self.completion.status
            in (TrainingStatus.SUCCESS_FULL, TrainingStatus.SUCCESS_EARLY_STOP),
            "settlement requires successful training completion",
        )
        require(
            self.accumulated.status is UnpaidStatus.UNPAID,
            "held unpaid totals block settlement",
        )
        require(
            tuple(sorted(r.round_id for r in self.accumulated.source_allocations))
            == self.completion.completed_rounds,
            "every completed round must have a source allocation",
        )
        if self.status is SettlementStatus.OFFLINE_APPROVED:
            record(self.approval, OfflineSettlementApproval, "approval")
            require(
                self.approval.identity == self.identity
                and self.approval.settlement_id == self.settlement_id
                and self.approval.approved_snapshot == self.snapshot,
                "approval must bind the exact settlement snapshot",
            )
        else:
            require(self.approval is None, "draft settlement cannot carry an approval")
