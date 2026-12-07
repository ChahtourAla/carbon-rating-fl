"""Deterministic nonpayable review drafts, derived without ledger writes.

Completion owns training verification; accumulation owns summation. A fresh
completion snapshot supplies every amount. A final optimistic ledger fence only
detects changes, never mixes money from a second snapshot into the draft.
"""

import hashlib
import json
from dataclasses import dataclass
from decimal import Decimal

from .accumulation import _accumulate_snapshot
from .completion import (
    TRUST_LIMITATION,
    CompletionAdapter,
    CompletionAssessment,
    verify_completion,
)
from .prospective import verification_scope
from .schema import (
    ArtifactReference,
    CalculationScope,
    RunIdentity,
    TrainingStatus,
    integer,
    require,
    text,
    validate_precision,
)
from .shapley import _document, _revalidate
from .storage import MAX_UNITS, RewardLedger


def _amount(value):
    integer(value, "draft smallest units")
    require(value <= MAX_UNITS, "draft amount exceeds signed 64-bit range")


def _digest(value):
    return hashlib.sha256(_canonical(value).encode("utf-8")).hexdigest()


def _canonical(value):
    """Strict JSON-shaped values: no floats, implicit casts or unknown objects."""
    if type(value) is dict:
        require(all(type(k) is str for k in value), "invalid draft JSON key")
        for item in value.values():
            _canonical(item)
    elif type(value) is list:
        for item in value:
            _canonical(item)
    else:
        require(
            value is None or type(value) in (bool, int, str),
            "inexact or unsupported draft JSON value",
        )
    return json.dumps(
        value, sort_keys=True, separators=(",", ":"), ensure_ascii=True, allow_nan=False
    )


def _sources(value):
    require(
        type(value) is tuple and bool(value), "missing immutable allocation sources"
    )
    rounds = tuple(r for r, _ in value)
    require(
        rounds == tuple(range(1, len(rounds) + 1)),
        "duplicate or incomplete executed-round sources",
    )
    for r, sha in value:
        integer(r, "source round", 1)
        ArtifactReference("allocation.json", sha)


@dataclass(frozen=True, slots=True)
class SettlementLine:
    participant_id: str
    basic_units: int
    bonus_units: int
    total_units: int
    executed_round_count: int
    source_allocations: tuple[tuple[int, str], ...]
    registry_sha256: str

    def __post_init__(self):
        text(self.participant_id, "participant_id")
        for value in (self.basic_units, self.bonus_units, self.total_units):
            _amount(value)
        require(
            self.total_units == self.basic_units + self.bonus_units,
            "participant draft does not reconcile",
        )
        _sources(self.source_allocations)
        integer(self.executed_round_count, "executed_round_count", 1)
        require(
            self.executed_round_count == len(self.source_allocations),
            "incorrect participant round count",
        )
        ArtifactReference("registry.json", self.registry_sha256)


@dataclass(frozen=True, slots=True)
class SettlementDraft:
    identity: RunIdentity
    policy_sha256: str
    registry_sha256: str
    registry_version: str
    adapter_id: str
    adapter_version: str
    run_reference: ArtifactReference
    configuration_reference: ArtifactReference
    completion_sha256: str
    accumulation_sha256: str
    ledger_snapshot_sha256: str
    termination_reason: TrainingStatus
    maximum_rounds: int
    executed_round_ids: tuple[int, ...]
    terminal_reference: ArtifactReference
    selected_model: ArtifactReference
    selected_round: int
    stopping_reference: ArtifactReference | None
    source_allocations: tuple[tuple[int, str], ...]
    round_evidence: tuple[tuple[int, ArtifactReference], ...]
    precision: Decimal
    lines: tuple[SettlementLine, ...]
    total_basic_units: int
    total_bonus_units: int
    total_allocated_units: int
    total_retained_units: int
    total_budget_units: int
    verification_results: tuple[str, ...]
    unit_definition: str = "virtual_reward_units"
    method: str = "consolidated_finalized_rounds_v1"
    status: str = "draft_nonpayable"
    ready_for_offline_review: bool = True
    reconciled: bool = True
    payable: bool = False
    payment_authorized: bool = False
    entitlement_created: bool = False
    trust_limitation: str = TRUST_LIMITATION
    schema_version: str = "settlement_draft_v1"

    def __post_init__(self):
        self.identity.__post_init__()
        require(
            self.identity.scope is CalculationScope.SIMULATION,
            "only selected-policy simulation drafts are supported",
        )
        for sha in (
            self.policy_sha256,
            self.registry_sha256,
            self.completion_sha256,
            self.accumulation_sha256,
            self.ledger_snapshot_sha256,
        ):
            ArtifactReference("reference.json", sha)
        require(
            self.ledger_snapshot_sha256 == self.accumulation_sha256,
            "ledger/accumulation snapshot mismatch",
        )
        for value in (self.registry_version, self.adapter_id, self.adapter_version):
            text(value, "draft binding")
        for ref in (
            self.run_reference,
            self.configuration_reference,
            self.terminal_reference,
            self.selected_model,
        ):
            require(type(ref) is ArtifactReference, "missing draft evidence reference")
            ref.__post_init__()
        _sources(self.source_allocations)
        require(
            type(self.executed_round_ids) is tuple
            and self.executed_round_ids == tuple(r for r, _ in self.source_allocations),
            "incorrect executed rounds",
        )
        integer(self.maximum_rounds, "maximum_rounds", 1)
        integer(self.selected_round, "selected_round", 1)
        require(
            self.selected_round in self.executed_round_ids,
            "selected checkpoint is not from this executed history",
        )
        require(
            (
                self.termination_reason is TrainingStatus.SUCCESS_FULL
                and len(self.executed_round_ids) == self.maximum_rounds
            )
            or (
                self.termination_reason is TrainingStatus.SUCCESS_EARLY_STOP
                and len(self.executed_round_ids) < self.maximum_rounds
                and type(self.stopping_reference) is ArtifactReference
            ),
            "draft requires successful verified termination",
        )
        require(
            type(self.round_evidence) is tuple
            and tuple(r for r, _ in self.round_evidence) == self.executed_round_ids,
            "missing or duplicate round evidence",
        )
        require(
            all(type(ref) is ArtifactReference for _, ref in self.round_evidence),
            "invalid round evidence",
        )
        validate_precision(self.precision)
        require(
            type(self.lines) is tuple
            and all(type(line) is SettlementLine for line in self.lines),
            "invalid draft lines",
        )
        ids = tuple(line.participant_id for line in self.lines)
        require(
            ids == tuple(sorted(set(ids))), "duplicate or unordered draft participants"
        )
        for line in self.lines:
            line.__post_init__()
            require(
                line.source_allocations == self.source_allocations
                and line.registry_sha256 == self.registry_sha256,
                "participant source or registry mismatch",
            )
        for value in (
            self.total_basic_units,
            self.total_bonus_units,
            self.total_allocated_units,
            self.total_retained_units,
            self.total_budget_units,
        ):
            _amount(value)
        require(
            self.total_basic_units == sum(line.basic_units for line in self.lines)
            and self.total_bonus_units == sum(line.bonus_units for line in self.lines)
            and self.total_allocated_units
            == sum(line.total_units for line in self.lines)
            and self.total_allocated_units
            == self.total_basic_units + self.total_bonus_units
            and self.total_budget_units
            == self.total_allocated_units + self.total_retained_units,
            "draft budget reconciliation failed",
        )
        require(
            self.status == "draft_nonpayable"
            and self.method == "consolidated_finalized_rounds_v1"
            and self.schema_version == "settlement_draft_v1"
            and self.unit_definition == "virtual_reward_units"
            and self.ready_for_offline_review is True
            and self.reconciled is True
            and self.payable is False
            and self.payment_authorized is False
            and self.entitlement_created is False,
            "offline draft cannot create payment authority",
        )
        require(
            type(self.verification_results) is tuple
            and self.trust_limitation == TRUST_LIMITATION,
            "invalid draft verification metadata",
        )
        for value in self.verification_results:
            text(value, "verification result")

    @property
    def scope(self):
        return self.identity.scope

    def to_dict(self):
        return _document(self)

    @property
    def content_sha256(self):
        return _digest(self.to_dict())

    def to_json(self):
        return _canonical(self.to_dict())


@dataclass(frozen=True, slots=True)
class SettlementPreparation:
    identity: RunIdentity
    status: str
    draft: SettlementDraft | None
    completion: CompletionAssessment | None
    reason_codes: tuple[str, ...]
    messages: tuple[str, ...]

    def __post_init__(self):
        self.identity.__post_init__()
        require(
            self.status in ("draft_nonpayable", "held", "rejected"),
            "invalid draft preparation status",
        )
        require(
            (self.draft is not None) == (self.status == "draft_nonpayable"),
            "held preparation cannot contain draft amounts",
        )
        require(
            type(self.reason_codes) is tuple and type(self.messages) is tuple,
            "mutable preparation metadata",
        )
        if self.draft is not None:
            require(
                self.draft.identity == self.identity
                and type(self.completion) is CompletionAssessment
                and self.completion.content_sha256 == self.draft.completion_sha256,
                "draft completion binding mismatch",
            )
            current = self.completion
            require(
                current.identity == self.identity
                and current.status == "verified_offline"
                and current.training_completion_verified
                and current.reward_coverage_verified
                and current.accumulation is not None
                and current.termination is not None,
                "accepted draft requires verified completion and reward coverage",
            )
            totals = current.accumulation
            require(
                self.draft.accumulation_sha256 == current.accumulation_sha256
                and self.draft.policy_sha256 == current.policy_sha256
                and self.draft.registry_sha256 == current.registry_sha256
                and self.draft.executed_round_ids == current.executed_round_ids
                and self.draft.source_allocations == current.allocation_references
                and self.draft.precision == totals.precision,
                "draft differs from the verified completion snapshot",
            )
            require(
                tuple(
                    (p.participant_id, p.basic_units, p.bonus_units, p.total_units)
                    for p in self.draft.lines
                )
                == tuple(
                    (p.participant_id, p.basic_units, p.bonus_units, p.total_units)
                    for p in totals.participants
                )
                and (
                    self.draft.total_basic_units,
                    self.draft.total_bonus_units,
                    self.draft.total_allocated_units,
                    self.draft.total_retained_units,
                    self.draft.total_budget_units,
                )
                == (
                    totals.total_basic_units,
                    totals.total_bonus_units,
                    totals.total_allocated_units,
                    totals.total_retained_units,
                    totals.total_budget_units,
                ),
                "draft amounts differ from verified cumulative records",
            )

    @property
    def ready_for_offline_review(self):
        return self.draft is not None


@verification_scope()
def prepare_settlement(
    ledger: RewardLedger,
    identity: RunIdentity,
    adapter: CompletionAdapter,
    *,
    terminal_reference: ArtifactReference | None = None,
    prior_assessment: CompletionAssessment | None = None,
) -> SettlementPreparation:
    """Fresh evidence verification; no use of an old assessment as authority."""
    require(type(identity) is RunIdentity, "explicit run identity required")
    _revalidate(identity)
    if identity.scope is not CalculationScope.SIMULATION:
        return SettlementPreparation(
            identity,
            "rejected",
            None,
            None,
            ("nonselected_calculation_scope",),
            ("Comparison records cannot become selected-policy settlement drafts.",),
        )
    current = None
    try:
        current = verify_completion(
            ledger, identity, adapter, terminal_reference=terminal_reference
        )
        _revalidate(current)
        if prior_assessment is not None:
            require(
                type(prior_assessment) is CompletionAssessment,
                "invalid prior completion record",
            )
            _revalidate(prior_assessment)
            require(
                prior_assessment.identity == identity,
                "prior assessment belongs to another run/policy/scope",
            )
            if prior_assessment.content_sha256 != current.content_sha256:
                return SettlementPreparation(
                    identity,
                    "held",
                    None,
                    current,
                    ("stale_completion_assessment",) + current.reason_codes,
                    ("Current verified sources differ from the prior assessment.",)
                    + current.messages,
                )
        if (
            current.status != "verified_offline"
            or not current.training_completion_verified
            or not current.reward_coverage_verified
        ):
            return SettlementPreparation(
                identity,
                "held",
                None,
                current,
                ("completion_not_verified",) + current.reason_codes,
                current.messages,
            )
        accumulated, termination = current.accumulation, current.termination
        require(
            accumulated is not None
            and termination is not None
            and accumulated.reconciled,
            "verified completion lacks reconciled sources",
        )
        require(
            accumulated.identity == identity
            and accumulated.included_round_ids == current.executed_round_ids
            and accumulated.source_allocations == current.allocation_references
            and not accumulated.held_rounds
            and not accumulated.missing_round_ids,
            "completed-round accumulation coverage mismatch",
        )
        lines = tuple(
            SettlementLine(
                p.participant_id,
                p.basic_units,
                p.bonus_units,
                p.total_units,
                p.finalized_round_count,
                p.source_allocations,
                accumulated.registry_sha256,
            )
            for p in accumulated.participants
        )
        draft = SettlementDraft(
            identity,
            accumulated.policy_sha256,
            accumulated.registry_sha256,
            accumulated.registry_version,
            termination.adapter_id,
            termination.adapter_version,
            termination.run_reference,
            termination.configuration_reference,
            current.content_sha256,
            accumulated.content_sha256,
            accumulated.content_sha256,
            termination.reason,
            termination.maximum_rounds,
            current.executed_round_ids,
            termination.terminal_reference,
            termination.selected_model,
            termination.selected_round,
            termination.stopping_reference,
            accumulated.source_allocations,
            tuple((r.round_id, r.evidence_reference) for r in termination.rounds),
            accumulated.precision,
            lines,
            accumulated.total_basic_units,
            accumulated.total_bonus_units,
            accumulated.total_allocated_units,
            accumulated.total_retained_units,
            accumulated.total_budget_units,
            current.reason_codes,
        )
        # This second view is a freshness fence, not a second source of amounts.
        # It rejects a concurrent change without ever mixing snapshots.
        fence = _accumulate_snapshot(ledger.read_run_snapshot(identity))
        require(
            fence.content_sha256 == current.accumulation_sha256,
            "ledger changed during draft preparation",
        )
        require(
            tuple(p.participant_id for p in lines)
            == tuple(p.participant_id for p in fence.participants),
            "draft participant set differs from frozen registry",
        )
        return SettlementPreparation(
            identity,
            "draft_nonpayable",
            draft,
            current,
            ("ready_for_offline_review", "nonpayable_scope"),
            ("Derived from current verified evidence; no payment authorization.",),
        )
    except Exception as exc:
        return SettlementPreparation(
            identity,
            "held",
            None,
            current,
            ("draft_source_invalid",),
            (str(exc) or type(exc).__name__,),
        )


@verification_scope()
def validate_settlement_draft(
    candidate,
    ledger: RewardLedger,
    identity: RunIdentity,
    adapter: CompletionAdapter,
    *,
    terminal_reference: ArtifactReference | None = None,
) -> SettlementPreparation:
    """Rebuild from current sources, then compare actual supplied contents.

    Accept a typed draft, its to_dict() body, or strict JSON. A caller's hash is
    never used as evidence. This is validation, not offline review or approval.
    """
    fresh = prepare_settlement(
        ledger, identity, adapter, terminal_reference=terminal_reference
    )
    if fresh.draft is None:
        return fresh
    try:
        if type(candidate) is SettlementDraft:
            _revalidate(candidate)
            payload = candidate.to_dict()
        elif type(candidate) is dict:
            payload = candidate
        else:
            require(type(candidate) is str, "unsupported serialized draft")

            def pairs(values):
                result = {}
                for k, value in values:
                    require(k not in result, "duplicate draft JSON key")
                    result[k] = value
                return result

            def invalid(value):
                raise ValueError("inexact/nonfinite JSON number forbidden")

            payload = json.loads(
                candidate,
                object_pairs_hook=pairs,
                parse_float=invalid,
                parse_constant=invalid,
            )
        require(
            type(payload) is dict and _canonical(payload) == fresh.draft.to_json(),
            "draft contents or source references differ from current verified draft",
        )
        return fresh
    except Exception as exc:
        return SettlementPreparation(
            identity,
            "rejected",
            None,
            fresh.completion,
            ("draft_content_mismatch",),
            (str(exc) or type(exc).__name__,),
        )
