"""General read-only completion assessment; adapters verify training semantics.

All scopes remain nonpayable. Trusted controller references and a compatible
adapter are required; neither a status string nor a local hash authenticates
training. No model, dataset, network or training runtime import lives here.
"""

import hashlib
import json
from dataclasses import dataclass
from typing import Protocol

from .accumulation import AccumulationResult, _accumulate_snapshot
from .prospective import verification_scope
from .schema import (
    ArtifactReference,
    RunIdentity,
    TrainingStatus,
    integer,
    require,
    text,
)
from .shapley import _document, _revalidate
from .storage import RewardLedger, RunSnapshot

TRUST_LIMITATION = "Controller-supplied offline simulation; hashes verify consistency, not honest training or real-world authentication."


class CompletionEvidenceMissing(ValueError):
    """No trusted terminal evidence is available."""


@dataclass(frozen=True, slots=True)
class CompletedRound:
    round_id: int
    evidence_reference: ArtifactReference
    accepted_participant_ids: tuple[str, ...]
    model_reference: ArtifactReference | None = None

    def __post_init__(self):
        integer(self.round_id, "round_id", 1)
        require(
            type(self.evidence_reference) is ArtifactReference,
            "missing round reference",
        )
        require(
            type(self.accepted_participant_ids) is tuple
            and self.accepted_participant_ids
            == tuple(sorted(set(self.accepted_participant_ids))),
            "duplicate or unordered accepted participants",
        )
        for p in self.accepted_participant_ids:
            text(p, "participant ID")


@dataclass(frozen=True, slots=True)
class VerifiedTermination:
    """A compatible trusted adapter's verified training evidence, not a claim."""

    identity: RunIdentity
    policy_sha256: str
    registry_sha256: str
    run_reference: ArtifactReference
    configuration_reference: ArtifactReference
    adapter_id: str
    adapter_version: str
    maximum_rounds: int
    rounds: tuple[CompletedRound, ...]
    reason: TrainingStatus
    terminal_reference: ArtifactReference
    stopping_reference: ArtifactReference | None
    selected_model: ArtifactReference | None
    selected_round: int | None
    model_selection_reference: ArtifactReference | None
    details: tuple[str, ...]
    reason_detail: str
    numbering: str = "one_based_contiguous"

    def __post_init__(self):
        self.identity.__post_init__()
        integer(self.maximum_rounds, "maximum_rounds", 1)
        require(
            type(self.rounds) is tuple
            and all(type(r) is CompletedRound for r in self.rounds),
            "invalid verified rounds",
        )
        require(
            type(self.reason) is TrainingStatus
            and self.reason is not TrainingStatus.RUNNING,
            "unsupported termination reason",
        )
        require(self.numbering == "one_based_contiguous", "unsupported round numbering")
        for value in (self.adapter_id, self.adapter_version, self.reason_detail):
            text(value, "termination metadata")
        require(type(self.details) is tuple, "verification details must be immutable")
        for value in self.details:
            text(value, "verification detail")
        ArtifactReference("policy.json", self.policy_sha256)
        ArtifactReference("registry.json", self.registry_sha256)
        for ref in (
            self.run_reference,
            self.configuration_reference,
            self.terminal_reference,
        ):
            require(type(ref) is ArtifactReference, "missing termination binding")
        require(
            (self.selected_round is None) == (self.selected_model is None),
            "incomplete checkpoint selection",
        )
        if self.selected_round is not None:
            integer(self.selected_round, "selected_round", 1)


class CompletionAdapter(Protocol):
    adapter_id: str
    completion_version: str

    def verify_completion(
        self, snapshot: RunSnapshot, terminal_reference: ArtifactReference
    ) -> VerifiedTermination: ...


@dataclass(frozen=True, slots=True)
class CompletionAssessment:
    identity: RunIdentity
    status: str
    training_status: TrainingStatus
    training_completion_verified: bool
    reward_coverage_verified: bool
    policy_sha256: str | None
    registry_sha256: str | None
    run_reference: ArtifactReference | None
    adapter_id: str | None
    adapter_version: str | None
    termination: VerifiedTermination | None
    executed_round_ids: tuple[int, ...]
    last_executed_round: int | None
    missing_allocation_round_ids: tuple[int, ...]
    held_required_round_ids: tuple[int, ...]
    unexpected_allocation_round_ids: tuple[int, ...]
    accumulation: AccumulationResult | None
    accumulation_sha256: str | None
    allocation_references: tuple[tuple[int, str], ...]
    reason_codes: tuple[str, ...]
    messages: tuple[str, ...]
    trust_limitation: str = TRUST_LIMITATION
    nonpayable_scope: bool = True
    settlement_ready: bool = False
    payment_authorized: bool = False
    schema_version: str = "completion_assessment_v1"

    def __post_init__(self):
        self.identity.__post_init__()
        require(
            type(self.training_status) is TrainingStatus, "invalid training outcome"
        )
        require(
            type(self.training_completion_verified) is bool
            and type(self.reward_coverage_verified) is bool,
            "invalid verification flags",
        )
        for value in (
            self.executed_round_ids,
            self.missing_allocation_round_ids,
            self.held_required_round_ids,
            self.unexpected_allocation_round_ids,
            self.allocation_references,
        ):
            require(type(value) is tuple, "assessment collections must be immutable")
        require(
            self.last_executed_round
            == (self.executed_round_ids[-1] if self.executed_round_ids else None),
            "incorrect last executed round",
        )
        require(
            self.nonpayable_scope is True
            and self.settlement_ready is False
            and self.payment_authorized is False,
            "completion cannot authorize payment",
        )
        require(
            self.status in ("verified_offline", "held", "failed", "interrupted"),
            "invalid assessment status",
        )
        require(
            type(self.reason_codes) is tuple and type(self.messages) is tuple,
            "mutable assessment",
        )
        if self.accumulation is not None:
            require(
                self.accumulation.identity == self.identity
                and self.accumulation.content_sha256 == self.accumulation_sha256
                and self.accumulation.source_allocations == self.allocation_references,
                "accumulation snapshot mismatch",
            )
        require(
            self.status != "verified_offline"
            or (self.training_completion_verified and self.reward_coverage_verified),
            "unverified completion cannot succeed",
        )

    @property
    def scope(self):
        return self.identity.scope

    def to_dict(self):
        return _document(self)

    @property
    def content_sha256(self):
        return hashlib.sha256(
            json.dumps(self.to_dict(), sort_keys=True, separators=(",", ":")).encode()
        ).hexdigest()


@verification_scope()
def verify_completion(
    ledger: RewardLedger,
    identity: RunIdentity,
    adapter: CompletionAdapter,
    *,
    terminal_reference: ArtifactReference | None = None,
    include_comparison: bool = False,
) -> CompletionAssessment:
    """Verify one ledger snapshot. No write or future payment authority."""
    _revalidate(identity)
    snapshot = accumulated = termination = None
    codes, messages = [], []
    training_status = TrainingStatus.UNKNOWN
    executed = missing = held = unexpected = ()
    training_ok = coverage_ok = False
    try:
        snapshot = ledger.read_run_snapshot(
            identity, include_comparison=include_comparison
        )
        accumulated = _accumulate_snapshot(snapshot)
        require(
            getattr(adapter, "adapter_id", None) == snapshot.adapter_id
            and callable(getattr(adapter, "verify_completion", None))
            and type(getattr(adapter, "completion_version", None)) is str,
            "unknown or incompatible completion adapter",
        )
        if terminal_reference is None:
            raise CompletionEvidenceMissing(
                "a controller-pinned terminal reference is required"
            )
        _revalidate(terminal_reference)
        require(
            type(terminal_reference) is ArtifactReference, "invalid terminal reference"
        )
        termination = adapter.verify_completion(snapshot, terminal_reference)
        require(
            type(termination) is VerifiedTermination,
            "adapter returned an unverified status claim",
        )
        _revalidate(termination)
        require(
            termination.identity == identity
            and termination.policy_sha256 == snapshot.policy_sha256
            and termination.registry_sha256 == snapshot.registry_sha256
            and termination.run_reference == snapshot.run_reference
            and termination.adapter_id == snapshot.adapter_id
            and termination.adapter_version == adapter.completion_version
            and termination.terminal_reference == terminal_reference,
            "termination run/policy/registry/adapter binding mismatch",
        )
        executed = tuple(r.round_id for r in termination.rounds)
        if snapshot.budget_binding is not None:
            require(
                executed == tuple(r for r, _ in snapshot.budget_binding.schedule),
                "executed rounds differ from supplementary budget authorization",
            )
        require(
            executed == tuple(range(1, len(executed) + 1))
            and len(executed) <= termination.maximum_rounds,
            "invalid executed-round sequence",
        )
        require(
            all(
                r.accepted_participant_ids == snapshot.registry.ids
                for r in termination.rounds
            ),
            "accepted participant coverage mismatch",
        )
        if termination.reason in (
            TrainingStatus.SUCCESS_FULL,
            TrainingStatus.SUCCESS_EARLY_STOP,
        ):
            require(
                bool(executed)
                and termination.selected_round in executed
                and termination.selected_model is not None
                and termination.model_selection_reference is not None,
                "successful training lacks verified checkpoint selection",
            )
            if termination.reason is TrainingStatus.SUCCESS_FULL:
                require(
                    len(executed) == termination.maximum_rounds,
                    "maximum-round completion ended too soon",
                )
            else:
                require(
                    len(executed) < termination.maximum_rounds
                    and termination.stopping_reference is not None,
                    "early stopping lacks verified stopping evidence",
                )
            training_ok = True
        training_status = termination.reason
        allocated = {a.request.round_id: a for a in snapshot.allocations}
        observed_holds = {r for r, _ in snapshot.held_rounds}
        missing = tuple(r for r in executed if r not in allocated)
        held = tuple(r for r in missing if r in observed_holds)
        unexpected = tuple(sorted(set(allocated) - set(executed)))
        mismatched = tuple(
            r.round_id
            for r in termination.rounds
            if r.round_id in allocated
            and allocated[r.round_id].request.evidence_reference != r.evidence_reference
        )
        coverage_ok = training_status is not TrainingStatus.UNKNOWN and not (
            missing or unexpected or mismatched or observed_holds
        )
        if not coverage_ok:
            codes.append("reward_coverage_incomplete")
            messages.append(
                f"missing allocations={missing}; held={held}; unexpected={unexpected}; evidence mismatch={mismatched}; unresolved holds={tuple(sorted(observed_holds))}"
            )
        if training_status is TrainingStatus.FAILED:
            codes.append("run_failed")
        elif training_status is TrainingStatus.INTERRUPTED:
            codes.append("run_interrupted")
        elif training_status is TrainingStatus.UNKNOWN:
            codes.append("completion_evidence_missing")
        messages.append(termination.reason_detail)
    except CompletionEvidenceMissing as exc:
        codes.append("completion_evidence_missing")
        messages.append(str(exc))
    except (Exception, KeyboardInterrupt) as exc:
        training_ok = coverage_ok = False
        training_status = TrainingStatus.UNKNOWN
        codes.append("completion_evidence_invalid")
        messages.append(str(exc) or type(exc).__name__)
        termination = None
        executed = ()
    status = (
        "failed"
        if training_status is TrainingStatus.FAILED
        else "interrupted"
        if training_status is TrainingStatus.INTERRUPTED
        else "verified_offline"
        if training_ok and coverage_ok
        else "held"
    )
    if training_ok:
        codes.append("training_completion_verified")
    if coverage_ok:
        codes.append("reward_coverage_verified")
    codes.append("nonpayable_scope")
    return CompletionAssessment(
        identity,
        status,
        training_status,
        training_ok,
        coverage_ok,
        snapshot.policy_sha256 if snapshot else None,
        snapshot.registry_sha256 if snapshot else None,
        snapshot.run_reference if snapshot else None,
        snapshot.adapter_id if snapshot else None,
        getattr(adapter, "completion_version", None),
        termination,
        executed,
        executed[-1] if executed else None,
        missing,
        held,
        unexpected,
        accumulated,
        accumulated.content_sha256 if accumulated else None,
        accumulated.source_allocations if accumulated else (),
        tuple(codes),
        tuple(messages),
    )
