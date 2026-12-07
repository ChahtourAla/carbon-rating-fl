"""Pure N-participant exact signed attribution. No models, datasets, or payments."""

import hashlib
import json
from dataclasses import dataclass, fields, is_dataclass
from decimal import Decimal
from enum import Enum
from fractions import Fraction
from math import comb

from .framework import (
    ExactLimits,
    RoundRequest,
    UtilitySet,
    check_participation,
    enumerate_coalitions,
)
from .prospective import verification_scope
from .schema import (
    ArtifactReference,
    RewardValidationError,
    boolean,
    record,
    require,
    text,
)


def _document(value):
    """Lossless JSON-shaped provenance, with no implicit float conversion."""
    if type(value) is Fraction:
        return {"numerator": value.numerator, "denominator": value.denominator}
    if type(value) is Decimal:
        require(value.is_finite(), "nonfinite decimal provenance")
        return str(value)
    if isinstance(value, Enum):
        return value.value
    if is_dataclass(value):
        return {
            f.name: _document(getattr(value, f.name))
            for f in fields(value)
            if not (f.name == "budget_binding" and getattr(value, f.name) is None)
        }
    if type(value) is tuple:
        return [_document(v) for v in value]
    require(
        value is None or type(value) in (str, int, bool),
        "unsupported or inexact provenance value",
    )
    return value


def utility_set_sha256(utilities: UtilitySet) -> str:
    """Pin this exact evaluator output. Obtain/store the pin at the trusted boundary.

    A hash does not authenticate an unknown producer or replace adapter checks.
    """
    record(utilities, UtilitySet, "utilities")
    data = json.dumps(
        _document(utilities), sort_keys=True, separators=(",", ":"), allow_nan=False
    )
    return hashlib.sha256(data.encode("utf-8")).hexdigest()


@verification_scope()
def _revalidate(value):
    """Recheck nested frozen records, including improperly deserialized objects."""
    if is_dataclass(value):
        for item in fields(value):
            _revalidate(getattr(value, item.name))
        validator = getattr(value, "__post_init__", None)
        if validator is not None:
            validator()
    elif type(value) is tuple:
        for item in value:
            _revalidate(item)


class AttributionStatus(Enum):
    COMPLETE = "complete"
    HELD = "held"


@dataclass(frozen=True, slots=True)
class ParticipantContribution:
    participant_id: str
    signed_value: Fraction
    positive_score: Fraction
    basic_eligible: bool
    bonus_allowed: bool
    bonus_eligible: bool
    bonus_score: Fraction
    bonus_reason: str

    def __post_init__(self):
        text(self.participant_id, "participant_id")
        for value in (self.signed_value, self.positive_score, self.bonus_score):
            require(
                type(value) is Fraction, "contributions require exact Fraction values"
            )
        for value in (self.basic_eligible, self.bonus_allowed, self.bonus_eligible):
            boolean(value, "eligibility flag")
        require(
            self.positive_score == max(self.signed_value, Fraction()),
            "incorrect positive score",
        )
        expected = self.basic_eligible and self.bonus_allowed and self.signed_value > 0
        reason = (
            "participation_ineligible"
            if not self.basic_eligible
            else "bonus_not_allowed"
            if not self.bonus_allowed
            else "negative_contribution"
            if self.signed_value < 0
            else "zero_contribution"
            if self.signed_value == 0
            else "positive_eligible"
        )
        require(
            self.bonus_eligible == expected
            and self.bonus_score == (self.positive_score if expected else Fraction())
            and self.bonus_reason == reason,
            "incorrect bonus decision",
        )


def _contribution(participant_id, signed, decision):
    eligible = decision.basic_eligible and decision.bonus_allowed and signed > 0
    reason = (
        "participation_ineligible"
        if not decision.basic_eligible
        else "bonus_not_allowed"
        if not decision.bonus_allowed
        else "negative_contribution"
        if signed < 0
        else "zero_contribution"
        if signed == 0
        else "positive_eligible"
    )
    positive = max(signed, Fraction())
    return ParticipantContribution(
        participant_id,
        signed,
        positive,
        decision.basic_eligible,
        decision.bonus_allowed,
        eligible,
        positive if eligible else Fraction(),
        reason,
    )


@dataclass(frozen=True, slots=True)
class ShapleyResult:
    request: RoundRequest
    utility_sha256: str
    limits: ExactLimits
    status: AttributionStatus
    participant_ids: tuple[str, ...]
    contributions: tuple[ParticipantContribution, ...]
    sum_signed: Fraction | None
    full_utility: Fraction | None
    efficiency_verified: bool
    source_utilities: UtilitySet | None
    hold_reason: str | None
    method: str = "exact"
    schema_version: str = "shapley_v1"

    def __post_init__(self):
        record(self.request, RoundRequest, "request")
        record(self.limits, ExactLimits, "limits")
        ArtifactReference("utilities.json", self.utility_sha256)
        require(
            type(self.status) is AttributionStatus
            and self.method == "exact"
            and self.schema_version == "shapley_v1",
            "unsupported attribution result",
        )
        boolean(self.efficiency_verified, "efficiency_verified")
        require(
            self.participant_ids == self.request.registry.ids
            and type(self.contributions) is tuple,
            "incorrect attribution population",
        )
        if self.status is AttributionStatus.HELD:
            text(self.hold_reason, "hold_reason")
            require(
                not self.contributions
                and self.sum_signed is None
                and self.full_utility is None
                and not self.efficiency_verified
                and self.source_utilities is None,
                "held attribution cannot contain finalized contributions",
            )
            return
        record(self.source_utilities, UtilitySet, "source_utilities")
        require(
            self.request.round_id >= 2
            and bool(self.participant_ids)
            and self.source_utilities.evidence.request == self.request
            and self.hold_reason is None
            and self.efficiency_verified,
            "incorrect complete attribution context",
        )
        require(
            all(type(c) is ParticipantContribution for c in self.contributions)
            and tuple(c.participant_id for c in self.contributions)
            == self.participant_ids,
            "incomplete participant contributions",
        )
        require(
            type(self.sum_signed) is Fraction
            and type(self.full_utility) is Fraction
            and self.sum_signed
            == sum((c.signed_value for c in self.contributions), Fraction())
            and self.sum_signed == self.full_utility
            and self.full_utility == self.source_utilities.scores[-1].utility
            and self.source_utilities.scores[0].utility == 0,
            "exact Shapley efficiency failed",
        )
        decisions = {
            p.participant_id: p
            for p in check_participation(
                self.request.registry,
                self.request.round_id,
                self.source_utilities.evidence.participation,
            )
        }
        for contribution in self.contributions:
            require(
                contribution
                == _contribution(
                    contribution.participant_id,
                    contribution.signed_value,
                    decisions[contribution.participant_id],
                ),
                "eligibility changed during attribution",
            )
        require(
            utility_set_sha256(self.source_utilities) == self.utility_sha256,
            "source utility hash mismatch",
        )

    def to_dict(self) -> dict:
        """Export all provenance and exact numerator/denominator pairs."""
        return _document(self)


def calculate_shapley(
    utilities: UtilitySet,
    *,
    expected_request: RoundRequest,
    expected_utility_sha256: str,
    limits: ExactLimits | None = None,
) -> ShapleyResult:
    """Coalition formula, O(N*2^N) exact operations; no N! permutation loop.

    The trusted caller supplies the expected evaluator-output hash and context.
    This pure stage cannot re-authenticate model files or a dishonest adapter.
    Missing/invalid games return held results; invalid caller settings raise.
    """
    record(expected_request, RoundRequest, "expected_request")
    _revalidate(expected_request)
    ArtifactReference("utilities.json", expected_utility_sha256)
    if limits is not None:
        record(limits, ExactLimits, "limits")
        limits.__post_init__()
    # No resource escalation: a separate override may tighten, never expand,
    # the limits under which the evaluator's source game was approved.
    selected_limits = limits if limits is not None else ExactLimits()
    if (
        limits is None
        and type(utilities) is UtilitySet
        and type(utilities.limits) is ExactLimits
    ):
        try:
            utilities.limits.__post_init__()
            selected_limits = utilities.limits
        except RewardValidationError:
            pass  # Malformed source settings are rejected inside the held-result boundary.
    record(selected_limits, ExactLimits, "limits")
    selected_limits.__post_init__()
    ids = expected_request.registry.ids
    common = dict(
        request=expected_request,
        utility_sha256=expected_utility_sha256,
        limits=selected_limits,
        participant_ids=ids,
    )
    try:
        require(expected_request.round_id >= 2, "Round 1 attribution is not applicable")
        require(bool(ids), "zero participants: no completed attribution game")
        enumerate_coalitions(ids, selected_limits)
        record(utilities, UtilitySet, "utilities")
        _revalidate(utilities)
        require(
            utilities.evidence.request == expected_request,
            "wrong experiment, run, round, scope, registry, policy, or evidence",
        )
        enumerate_coalitions(ids, utilities.limits)
        require(
            selected_limits.max_participants <= utilities.limits.max_participants
            and selected_limits.max_coalitions <= utilities.limits.max_coalitions,
            "attribution limits cannot expand approved evaluation limits",
        )
        require(
            utility_set_sha256(utilities) == expected_utility_sha256,
            "utility game or provenance differs from trusted hash",
        )
        values = {frozenset(score.members): score.utility for score in utilities.scores}
        require(
            values[frozenset()] == Fraction(),
            "baseline-relative empty utility must be zero",
        )
        decisions = {
            p.participant_id: p
            for p in check_participation(
                expected_request.registry,
                expected_request.round_id,
                utilities.evidence.participation,
            )
        }
        n = len(ids)
        # k! (N-k-1)! / N! = 1 / (N * choose(N-1,k)).
        weights = tuple(Fraction(1, n * comb(n - 1, k)) for k in range(n))
        contributions = []
        for participant in ids:
            signed = sum(
                (
                    weights[len(group)] * (values[group | {participant}] - utility)
                    for group, utility in values.items()
                    if participant not in group
                ),
                Fraction(),
            )
            contributions.append(
                _contribution(participant, signed, decisions[participant])
            )
        total = sum((c.signed_value for c in contributions), Fraction())
        full = values[frozenset(ids)]
        require(total == full - values[frozenset()], "exact Shapley efficiency failed")
        return ShapleyResult(
            **common,
            status=AttributionStatus.COMPLETE,
            contributions=tuple(contributions),
            sum_signed=total,
            full_utility=full,
            efficiency_verified=True,
            source_utilities=utilities,
            hold_reason=None,
        )
    except (Exception, KeyboardInterrupt) as exc:
        return ShapleyResult(
            **common,
            status=AttributionStatus.HELD,
            contributions=(),
            sum_signed=None,
            full_utility=None,
            efficiency_verified=False,
            source_utilities=None,
            hold_reason=f"{type(exc).__name__}: {exc}",
        )
