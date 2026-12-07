"""Offline unpaid allocation: legacy Round 1 and general adaptive mathematics."""

import hashlib
import json
from dataclasses import dataclass, replace
from fractions import Fraction
from pathlib import Path

from .evidence import (
    digest,
    document,
    json_bytes,
    read_json,
    read_reference,
    validate_round_evidence,
)
from .framework import RoundRequest
from .gini import ContributionGini, contribution_gini
from .policy import RewardPolicy, load_policy, validate_policy
from .rounding import largest_remainder, tie_break_order
from .schema import (
    AGENCY_PARTITIONS,
    AgencyAllocation,
    AgencyRegistry,
    AllocationMethod,
    ArtifactReference,
    RewardValidationError,
    RoundRewardAllocation,
    RoundRewardStatus,
    RunIdentity,
    integer,
    record,
    require,
    text,
)
from .shapley import AttributionStatus, ShapleyResult, _document, _revalidate


def allocate_round1(
    *,
    evidence_root: Path,
    identity: RunIdentity,
    registry: AgencyRegistry,
    budget_units: int,
    expected_run_manifest_sha256: str,
    expected_round_manifest_sha256: str,
    round_id: int = 1,
    policy: RewardPolicy | None = None,
    reference_tie_order: tuple[str, ...] | None = None,
    eligibility_exclusions: tuple[tuple[str, str], ...] = (),
    validation_matrix=None,
    bundle_root: Path | None = None,
) -> RoundRewardAllocation:
    """Verify pinned evidence, then return finalized-unpaid or held amounts.

    Exclusions are explicit controller decisions for this calculation, with
    reasons saved in the result. They can only remove eligibility. They are not
    authentication, signed approvals, or modifications to training acceptance.
    Manifest pins must come from the trusted evidence-producing controller.
    """
    record(identity, RunIdentity, "identity")
    from .budget import required_pin
    from .prospective import required_prospective_pin

    require(
        required_pin(identity) is None and required_prospective_pin(identity) is None,
        "this run requires the versioned budget-bound Round 1 allocator",
    )
    record(registry, AgencyRegistry, "registry")
    integer(round_id, "round_id", 1)
    require(round_id == 1, "this allocator only supports Round 1")
    integer(budget_units, "budget_units")
    policy = (
        load_policy(
            Path(__file__).resolve().parents[2] / "reward_configs/adaptive_v1.json"
        )
        if policy is None
        else policy
    )
    validate_policy(policy)
    require(identity.policy_version == policy.policy_version, "wrong policy version")
    order = tie_break_order(
        tuple(a for a, _ in AGENCY_PARTITIONS), round_id, reference_tie_order
    )
    require(
        type(eligibility_exclusions) is tuple, "exclusions must be an immutable tuple"
    )
    excluded = {}
    for item in eligibility_exclusions:
        require(type(item) is tuple and len(item) == 2, "invalid exclusion record")
        agency, reason = item
        require(
            agency in order and agency not in excluded, "unknown or duplicate exclusion"
        )
        text(reason, "exclusion reason")
        excluded[agency] = reason
    exclusions = tuple(sorted(excluded.items()))
    run_ref = ArtifactReference("run_manifest.json", expected_run_manifest_sha256)
    round_ref = ArtifactReference(
        "rounds/round_000001/manifest.json", expected_round_manifest_sha256
    )
    key = {
        "identity": document(identity),
        "round_id": 1,
        "budget_units": budget_units,
        "run_reference": document(run_ref),
        "evidence_reference": document(round_ref),
        "policy": document(policy),
        "tie_break_order": order,
        "exclusions": exclusions,
    }
    allocation_id = "round1_" + digest(json_bytes(key))
    common = dict(
        identity=identity,
        allocation_id=allocation_id,
        round_id=1,
        evidence_snapshot_id="round_000001",
        evidence_reference=round_ref,
        method=AllocationMethod.ROUND1_EQUAL,
        budget_units=budget_units,
        contribution_gini=None,
        basic_fraction=None,
        tie_break_order=order,
        precision=policy.precision,
        eligibility_exclusions=exclusions,
    )
    try:
        evidence = validate_round_evidence(
            evidence_root,
            1,
            identity=identity,
            expected_run_manifest_sha256=run_ref.sha256,
            expected_round_manifest_sha256=round_ref.sha256,
            validation_matrix=validation_matrix,
            bundle_root=bundle_root,
        )
        header = read_json(read_reference(Path(evidence_root), run_ref))
        saved_registry = read_json(
            read_reference(
                Path(evidence_root),
                ArtifactReference(**header["references"]["registry.json"]),
            )
        )
        require(
            saved_registry == document(registry),
            "registry differs from pinned evidence",
        )
        configuration = read_json(
            read_reference(
                Path(evidence_root),
                ArtifactReference(**header["references"]["configuration.json"]),
            )
        )
        require(
            configuration["reward_policy"] == document(policy),
            "policy differs from pinned evidence",
        )
    except (RewardValidationError, OSError, KeyError, TypeError) as exc:
        return RoundRewardAllocation(
            **common,
            status=RoundRewardStatus.HELD,
            retained_units=None,
            allocations=(),
            hold_reason=f"Round 1 evidence verification failed: {exc}",
            outcome_reason="evidence_unverified",
        )
    participants = tuple(
        replace(
            p,
            basic_eligible=False,
            bonus_eligible=False,
            reason="Controller reward exclusion: " + excluded[p.agency_id],
        )
        if p.agency_id in excluded
        else p
        for p in evidence.participation
    )
    eligible = tuple(
        a
        for a in order
        if any(p.agency_id == a and p.basic_eligible for p in participants)
    )
    paid = (
        dict(largest_remainder(budget_units, {a: 1 for a in eligible}, eligible))
        if eligible
        else {}
    )
    return RoundRewardAllocation(
        **common,
        status=RoundRewardStatus.FINALIZED_UNPAID,
        retained_units=0 if eligible else budget_units,
        allocations=tuple(
            AgencyAllocation(p, paid.get(p.agency_id, 0), 0, None) for p in participants
        ),
        hold_reason=None,
        round_completed=True,
        required_evidence_complete=True,
        outcome_reason="zero_budget"
        if budget_units == 0
        else "equal_basic_payments"
        if eligible
        else "no_eligible_agencies",
    )


def shapley_result_sha256(attribution: ShapleyResult) -> str:
    """Pin the trusted Step 7 result, including its exact source provenance."""
    record(attribution, ShapleyResult, "attribution")
    return hashlib.sha256(
        json.dumps(
            attribution.to_dict(),
            sort_keys=True,
            separators=(",", ":"),
            allow_nan=False,
        ).encode()
    ).hexdigest()


@dataclass(frozen=True, slots=True)
class ParticipantPayment:
    participant_id: str
    signed_value: Fraction
    basic_eligible: bool
    bonus_eligible: bool
    bonus_score: Fraction
    bonus_share: Fraction
    basic_units: int
    bonus_units: int

    @property
    def total_units(self) -> int:
        return self.basic_units + self.bonus_units

    def __post_init__(self):
        text(self.participant_id, "participant_id")
        for value in (self.signed_value, self.bonus_score, self.bonus_share):
            require(type(value) is Fraction, "payment scores and shares must be exact")
        require(
            type(self.basic_eligible) is bool and type(self.bonus_eligible) is bool,
            "unresolved payment eligibility",
        )
        integer(self.basic_units, "basic_units")
        integer(self.bonus_units, "bonus_units")
        require(
            self.bonus_score >= 0
            and 0 <= self.bonus_share <= 1
            and (self.basic_eligible or self.total_units == 0)
            and (
                self.bonus_eligible
                or (
                    self.bonus_units == 0
                    and self.bonus_score == 0
                    and self.bonus_share == 0
                )
            ),
            "ineligible payment",
        )
        require(
            not self.bonus_eligible or (self.basic_eligible and self.signed_value > 0),
            "invalid resolved bonus eligibility",
        )
        require(
            self.bonus_score
            == (
                max(self.signed_value, Fraction())
                if self.bonus_eligible
                else Fraction()
            ),
            "payable score disagrees with signed attribution",
        )


def _adaptive_plan(attribution, budget_units, order):
    contributions = {c.participant_id: c for c in attribution.contributions}
    eligible = tuple(p for p in order if contributions[p].basic_eligible)
    gini = contribution_gini(tuple((p, contributions[p].bonus_score) for p in eligible))
    policy = attribution.request.policy
    total = sum((contributions[p].bonus_score for p in eligible), Fraction())
    if not eligible:
        method, reason, alpha = "no_eligible", "no_basic_eligible_participants", None
        exact_basic, exact_bonus, exact_retained = (
            Fraction(),
            Fraction(),
            Fraction(budget_units),
        )
        pools = {"basic": 0, "bonus": 0, "retained": budget_units}
        pool_order = ("basic", "retained")
    elif not total:
        method, alpha = "no_positive_fallback", policy.no_positive_basic
        reason = (
            "no_positive_signed_contributions"
            if not any(c.signed_value > 0 for c in attribution.contributions)
            else "no_positive_payable_contributions"
        )
        exact_basic, exact_bonus, exact_retained = (
            budget_units * alpha,
            Fraction(),
            budget_units * policy.no_positive_retained,
        )
        pool_order = ("basic", "retained")
        pools = dict(
            largest_remainder(
                budget_units,
                {"basic": alpha, "retained": policy.no_positive_retained},
                pool_order,
            )
        )
        pools["bonus"] = 0
    else:
        method, reason = "adaptive", "positive_payable_contributions"
        alpha = policy.basic_min + policy.gini_weight * gini.normalized
        require(
            policy.basic_min <= alpha <= policy.basic_max,
            "basic fraction outside policy bounds",
        )
        exact_basic, exact_bonus, exact_retained = (
            budget_units * alpha,
            budget_units * (1 - alpha),
            Fraction(),
        )
        pool_order = ("basic", "bonus")
        pools = dict(
            largest_remainder(
                budget_units, {"basic": alpha, "bonus": 1 - alpha}, pool_order
            )
        )
        pools["retained"] = 0
    basic = (
        dict(largest_remainder(pools["basic"], dict.fromkeys(eligible, 1), eligible))
        if eligible
        else {}
    )
    # Spread exact bonus ties beyond recipients of extra equal-basic units.
    offset = pools["basic"] % len(eligible) if eligible else 0
    bonus_order = eligible[offset:] + eligible[:offset]
    bonus = (
        dict(
            largest_remainder(
                pools["bonus"],
                {p: contributions[p].bonus_score for p in bonus_order},
                bonus_order,
            )
        )
        if total
        else {}
    )
    payments = tuple(
        ParticipantPayment(
            c.participant_id,
            c.signed_value,
            c.basic_eligible,
            c.bonus_eligible,
            c.bonus_score,
            c.bonus_score / total if total and c.basic_eligible else Fraction(),
            basic.get(c.participant_id, 0),
            bonus.get(c.participant_id, 0),
        )
        for c in attribution.contributions
    )
    return dict(
        gini=gini,
        basic_fraction=alpha,
        exact_basic_units=exact_basic,
        exact_bonus_units=exact_bonus,
        exact_retained_units=exact_retained,
        basic_pool_units=pools["basic"],
        bonus_pool_units=pools["bonus"],
        retained_units=pools["retained"],
        basic_order=eligible,
        bonus_order=bonus_order,
        pool_order=pool_order,
        payments=payments,
        method=method,
        reason=reason,
    )


@dataclass(frozen=True, slots=True)
class AdaptiveAllocation:
    request: RoundRequest
    attribution_sha256: str
    allocation_id: str
    budget_units: int
    tie_order: tuple[str, ...]
    status: str
    source_attribution: ShapleyResult | None
    gini: ContributionGini | None
    basic_fraction: Fraction | None
    exact_basic_units: Fraction | None
    exact_bonus_units: Fraction | None
    exact_retained_units: Fraction | None
    basic_pool_units: int | None
    bonus_pool_units: int | None
    retained_units: int | None
    basic_order: tuple[str, ...]
    bonus_order: tuple[str, ...]
    pool_order: tuple[str, ...]
    payments: tuple[ParticipantPayment, ...]
    method: str
    reason: str
    reconciled: bool
    transfer_status: str = "not_submitted"
    rounding_method: str = (
        "largest_remainder; basic-first pool ties; rotated bonus ties"
    )
    schema_version: str = "adaptive_allocation_v1"

    def __post_init__(self):
        record(self.request, RoundRequest, "request")
        integer(self.budget_units, "budget_units")
        from .budget import verify_request_budget

        verify_request_budget(self.request, self.budget_units)
        ArtifactReference("shapley.json", self.attribution_sha256)
        ArtifactReference("allocation.json", self.allocation_id)
        require(
            self.tie_order
            == tie_break_order(
                self.request.registry.ids, self.request.round_id, self.tie_order
            ),
            "invalid tie order",
        )
        require(
            type(self.payments) is tuple
            and type(self.reconciled) is bool
            and self.transfer_status == "not_submitted"
            and self.schema_version == "adaptive_allocation_v1"
            and self.rounding_method
            == "largest_remainder; basic-first pool ties; rotated bonus ties",
            "unsupported allocation metadata",
        )
        text(self.reason, "reason")
        if self.status == "held":
            require(
                self.source_attribution is None
                and self.gini is None
                and not self.payments
                and not self.reconciled
                and all(
                    v is None
                    for v in (
                        self.basic_fraction,
                        self.exact_basic_units,
                        self.exact_bonus_units,
                        self.exact_retained_units,
                        self.basic_pool_units,
                        self.bonus_pool_units,
                        self.retained_units,
                    )
                )
                and not self.basic_order
                and not self.bonus_order
                and not self.pool_order,
                "held allocation cannot contain finalized amounts",
            )
            return
        require(
            self.status == "finalized_unpaid"
            and self.request.round_id >= 2
            and self.reconciled,
            "invalid finalized allocation",
        )
        record(self.source_attribution, ShapleyResult, "source_attribution")
        self.source_attribution.__post_init__()
        record(self.gini, ContributionGini, "gini")
        self.gini.__post_init__()
        require(
            self.basic_fraction is None or type(self.basic_fraction) is Fraction,
            "basic fraction must be exact or not applicable",
        )
        require(
            all(
                type(value) is Fraction
                for value in (
                    self.exact_basic_units,
                    self.exact_bonus_units,
                    self.exact_retained_units,
                )
            ),
            "exact pools require Fraction values",
        )
        for value in (
            self.basic_pool_units,
            self.bonus_pool_units,
            self.retained_units,
        ):
            integer(value, "finalized pool units")
        require(
            self.source_attribution.status is AttributionStatus.COMPLETE
            and self.source_attribution.request == self.request
            and shapley_result_sha256(self.source_attribution)
            == self.attribution_sha256,
            "wrong attribution binding",
        )
        require(
            self.source_attribution.limits.max_participants
            <= self.source_attribution.source_utilities.limits.max_participants
            and self.source_attribution.limits.max_coalitions
            <= self.source_attribution.source_utilities.limits.max_coalitions,
            "attribution resource limits exceed approved evaluation limits",
        )
        expected = _adaptive_plan(
            self.source_attribution, self.budget_units, self.tie_order
        )
        require(
            all(getattr(self, k) == v for k, v in expected.items()),
            "allocation differs from declared policy and exact rounding",
        )
        require(
            sum(p.total_units for p in self.payments) + self.retained_units
            == self.budget_units,
            "budget reconciliation failed",
        )

    @property
    def precision(self):
        return self.request.policy.precision

    def to_dict(self) -> dict:
        return _document(self)


def allocate_adaptive(
    attribution: ShapleyResult,
    *,
    expected_request: RoundRequest,
    expected_attribution_sha256: str,
    budget_units: int,
    reference_tie_order: tuple[str, ...] | None = None,
) -> AdaptiveAllocation:
    """Pure adaptive allocation. Only complete, pinned Step 7 results settle.

    No Shapley values are recomputed. Pending eligibility, held attribution or
    changed provenance holds amounts; undefined Gini is never replaced by zero.
    """
    record(expected_request, RoundRequest, "expected_request")
    _revalidate(expected_request)
    integer(budget_units, "budget_units")
    from .budget import verify_request_budget

    verify_request_budget(expected_request, budget_units)
    ArtifactReference("shapley.json", expected_attribution_sha256)
    order = tie_break_order(
        expected_request.registry.ids, expected_request.round_id, reference_tie_order
    )
    key = dict(
        request=_document(expected_request),
        attribution_sha256=expected_attribution_sha256,
        budget_units=budget_units,
        tie_order=order,
        rounding_version="pool_basic_first_bonus_rotation_v1",
    )
    identifier = hashlib.sha256(
        json.dumps(key, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()
    ).hexdigest()
    common = dict(
        request=expected_request,
        attribution_sha256=expected_attribution_sha256,
        allocation_id=identifier,
        budget_units=budget_units,
        tie_order=order,
    )
    try:
        require(
            expected_request.round_id >= 2,
            "Round 1 adaptive allocation is not applicable",
        )
        record(attribution, ShapleyResult, "attribution")
        _revalidate(attribution)
        require(
            attribution.status is AttributionStatus.COMPLETE
            and attribution.efficiency_verified,
            "Shapley result incomplete or held",
        )
        require(
            attribution.request == expected_request,
            "wrong experiment, run, round, scope, registry or policy",
        )
        require(
            shapley_result_sha256(attribution) == expected_attribution_sha256,
            "Shapley result differs from trusted hash",
        )
        from .framework import enumerate_coalitions

        enumerate_coalitions(attribution.participant_ids, attribution.limits)
        plan = _adaptive_plan(attribution, budget_units, order)
        return AdaptiveAllocation(
            **common,
            status="finalized_unpaid",
            source_attribution=attribution,
            reconciled=True,
            **plan,
        )
    except (Exception, KeyboardInterrupt) as exc:
        return AdaptiveAllocation(
            **common,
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
            reason=f"{type(exc).__name__}: {exc}",
            reconciled=False,
        )
