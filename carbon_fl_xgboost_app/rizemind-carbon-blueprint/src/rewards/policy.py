"""Strict Version 1 policy loading. This module does not calculate rewards."""

from __future__ import annotations

import json
from dataclasses import dataclass, fields
from decimal import Decimal, InvalidOperation
from pathlib import Path

from .schema import (
    AGENCY_PARTITIONS,
    RewardValidationError,
    boolean,
    decimal_value,
    integer,
    record,
    require,
    text,
    validate_precision,
)


@dataclass(frozen=True, slots=True)
class RoundOnePolicy:
    method: str
    basic_fraction: Decimal
    use_shapley: bool
    use_contribution_gini: bool
    use_adaptive_split: bool
    require_successful_round: bool


@dataclass(frozen=True, slots=True)
class AdaptivePolicy:
    starts_at_round: int
    contribution_metric: str
    classes: tuple[int, ...]
    zero_division: int
    utility: str
    shapley_method: str
    preserve_signed_contributions: bool
    bonus_score_rule: str
    gini_input: str
    gini_population: str
    normalized_gini: bool
    basic_min_fraction: Decimal
    basic_max_fraction: Decimal
    contribution_gini_weight: Decimal
    minimum_contribution_threshold: Decimal | None
    require_all_coalitions: bool
    verify_all_agency_predictions: bool
    missing_evidence_action: str


@dataclass(frozen=True, slots=True)
class ParticipationPolicy:
    basic_for_zero_contribution: bool
    basic_for_negative_contribution: bool
    bonus_requires_positive_contribution: bool
    rejected_or_ineligible_reward: str
    record_zero_negative_history: bool
    automatic_penalties: bool
    automatic_bans: bool
    consecutive_warning_threshold: int | None


@dataclass(frozen=True, slots=True)
class FallbackPolicy:
    no_positive_basic_fraction: Decimal
    no_positive_retained_fraction: Decimal
    no_positive_bonus_fraction: Decimal
    contribution_gini_status: str
    no_eligible_action: str
    missing_evidence_action: str
    applies_from_round: int


@dataclass(frozen=True, slots=True)
class AccountingPolicy:
    round_allocation_status: str
    accumulation_source: str
    duplicate_round_action: str
    rounding_method: str
    tie_break_rule: str
    tie_order_saved_before_results: bool
    transfers_per_round: bool
    settlement_requires_run_success: bool
    settlement_requires_all_round_rewards: bool
    settlement_requires_explicit_approval: bool
    verified_v7_early_stop_is_success: bool
    failed_run_action: str
    merge_failed_run_rewards: bool
    retained_budget_auto_carry_forward: bool


@dataclass(frozen=True, slots=True)
class OperationalSettings:
    blockchain_execution: bool
    real_settlement_authority: str | None
    wallet_ownership_verification: str | None
    blockchain_network: str | None
    token_identifier: str | None
    token_precision: int | None
    virtual_unit_conversion: str | None
    entitlement_run_authorization: str | None
    transaction_signing: bool
    transaction_submission: bool


@dataclass(frozen=True, slots=True)
class RewardPolicy:
    schema_version: str
    policy_version: str
    precision: Decimal
    registered_agencies: tuple[str, ...]
    round1: RoundOnePolicy
    adaptive: AdaptivePolicy
    participation: ParticipationPolicy
    fallback: FallbackPolicy
    accounting: AccountingPolicy
    operations: OperationalSettings

    def __post_init__(self) -> None:
        validate_policy(self)


def _expect(section: object, **expected: object) -> None:
    for name, value in expected.items():
        actual = getattr(section, name)
        require(
            type(actual) is type(value) and actual == value,
            f"{type(section).__name__}.{name} conflicts with the agreed Version 1 rule",
        )


def validate_policy(policy: RewardPolicy) -> None:
    """Reject missing, mutable, mistyped, or conflicting Version 1 settings."""
    record(policy, RewardPolicy, "policy")
    _expect(policy, schema_version="1.0", policy_version="adaptive_v1")
    text(policy.policy_version, "policy_version")
    validate_precision(policy.precision)
    _expect(policy, registered_agencies=tuple(a for a, _ in AGENCY_PARTITIONS))
    for section, kind in (
        (policy.round1, RoundOnePolicy),
        (policy.adaptive, AdaptivePolicy),
        (policy.participation, ParticipationPolicy),
        (policy.fallback, FallbackPolicy),
        (policy.accounting, AccountingPolicy),
        (policy.operations, OperationalSettings),
    ):
        record(section, kind, kind.__name__)
    _expect(
        policy.round1,
        method="equal_basic",
        basic_fraction=Decimal("1.00"),
        use_shapley=False,
        use_contribution_gini=False,
        use_adaptive_split=False,
        require_successful_round=True,
    )
    _expect(
        policy.adaptive,
        starts_at_round=2,
        contribution_metric="macro_f1",
        classes=(0, 1, 2),
        zero_division=0,
        utility="coalition_macro_f1_minus_starting_macro_f1",
        shapley_method="exact",
        preserve_signed_contributions=True,
        bonus_score_rule="positive_eligible_only",
        gini_input="nonnegative_bonus_scores",
        gini_population="basic_eligible_including_zeros",
        normalized_gini=True,
        basic_min_fraction=Decimal("0.20"),
        basic_max_fraction=Decimal("0.40"),
        contribution_gini_weight=Decimal("0.20"),
        minimum_contribution_threshold=None,
        require_all_coalitions=True,
        verify_all_agency_predictions=True,
        missing_evidence_action="hold",
    )
    require(
        all(type(c) is int for c in policy.adaptive.classes),
        "class IDs must be integers, not booleans",
    )
    _expect(
        policy.participation,
        basic_for_zero_contribution=True,
        basic_for_negative_contribution=True,
        bonus_requires_positive_contribution=True,
        rejected_or_ineligible_reward="none",
        record_zero_negative_history=True,
        automatic_penalties=False,
        automatic_bans=False,
    )
    warning = policy.participation.consecutive_warning_threshold
    if warning is not None:
        integer(warning, "consecutive_warning_threshold", 1)
    _expect(
        policy.fallback,
        no_positive_basic_fraction=Decimal("0.20"),
        no_positive_retained_fraction=Decimal("0.80"),
        no_positive_bonus_fraction=Decimal("0"),
        contribution_gini_status="unavailable",
        no_eligible_action="retain_full_budget",
        missing_evidence_action="hold",
        applies_from_round=2,
    )
    _expect(
        policy.accounting,
        round_allocation_status="finalized_unpaid",
        accumulation_source="sum_finalized_round_records",
        duplicate_round_action="reject_conflicts_reuse_identical",
        rounding_method="largest_remainder",
        tie_break_rule="predeclared_round_dependent_order",
        tie_order_saved_before_results=True,
        transfers_per_round=False,
        settlement_requires_run_success=True,
        settlement_requires_all_round_rewards=True,
        settlement_requires_explicit_approval=True,
        verified_v7_early_stop_is_success=True,
        failed_run_action="preserve_records_hold_totals",
        merge_failed_run_rewards=False,
        retained_budget_auto_carry_forward=False,
    )
    for item in fields(policy.operations):
        value = getattr(policy.operations, item.name)
        if item.name in (
            "blockchain_execution",
            "transaction_signing",
            "transaction_submission",
        ):
            boolean(value, item.name)
            require(not value, f"{item.name} must remain disabled in Version 1")
        else:
            require(
                value is None,
                f"{item.name} must remain explicitly unconfigured in Version 1",
            )
    # Decimal equality alone would accept a float or integer. Enforce the types too.
    for section in (policy.round1, policy.adaptive, policy.fallback):
        for item in fields(section):
            if "fraction" in item.name or item.name == "contribution_gini_weight":
                decimal_value(getattr(section, item.name), item.name)


def _decimal_string(value: object) -> Decimal:
    require(
        type(value) is str,
        "policy decimal values must be JSON strings, not floating-point numbers",
    )
    try:
        parsed = Decimal(value)
    except InvalidOperation as exc:
        raise RewardValidationError("invalid decimal setting") from exc
    decimal_value(parsed, "decimal setting")
    return parsed


def _tuple_array(value: object) -> tuple:
    require(type(value) is list, "policy arrays must be JSON lists")
    return tuple(value)


def _section(kind: type, data: object, converters: dict | None = None):
    require(type(data) is dict, f"{kind.__name__} must be a JSON object")
    require(all(type(key) is str for key in data), "policy field names must be strings")
    names = {item.name for item in fields(kind)}
    require(
        set(data) == names,
        f"{kind.__name__} requires exactly its declared fields; missing={sorted(names - set(data))}, unknown={sorted(set(data) - names)}",
    )
    values = dict(data)
    for name, converter in (converters or {}).items():
        values[name] = converter(values[name])
    return kind(**values)


def policy_from_dict(data: dict) -> RewardPolicy:
    """Load the complete JSON-shaped policy without supplying hidden defaults."""
    return _section(
        RewardPolicy,
        data,
        {
            "precision": _decimal_string,
            "registered_agencies": _tuple_array,
            "round1": lambda d: _section(
                RoundOnePolicy, d, {"basic_fraction": _decimal_string}
            ),
            "adaptive": lambda d: _section(
                AdaptivePolicy,
                d,
                {
                    "classes": _tuple_array,
                    "basic_min_fraction": _decimal_string,
                    "basic_max_fraction": _decimal_string,
                    "contribution_gini_weight": _decimal_string,
                    "minimum_contribution_threshold": lambda v: None
                    if v is None
                    else _decimal_string(v),
                },
            ),
            "participation": lambda d: _section(ParticipationPolicy, d),
            "fallback": lambda d: _section(
                FallbackPolicy,
                d,
                {
                    "no_positive_basic_fraction": _decimal_string,
                    "no_positive_retained_fraction": _decimal_string,
                    "no_positive_bonus_fraction": _decimal_string,
                },
            ),
            "accounting": lambda d: _section(AccountingPolicy, d),
            "operations": lambda d: _section(OperationalSettings, d),
        },
    )


def _unique_object(pairs: list[tuple[str, object]]) -> dict:
    result = {}
    for key, value in pairs:
        require(key not in result, f"duplicate JSON field: {key}")
        result[key] = value
    return result


def _reject_constant(value: str):
    raise RewardValidationError(f"nonfinite JSON constant is not allowed: {value}")


def load_policy(path: str | Path) -> RewardPolicy:
    """Read only the requested policy JSON; never load data, secrets, or models."""
    try:
        data = json.loads(
            Path(path).read_text(encoding="utf-8"),
            object_pairs_hook=_unique_object,
            parse_constant=_reject_constant,
        )
    except json.JSONDecodeError as exc:
        raise RewardValidationError("policy must be valid JSON") from exc
    return policy_from_dict(data)
