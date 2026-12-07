"""Versioned offline reallocation; no training, ledger or settlement authority.

Version 1 remains frozen. This policy uses 2/5 - normalized_gini/5 for
positive-payable rounds, with unchanged Round 1 and no-positive fallback.
"""

import json
from fractions import Fraction
from pathlib import Path

from .budget import canonical_hash
from .gini import contribution_gini
from .rounding import largest_remainder, tie_break_order
from .schema import integer, require, text

VERSION = "adaptive_inverse_gini_v2"
POLICY = {
    "schema_version": "offline_reward_policy_v2",
    "policy_version": VERSION,
    "precision": "0.01",
    "positive_basic_formula": "2/5-normalized_contribution_gini/5",
    "basic_min_fraction": "1/5",
    "basic_max_fraction": "2/5",
    "round1": "equal_basic_100_percent_no_attribution",
    "no_positive": "one_fifth_basic_four_fifths_retained_gini_unavailable",
    "no_basic_eligible": "retain_full_budget",
    "scores": "positive_signed_only_if_basic_and_bonus_eligible",
    "gini_population": "basic_eligible_including_zero_scores",
    "rounding": "largest_remainder_basic_first_bonus_rotation_v1",
    "scope": "offline_nonpayable_policy_reallocation",
    "payment_authority": False,
}
POLICY_SHA256 = canonical_hash(POLICY)


def load_policy_v2(path: Path) -> dict:
    document = json.loads(Path(path).read_bytes())
    require(
        canonical_hash(document) == POLICY_SHA256
        and canonical_hash(POLICY) == POLICY_SHA256,
        "modified or unsupported version-2 policy",
    )
    return document


def allocate_v2(
    *,
    round_id: int,
    budget_units: int,
    participant_ids: tuple[str, ...],
    signed: tuple[tuple[str, Fraction], ...] | None,
    basic_eligible: tuple[str, ...],
    bonus_eligible: tuple[str, ...],
    source_sha256: str,
    reference_tie_order: tuple[str, ...] | None = None,
) -> dict:
    """Pure exact accounting on verified saved contributions, not a payout.

    The caller must verify source/eligibility provenance before calling. This
    function does not issue a replacement training or budget authorization.
    """
    require(canonical_hash(POLICY) == POLICY_SHA256, "policy constant modified")
    integer(round_id, "round_id", 1)
    integer(budget_units, "budget_units")
    require(
        type(participant_ids) is tuple and bool(participant_ids), "missing registry"
    )
    require(len(set(participant_ids)) == len(participant_ids), "duplicate participant")
    for participant in participant_ids:
        text(participant, "participant ID")
    require(
        type(source_sha256) is str
        and len(source_sha256) == 64
        and all(c in "0123456789abcdef" for c in source_sha256),
        "invalid source hash",
    )
    for eligible in (basic_eligible, bonus_eligible):
        require(
            type(eligible) is tuple
            and len(set(eligible)) == len(eligible)
            and set(eligible) <= set(participant_ids),
            "invalid eligibility",
        )
    require(
        set(bonus_eligible) <= set(basic_eligible), "bonus requires basic eligibility"
    )
    if round_id == 1:
        require(signed is None, "Round 1 must not fabricate Shapley")
        values = {}
    else:
        require(type(signed) is tuple, "exact saved signed contributions required")
        require(
            all(type(p) is tuple and len(p) == 2 for p in signed),
            "invalid signed entries",
        )
        values = dict(signed)
        require(
            len(values) == len(signed)
            and set(values) == set(participant_ids)
            and all(type(v) is Fraction for v in values.values()),
            "missing, duplicate or inexact signed contribution",
        )
    order = tie_break_order(participant_ids, round_id, reference_tie_order)
    eligible = tuple(p for p in order if p in basic_eligible)
    scores = (
        {
            p: max(values[p], Fraction()) if p in bonus_eligible else Fraction()
            for p in eligible
        }
        if round_id > 1
        else dict.fromkeys(eligible, Fraction())
    )
    gini = contribution_gini(tuple(scores.items())) if round_id > 1 else None
    if not eligible:
        method, alpha = "no_eligible", None
        weights = {"retained": Fraction(1)}
    elif round_id == 1:
        method, alpha = "round1_equal", Fraction(1)
        weights = {"basic": Fraction(1)}
    elif not sum(scores.values()):
        method, alpha = "no_positive_fallback", Fraction(1, 5)
        weights = {"basic": alpha, "retained": 1 - alpha}
    else:
        method = "inverse_gini_adaptive"
        alpha = Fraction(2, 5) - gini.normalized / 5
        require(Fraction(1, 5) <= alpha <= Fraction(2, 5), "invalid basic fraction")
        weights = {"basic": alpha, "bonus": 1 - alpha}
    pools = dict(largest_remainder(budget_units, weights, tuple(weights)))
    basic_pool, bonus_pool, retained = (
        pools.get(p, 0) for p in ("basic", "bonus", "retained")
    )
    basic = (
        dict(largest_remainder(basic_pool, dict.fromkeys(eligible, 1), eligible))
        if eligible
        else {}
    )
    offset = basic_pool % len(eligible) if eligible else 0
    bonus_order = eligible[offset:] + eligible[:offset]
    bonus = (
        dict(largest_remainder(bonus_pool, scores, bonus_order))
        if sum(scores.values())
        else {}
    )
    payments = [
        dict(
            participant_id=p,
            signed_exact=str(values[p]) if round_id > 1 else None,
            bonus_score_exact=str(scores.get(p, Fraction())) if round_id > 1 else None,
            basic_eligible=p in basic_eligible,
            bonus_eligible=round_id > 1 and p in bonus_eligible and values[p] > 0,
            basic_units=basic.get(p, 0),
            bonus_units=bonus.get(p, 0),
            total_units=basic.get(p, 0) + bonus.get(p, 0),
        )
        for p in participant_ids
    ]
    require(
        sum(p["total_units"] for p in payments) + retained == budget_units,
        "budget mismatch",
    )
    result = dict(
        schema_version="offline_reallocation_v2",
        policy_version=VERSION,
        policy_sha256=POLICY_SHA256,
        round_id=round_id,
        budget_units=budget_units,
        method=method,
        source_sha256=source_sha256,
        basic_fraction_exact=str(alpha) if alpha is not None else None,
        contribution_gini_exact=str(gini.standard)
        if gini and gini.standard is not None
        else None,
        normalized_contribution_gini_exact=str(gini.normalized)
        if gini and gini.normalized is not None
        else None,
        basic_pool_units=basic_pool,
        bonus_pool_units=bonus_pool,
        retained_units=retained,
        tie_order=list(order),
        bonus_order=list(bonus_order),
        payments=payments,
        precision="0.01",
        nonpayable=True,
        settlement_authority=False,
    )
    return dict(payload=result, canonical_sha256=canonical_hash(result))
