"""Read-only, provisional unpaid totals and exact contribution history.

The ledger remains the source of truth. No completion, settlement, training,
payment, mutable balance, or source-evidence file operation lives here.
"""

import hashlib
import json
from dataclasses import dataclass
from decimal import Decimal
from fractions import Fraction

from .allocation import AdaptiveAllocation
from .prospective import verification_scope
from .schema import (
    ArtifactReference,
    RunIdentity,
    integer,
    require,
    text,
    validate_precision,
)
from .shapley import _document
from .storage import MAX_UNITS, RewardLedger


def _units(value):
    integer(value, "accumulated smallest units")
    require(value <= MAX_UNITS, "accumulated total exceeds signed 64-bit range")
    return value


def _sum(values):
    return _units(sum(values))


@dataclass(frozen=True, slots=True)
class WarningThresholds:
    """Reporting choices only. None means no warning cutoff was selected."""

    negative_rounds: int | None = None
    zero_rounds: int | None = None
    nonpositive_rounds: int | None = None

    def __post_init__(self):
        for value in (self.negative_rounds, self.zero_rounds, self.nonpositive_rounds):
            if value is not None:
                integer(value, "warning threshold", 1)


@dataclass(frozen=True, slots=True)
class ContributionEntry:
    round_id: int
    signed_value: Fraction
    sign: str
    basic_eligible: bool
    bonus_eligible: bool
    basic_received: bool
    bonus_received: bool
    attribution_sha256: str
    allocation_sha256: str
    evidence_reference: ArtifactReference

    def __post_init__(self):
        integer(self.round_id, "adaptive round", 2)
        require(type(self.signed_value) is Fraction, "history requires exact Fraction")
        require(self.sign == _sign(self.signed_value), "incorrect contribution sign")
        for flag in (
            self.basic_eligible,
            self.bonus_eligible,
            self.basic_received,
            self.bonus_received,
        ):
            require(type(flag) is bool, "invalid history flag")
        ArtifactReference("allocation.json", self.allocation_sha256)
        ArtifactReference("shapley.json", self.attribution_sha256)
        require(
            not self.basic_received or self.basic_eligible, "ineligible basic payment"
        )
        require(
            not self.bonus_received or self.bonus_eligible, "ineligible bonus payment"
        )


def _sign(value):
    return "positive" if value > 0 else "negative" if value < 0 else "zero"


@dataclass(frozen=True, slots=True)
class ContributionStreak:
    kind: str
    round_ids: tuple[int, ...]

    def __post_init__(self):
        require(self.kind in ("negative", "zero", "nonpositive"), "invalid streak kind")
        require(type(self.round_ids) is tuple and bool(self.round_ids), "empty streak")
        for r in self.round_ids:
            integer(r, "streak round", 2)
        require(
            all(b == a + 1 for a, b in zip(self.round_ids, self.round_ids[1:])),
            "streak spans an evidence gap",
        )


@dataclass(frozen=True, slots=True)
class HistoryWarning:
    streak: ContributionStreak
    threshold: int

    def __post_init__(self):
        integer(self.threshold, "warning threshold", 1)
        require(len(self.streak.round_ids) >= self.threshold, "warning below threshold")


@dataclass(frozen=True, slots=True)
class ContributionHistory:
    participant_id: str
    entries: tuple[ContributionEntry, ...]
    positive_count: int
    zero_count: int
    negative_count: int
    streaks: tuple[ContributionStreak, ...]
    current_negative_streak: int
    current_zero_streak: int
    current_nonpositive_streak: int
    longest_negative_streak: int
    longest_zero_streak: int
    most_recent_sign: str | None
    unknown_round_ids: tuple[int, ...]
    warnings_configured: bool
    warnings: tuple[HistoryWarning, ...]

    def __post_init__(self):
        text(self.participant_id, "participant_id")
        for value in (
            self.entries,
            self.streaks,
            self.unknown_round_ids,
            self.warnings,
        ):
            require(type(value) is tuple, "history collections must be immutable")
        require(
            all(type(e) is ContributionEntry for e in self.entries),
            "invalid history entry",
        )
        rounds = tuple(e.round_id for e in self.entries)
        require(
            rounds == tuple(sorted(set(rounds))),
            "duplicate or unordered history rounds",
        )
        require(
            (self.positive_count, self.zero_count, self.negative_count)
            == tuple(
                sum(e.sign == sign for e in self.entries)
                for sign in ("positive", "zero", "negative")
            ),
            "history count mismatch",
        )
        require(
            self.most_recent_sign == (self.entries[-1].sign if self.entries else None),
            "most recent history sign mismatch",
        )
        require(
            self.unknown_round_ids == tuple(sorted(set(self.unknown_round_ids)))
            and not set(rounds).intersection(self.unknown_round_ids),
            "invalid unknown history rounds",
        )
        for r in self.unknown_round_ids:
            integer(r, "unknown adaptive round", 2)
        entries = {e.round_id: e for e in self.entries}
        for streak in self.streaks:
            require(type(streak) is ContributionStreak, "invalid streak")
            require(
                all(
                    r in entries
                    and (
                        entries[r].signed_value <= 0
                        if streak.kind == "nonpositive"
                        else entries[r].sign == streak.kind
                    )
                    for r in streak.round_ids
                ),
                "streak does not match signed history",
            )
        for value in (
            self.current_negative_streak,
            self.current_zero_streak,
            self.current_nonpositive_streak,
            self.longest_negative_streak,
            self.longest_zero_streak,
        ):
            integer(value, "streak length")
        require(
            type(self.warnings_configured) is bool
            and (self.warnings_configured or not self.warnings),
            "warning without configured threshold",
        )
        require(
            all(
                type(w) is HistoryWarning and w.streak in self.streaks
                for w in self.warnings
            ),
            "invalid history warning",
        )


@dataclass(frozen=True, slots=True)
class ParticipantAccumulation:
    participant_id: str
    basic_units: int
    bonus_units: int
    total_units: int
    finalized_round_count: int
    source_allocations: tuple[tuple[int, str], ...]
    history: ContributionHistory

    def __post_init__(self):
        text(self.participant_id, "participant_id")
        require(type(self.source_allocations) is tuple, "sources must be immutable")
        integer(self.finalized_round_count, "finalized_round_count")
        for value in (self.basic_units, self.bonus_units, self.total_units):
            _units(value)
        require(
            self.total_units == self.basic_units + self.bonus_units,
            "participant total mismatch",
        )
        require(
            self.finalized_round_count == len(self.source_allocations),
            "incorrect source round count",
        )
        require(
            self.history.participant_id == self.participant_id,
            "wrong history participant",
        )


@dataclass(frozen=True, slots=True)
class AccumulationResult:
    identity: RunIdentity
    policy_sha256: str
    registry_sha256: str
    registry_version: str
    precision: Decimal
    run_reference: ArtifactReference
    adapter_id: str
    source_allocations: tuple[tuple[int, str], ...]
    included_round_ids: tuple[int, ...]
    held_rounds: tuple[tuple[int, tuple[str, ...]], ...]
    missing_round_ids: tuple[int, ...]
    through_round: int
    participants: tuple[ParticipantAccumulation, ...]
    total_basic_units: int
    total_bonus_units: int
    total_allocated_units: int
    total_retained_units: int
    total_budget_units: int
    warning_thresholds: WarningThresholds
    coverage: str
    status: str = "provisional"
    reconciled: bool = True
    payable: bool = False
    settlement_ready: bool = False
    schema_version: str = "accumulation_v1"

    def __post_init__(self):
        self.identity.__post_init__()
        validate_precision(self.precision)
        ArtifactReference("policy.json", self.policy_sha256)
        ArtifactReference("registry.json", self.registry_sha256)
        for value in (
            self.source_allocations,
            self.included_round_ids,
            self.held_rounds,
            self.missing_round_ids,
            self.participants,
        ):
            require(type(value) is tuple, "accumulation collections must be immutable")
        integer(self.through_round, "through_round")
        require(
            type(self.warning_thresholds) is WarningThresholds, "invalid thresholds"
        )
        text(self.registry_version, "registry_version")
        text(self.adapter_id, "adapter_id")
        require(
            self.status == "provisional"
            and self.payable is False
            and self.settlement_ready is False
            and self.reconciled is True
            and self.schema_version == "accumulation_v1",
            "accumulation cannot approve settlement",
        )
        ids = tuple(p.participant_id for p in self.participants)
        require(ids == tuple(sorted(set(ids))), "duplicate or unordered participants")
        rounds = self.included_round_ids
        held = tuple(r for r, _ in self.held_rounds)
        missing = self.missing_round_ids
        require(
            held == tuple(sorted(set(held)))
            and missing == tuple(sorted(set(missing)))
            and not set(held).intersection(rounds)
            and not set(missing).intersection(set(rounds) | set(held))
            and set(rounds) | set(held) | set(missing)
            == set(range(1, self.through_round + 1)),
            "invalid observation coverage",
        )
        expected_coverage = (
            "no_finalized_rounds"
            if not rounds
            else "gaps"
            if held or missing
            else "observed_rounds_contiguous"
        )
        require(self.coverage == expected_coverage, "incorrect provisional coverage")
        require(
            rounds == tuple(sorted(set(rounds)))
            and rounds == tuple(r for r, _ in self.source_allocations),
            "duplicate or inconsistent source rounds",
        )
        for r, digest in self.source_allocations:
            integer(r, "source round", 1)
            ArtifactReference("allocation.json", digest)
        require(
            all(
                p.source_allocations == self.source_allocations
                for p in self.participants
            ),
            "participant sources mismatch",
        )
        for value in (
            self.total_basic_units,
            self.total_bonus_units,
            self.total_allocated_units,
            self.total_retained_units,
            self.total_budget_units,
        ):
            _units(value)
        require(
            self.total_basic_units == _sum(p.basic_units for p in self.participants)
            and self.total_bonus_units == _sum(p.bonus_units for p in self.participants)
            and self.total_allocated_units
            == _sum(p.total_units for p in self.participants)
            and self.total_allocated_units
            == self.total_basic_units + self.total_bonus_units
            and self.total_budget_units
            == self.total_allocated_units + self.total_retained_units,
            "accumulated budget reconciliation failed",
        )

    @property
    def scope(self):
        return self.identity.scope

    def to_dict(self):
        """Existing exact reporting convention: Fraction numerator/denominator."""
        return _document(self)

    @property
    def content_sha256(self):
        raw = json.dumps(
            self.to_dict(), sort_keys=True, separators=(",", ":"), allow_nan=False
        )
        return hashlib.sha256(raw.encode("utf-8")).hexdigest()


def _history(participant_id, entries, horizon, thresholds):
    entries = tuple(entries)
    rounds = tuple(e.round_id for e in entries)
    round_set = set(rounds)
    require(rounds == tuple(sorted(set(rounds))), "duplicate contribution round")
    streaks = []
    for kind in ("negative", "zero", "nonpositive"):
        current = []
        for entry in entries:
            matches = (
                entry.sign == kind if kind != "nonpositive" else entry.signed_value <= 0
            )
            if current and (not matches or entry.round_id != current[-1] + 1):
                streaks.append(ContributionStreak(kind, tuple(current)))
                current = []
            if matches:
                current.append(entry.round_id)
        if current:
            streaks.append(ContributionStreak(kind, tuple(current)))
    streaks = tuple(streaks)

    def current_length(kind):
        return max(
            (
                len(s.round_ids)
                for s in streaks
                if s.kind == kind and s.round_ids[-1] == horizon
            ),
            default=0,
        )

    def longest(kind):
        return max((len(s.round_ids) for s in streaks if s.kind == kind), default=0)

    configured = {
        "negative": thresholds.negative_rounds,
        "zero": thresholds.zero_rounds,
        "nonpositive": thresholds.nonpositive_rounds,
    }
    warnings = tuple(
        HistoryWarning(s, configured[s.kind])
        for s in streaks
        if configured[s.kind] is not None and len(s.round_ids) >= configured[s.kind]
    )
    return ContributionHistory(
        participant_id,
        entries,
        sum(e.sign == "positive" for e in entries),
        sum(e.sign == "zero" for e in entries),
        sum(e.sign == "negative" for e in entries),
        streaks,
        current_length("negative"),
        current_length("zero"),
        current_length("nonpositive"),
        longest("negative"),
        longest("zero"),
        entries[-1].sign if entries else None,
        tuple(r for r in range(2, horizon + 1) if r not in round_set),
        any(v is not None for v in configured.values()),
        warnings,
    )


@verification_scope()
def accumulate_unpaid(
    ledger: RewardLedger,
    identity: RunIdentity,
    *,
    through_round: int | None = None,
    include_comparison: bool = False,
    warning_thresholds: WarningThresholds = WarningThresholds(),
) -> AccumulationResult:
    """Derive all finalized amounts without any write or completion inference.

    through_round is an observation horizon, not a planned budget or proof of
    completion. It cannot hide later known rounds. Without it, only internal
    gaps and known holds can be reported; unknown future rounds stay unknown.
    """
    require(
        type(warning_thresholds) is WarningThresholds, "invalid warning configuration"
    )
    warning_thresholds.__post_init__()
    snapshot = ledger.read_run_snapshot(identity, include_comparison=include_comparison)
    return _accumulate_snapshot(
        snapshot, through_round=through_round, warning_thresholds=warning_thresholds
    )


def _accumulate_snapshot(
    snapshot, *, through_round=None, warning_thresholds=WarningThresholds()
):
    """Internal reuse of an already verified, consistent ledger read."""
    identity = snapshot.identity
    require(
        type(warning_thresholds) is WarningThresholds, "invalid warning configuration"
    )
    warning_thresholds.__post_init__()
    allocations = snapshot.allocations
    sources = tuple((a.request.round_id, a.content_hash) for a in allocations)
    rounds = tuple(r for r, _ in sources)
    round_set = set(rounds)
    require(rounds == tuple(sorted(set(rounds))), "duplicate finalized round")
    known = rounds + tuple(r for r, _ in snapshot.held_rounds)
    observed = max(known, default=0)
    horizon = observed if through_round is None else through_round
    integer(horizon, "through_round")
    require(horizon >= observed, "through_round cannot hide known rounds")
    require(
        tuple(r for r, _ in snapshot.lines) == rounds,
        "missing or duplicate line groups",
    )
    basic = {p: [] for p in snapshot.registry.ids}
    bonus = {p: [] for p in snapshot.registry.ids}
    histories = {p: [] for p in snapshot.registry.ids}
    budgets, retained = [], []
    for stored, (r, lines) in zip(allocations, snapshot.lines):
        request, allocation = stored.request, stored.allocation
        require(
            request.identity == identity
            and request.registry == snapshot.registry
            and request.policy == snapshot.policy
            and request.run_reference == snapshot.run_reference
            and request.adapter_id == snapshot.adapter_id,
            "allocation frozen-run binding mismatch",
        )
        require(
            tuple(line.participant_id for line in lines) == snapshot.registry.ids,
            "missing or duplicate participant lines",
        )
        budgets.append(allocation.budget_units)
        retained.append(allocation.retained_units)
        require(
            _sum(line.total_units for line in lines) + allocation.retained_units
            == allocation.budget_units,
            "round reconciliation failed",
        )
        for line in lines:
            basic[line.participant_id].append(line.basic_units)
            bonus[line.participant_id].append(line.bonus_units)
            if r >= 2:
                require(
                    type(allocation) is AdaptiveAllocation
                    and type(line.signed_value) is Fraction,
                    "adaptive finalized round lacks signed attribution",
                )
                histories[line.participant_id].append(
                    ContributionEntry(
                        r,
                        line.signed_value,
                        _sign(line.signed_value),
                        line.basic_eligible,
                        line.bonus_eligible,
                        line.basic_units > 0,
                        line.bonus_units > 0,
                        allocation.attribution_sha256,
                        stored.content_hash,
                        request.evidence_reference,
                    )
                )
            else:
                require(
                    line.signed_value is None, "Round 1 must not contain attribution"
                )
    participants = tuple(
        ParticipantAccumulation(
            p,
            _sum(basic[p]),
            _sum(bonus[p]),
            _sum(basic[p] + bonus[p]),
            len(rounds),
            sources,
            _history(p, histories[p], horizon, warning_thresholds),
        )
        for p in snapshot.registry.ids
    )
    held = {r for r, _ in snapshot.held_rounds}
    missing = tuple(
        r for r in range(1, horizon + 1) if r not in round_set and r not in held
    )
    return AccumulationResult(
        identity,
        snapshot.policy_sha256,
        snapshot.registry_sha256,
        snapshot.registry.registry_version,
        snapshot.policy.precision,
        snapshot.run_reference,
        snapshot.adapter_id,
        sources,
        rounds,
        snapshot.held_rounds,
        missing,
        horizon,
        participants,
        _sum(p.basic_units for p in participants),
        _sum(p.bonus_units for p in participants),
        _sum(p.total_units for p in participants),
        _sum(retained),
        _sum(budgets),
        warning_thresholds,
        "no_finalized_rounds"
        if not rounds
        else "gaps"
        if held or missing
        else "observed_rounds_contiguous",
    )
