"""Versioned, append-only offline SQLite allocations. No balances or settlement.

Typed payloads preserve existing records. Normalized rows are checked against
them on every read. Source-file/authentication checks remain with adapters.
"""

import hashlib
import json
import sqlite3
from dataclasses import dataclass, fields, is_dataclass
from decimal import Decimal
from enum import Enum
from fractions import Fraction
from pathlib import Path

from . import framework as fw
from . import schema as sc
from .allocation import AdaptiveAllocation, ParticipantPayment
from .budget import BudgetBinding, verify_request_budget
from .gini import ContributionGini
from .metrics import EvaluationSpec, MetricDirection
from .prospective import (
    ProspectiveAuthorization,
    ResolvedBudgetBinding,
    required_prospective_pin,
    verification_scope,
)
from .shapley import (
    AttributionStatus,
    ParticipantContribution,
    ShapleyResult,
    _revalidate,
)

VERSION = 1
APPLICATION_ID = 0x52574C31
MAX_UNITS = 2**63 - 1


class LedgerError(sc.RewardValidationError):
    """Invalid ledger input or unsupported database."""


class LedgerConflict(LedgerError):
    """A frozen run or finalized round already has different content."""


class LedgerIntegrityError(LedgerError):
    """Stored bytes, rows, or schema fail validation."""


_RECORDS = {
    cls.__name__: cls
    for cls in (
        BudgetBinding,
        ProspectiveAuthorization,
        ResolvedBudgetBinding,
        sc.ArtifactReference,
        sc.RunIdentity,
        sc.ParticipationEligibility,
        sc.AgencyAllocation,
        sc.RoundRewardAllocation,
        fw.Participant,
        fw.ParticipantRegistry,
        fw.Participation,
        fw.FrameworkPolicy,
        fw.RoundRequest,
        fw.VerifiedRound,
        fw.ExactLimits,
        fw.UtilityScore,
        fw.UtilitySet,
        fw.EqualAllocation,
        EvaluationSpec,
        ContributionGini,
        ParticipantContribution,
        ShapleyResult,
        ParticipantPayment,
        AdaptiveAllocation,
    )
}
_ENUMS = {
    cls.__name__: cls
    for cls in (
        sc.CalculationScope,
        sc.IdentityEvidenceKind,
        sc.RoundRewardStatus,
        sc.AllocationMethod,
        sc.TransferStatus,
        MetricDirection,
        AttributionStatus,
    )
}


def _encode(value):
    if type(value) is Fraction:
        return {"fraction": [str(value.numerator), str(value.denominator)]}
    if type(value) is Decimal:
        sc.require(value.is_finite(), "nonfinite Decimal")
        return {"decimal": str(value)}
    if isinstance(value, Enum):
        sc.require(_ENUMS.get(type(value).__name__) is type(value), "unsupported enum")
        return {"enum": type(value).__name__, "value": value.value}
    if is_dataclass(value):
        sc.require(
            _RECORDS.get(type(value).__name__) is type(value), "unsupported record type"
        )
        return {
            "record": type(value).__name__,
            "fields": {
                f.name: _encode(getattr(value, f.name))
                for f in fields(value)
                if not (f.name == "budget_binding" and getattr(value, f.name) is None)
            },
        }
    if type(value) is tuple:
        return {"tuple": [_encode(item) for item in value]}
    sc.require(
        value is None or type(value) in (bool, int, str), "unsupported/inexact value"
    )
    return value


def _decode(value):
    if type(value) is dict:
        if set(value) == {"fraction"}:
            pair = value["fraction"]
            sc.require(
                type(pair) is list
                and len(pair) == 2
                and all(type(v) is str for v in pair),
                "invalid fraction encoding",
            )
            n, d = map(int, pair)
            result = Fraction(n, d)
            sc.require(
                d > 0 and pair == [str(result.numerator), str(result.denominator)],
                "noncanonical fraction",
            )
            return result
        if set(value) == {"decimal"}:
            sc.require(type(value["decimal"]) is str, "invalid decimal encoding")
            result = Decimal(value["decimal"])
            sc.require(result.is_finite(), "nonfinite Decimal")
            return result
        if set(value) == {"enum", "value"}:
            sc.require(value["enum"] in _ENUMS, "unknown enum")
            return _ENUMS[value["enum"]](value["value"])
        if set(value) == {"tuple"}:
            sc.require(type(value["tuple"]) is list, "invalid tuple")
            return tuple(_decode(item) for item in value["tuple"])
        if set(value) == {"record", "fields"}:
            cls = _RECORDS.get(value["record"])
            allowed = {f.name for f in fields(cls)} if cls else set()
            actual = set(value["fields"]) if type(value["fields"]) is dict else set()
            sc.require(
                cls is not None
                and type(value["fields"]) is dict
                and (
                    actual == allowed
                    or (
                        cls is fw.RoundRequest
                        and actual == allowed - {"budget_binding"}
                    )
                ),
                "unknown record/version or incorrect fields",
            )
            return cls(**{key: _decode(item) for key, item in value["fields"].items()})
        raise LedgerIntegrityError("unknown typed serialization")
    sc.require(
        value is None or type(value) in (bool, int, str), "unsupported JSON value"
    )
    return value


def canonical_record(value) -> str:
    return json.dumps(
        {"codec_version": 1, "value": _encode(value)},
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=True,
        allow_nan=False,
    )


def _pairs(pairs):
    result = {}
    for key, value in pairs:
        sc.require(key not in result, "duplicate JSON key")
        result[key] = value
    return result


@verification_scope()
def decode_record(payload: str):
    try:

        def invalid(value):
            raise LedgerIntegrityError("float or nonfinite JSON value forbidden")

        data = json.loads(
            payload,
            object_pairs_hook=_pairs,
            parse_float=invalid,
            parse_constant=invalid,
        )
        sc.require(
            type(data) is dict
            and set(data) == {"codec_version", "value"}
            and type(data["codec_version"]) is int
            and data["codec_version"] == 1,
            "unsupported codec version",
        )
        result = _decode(data["value"])
        _revalidate(result)
        sc.require(
            canonical_record(result) == payload, "noncanonical serialized record"
        )
        return result
    except (ValueError, TypeError, KeyError, AttributeError, ArithmeticError) as exc:
        raise LedgerIntegrityError("invalid exact ledger serialization") from exc


def _hash(payload):
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def _amount(value):
    sc.integer(value, "smallest units")
    sc.require(
        value <= MAX_UNITS, "smallest-unit amount exceeds SQLite signed 64-bit range"
    )
    return value


def _run_key(identity):
    sc.record(identity, sc.RunIdentity, "identity")
    _revalidate(identity)
    return _hash(
        canonical_record((identity.experiment_id, identity.run_id, identity.scope))
    )


@dataclass(frozen=True, slots=True)
class StoredLine:
    participant_id: str
    basic_eligible: bool
    bonus_eligible: bool
    signed_value: Fraction | None
    bonus_score: Fraction | None
    basic_units: int
    bonus_units: int
    total_units: int
    reason: str


@dataclass(frozen=True, slots=True)
class StoredAllocation:
    content_hash: str
    request: fw.RoundRequest
    allocation: sc.RoundRewardAllocation | fw.EqualAllocation | AdaptiveAllocation


@dataclass(frozen=True, slots=True)
class RunSnapshot:
    """One consistent, verified read; no balances or completion decision."""

    identity: sc.RunIdentity
    policy: fw.FrameworkPolicy
    registry: fw.ParticipantRegistry
    policy_sha256: str
    registry_sha256: str
    run_reference: sc.ArtifactReference
    adapter_id: str
    allocations: tuple[StoredAllocation, ...]
    lines: tuple[tuple[int, tuple[StoredLine, ...]], ...]
    held_rounds: tuple[tuple[int, tuple[str, ...]], ...]
    budget_binding: BudgetBinding | None = None


@verification_scope()
def _facts(allocation, request=None):
    sc.require(
        type(allocation)
        in (sc.RoundRewardAllocation, fw.EqualAllocation, AdaptiveAllocation),
        "unsupported allocation record",
    )
    _revalidate(allocation)
    if type(allocation) is sc.RoundRewardAllocation:
        sc.require(
            request is None or request.budget_binding is None,
            "budget-bound Round 1 requires generic versioned allocator",
        )
        sc.record(
            request,
            fw.RoundRequest,
            "legacy Round 1 requires explicit approved request",
        )
        sc.require(
            allocation.round_id == 1
            and allocation.identity == request.identity
            and allocation.round_id == request.round_id
            and allocation.precision == request.policy.precision
            and allocation.evidence_reference == request.evidence_reference,
            "legacy allocation/request mismatch",
        )
        scope_status = allocation.status.value
        method = allocation.method.value
        ids = tuple(sorted(a.participation.agency_id for a in allocation.allocations))
        registration = {p.participant_id: p for p in request.registry.participants}
        lines = []
        for a in allocation.allocations:
            p = a.participation
            sc.require(
                p.identity_context == request.identity
                and p.round_id == request.round_id
                and p.agency_id in registration
                and registration[p.agency_id].client_id == p.partition_id,
                "legacy participation/registry mismatch",
            )
            lines.append(
                StoredLine(
                    p.agency_id,
                    p.basic_eligible,
                    False,
                    None,
                    None,
                    a.basic_units,
                    0,
                    a.total_units,
                    p.reason,
                )
            )
        completion = allocation.evidence_reference
        policy_ref = (
            None  # Legacy result lacks this field; frozen policy is stored directly.
        )
        source_ref = None
    else:
        if request is not None:
            sc.require(request == allocation.request, "allocation/request mismatch")
        request = allocation.request
        scope_status = allocation.status
        method = allocation.method
        if type(allocation) is AdaptiveAllocation:
            ids = tuple(p.participant_id for p in allocation.payments)
            contributions = (
                {
                    c.participant_id: c
                    for c in allocation.source_attribution.contributions
                }
                if allocation.source_attribution
                else {}
            )
            lines = [
                StoredLine(
                    p.participant_id,
                    p.basic_eligible,
                    p.bonus_eligible,
                    p.signed_value,
                    p.bonus_score,
                    p.basic_units,
                    p.bonus_units,
                    p.total_units,
                    contributions[p.participant_id].bonus_reason,
                )
                for p in allocation.payments
            ]
            evidence = (
                allocation.source_attribution.source_utilities.evidence
                if allocation.source_attribution
                else None
            )
            source_ref = sc.ArtifactReference(
                "shapley.json", allocation.attribution_sha256
            )
        else:
            ids = tuple(p for p, _ in allocation.payments)
            evidence = allocation.verified_evidence
            decisions = (
                {p.participant_id: p for p in evidence.participation}
                if evidence
                else {}
            )
            exclusions = dict(allocation.exclusions)
            lines = [
                StoredLine(
                    p,
                    decisions[p].basic_eligible and p not in exclusions,
                    False,
                    None,
                    None,
                    n,
                    0,
                    n,
                    exclusions.get(
                        p,
                        "participation_eligible"
                        if decisions[p].basic_eligible
                        else "participation_ineligible",
                    ),
                )
                for p, n in allocation.payments
            ]
            source_ref = None
        completion = evidence.completion_reference if evidence else None
        policy_ref = evidence.policy_reference if evidence else None
    sc.record(request, fw.RoundRequest, "request")
    _revalidate(request)
    verify_request_budget(request, allocation.budget_units)
    if scope_status != "held" and scope_status != "evidence_incomplete":
        sc.require(
            scope_status == "finalized_unpaid" and ids == request.registry.ids,
            "allocation must include every registered participant exactly once",
        )
        _amount(allocation.budget_units)
        _amount(allocation.retained_units)
        for line in lines:
            for value in (line.basic_units, line.bonus_units, line.total_units):
                _amount(value)
            sc.require(
                line.basic_units + line.bonus_units == line.total_units,
                "incorrect participant total",
            )
        sc.require(
            sum(p.total_units for p in lines) + allocation.retained_units
            == allocation.budget_units,
            "incorrect allocation budget",
        )
    return (
        request,
        scope_status,
        method,
        tuple(sorted(lines, key=lambda p: p.participant_id)),
        completion,
        policy_ref,
        source_ref,
    )


_SCHEMA = [
    "CREATE TABLE policies (policy_hash TEXT NOT NULL, scope TEXT NOT NULL CHECK(scope IN ('simulation','comparison')), policy_json TEXT NOT NULL, precision TEXT NOT NULL, PRIMARY KEY(policy_hash,scope))",
    "CREATE TABLE runs (run_key TEXT PRIMARY KEY, experiment_id TEXT NOT NULL, attempt_id TEXT NOT NULL, scope TEXT NOT NULL CHECK(scope IN ('simulation','comparison')), identity_json TEXT NOT NULL, policy_hash TEXT NOT NULL, registry_json TEXT NOT NULL, registry_hash TEXT NOT NULL, run_reference TEXT NOT NULL, adapter_id TEXT NOT NULL, binding_hash TEXT NOT NULL, UNIQUE(experiment_id,attempt_id,scope), FOREIGN KEY(policy_hash,scope) REFERENCES policies(policy_hash,scope))",
    "CREATE TABLE participants (run_key TEXT NOT NULL REFERENCES runs(run_key), participant_id TEXT NOT NULL, display_name TEXT NOT NULL, identity_label TEXT, identity_key TEXT, client_json TEXT, PRIMARY KEY(run_key,participant_id), UNIQUE(run_key,identity_key), UNIQUE(run_key,client_json))",
    "CREATE TABLE round_evidence (run_key TEXT NOT NULL REFERENCES runs(run_key), round_id INTEGER NOT NULL CHECK(round_id>=1), evidence_json TEXT NOT NULL, completion_json TEXT, policy_reference TEXT, source_reference TEXT, PRIMARY KEY(run_key,round_id))",
    "CREATE TABLE allocations (content_hash TEXT PRIMARY KEY, run_key TEXT NOT NULL REFERENCES runs(run_key), round_id INTEGER NOT NULL, state TEXT NOT NULL CHECK(state IN ('writing','finalized_unpaid')), payable INTEGER NOT NULL DEFAULT 0 CHECK(payable=0), calculation_id TEXT NOT NULL, method TEXT NOT NULL, budget_units INTEGER NOT NULL CHECK(typeof(budget_units)='integer' AND budget_units>=0), allocated_units INTEGER NOT NULL CHECK(typeof(allocated_units)='integer' AND allocated_units>=0), retained_units INTEGER NOT NULL CHECK(typeof(retained_units)='integer' AND retained_units>=0), payload TEXT NOT NULL, UNIQUE(run_key,round_id), UNIQUE(content_hash,run_key), FOREIGN KEY(run_key,round_id) REFERENCES round_evidence(run_key,round_id), CHECK(allocated_units<=budget_units AND retained_units=budget_units-allocated_units))",
    "CREATE TABLE allocation_lines (content_hash TEXT NOT NULL REFERENCES allocations(content_hash), run_key TEXT NOT NULL, participant_id TEXT NOT NULL, basic_eligible INTEGER NOT NULL CHECK(basic_eligible IN (0,1)), bonus_eligible INTEGER NOT NULL CHECK(bonus_eligible IN (0,1)), signed_json TEXT, bonus_score_json TEXT, basic_units INTEGER NOT NULL CHECK(typeof(basic_units)='integer' AND basic_units>=0), bonus_units INTEGER NOT NULL CHECK(typeof(bonus_units)='integer' AND bonus_units>=0), total_units INTEGER NOT NULL CHECK(typeof(total_units)='integer' AND total_units>=0), reason TEXT NOT NULL, PRIMARY KEY(content_hash,participant_id), FOREIGN KEY(run_key,participant_id) REFERENCES participants(run_key,participant_id), FOREIGN KEY(content_hash,run_key) REFERENCES allocations(content_hash,run_key), CHECK(total_units=basic_units+bonus_units), CHECK(basic_eligible=1 OR total_units=0), CHECK(bonus_eligible=1 OR bonus_units=0))",
    "CREATE TABLE audit_events (event_id INTEGER PRIMARY KEY, run_key TEXT, round_id INTEGER, kind TEXT NOT NULL, detail TEXT NOT NULL, payload_hash TEXT, occurred_utc TEXT NOT NULL DEFAULT(strftime('%Y-%m-%dT%H:%M:%fZ','now')))",
    "CREATE TRIGGER finalize_complete BEFORE UPDATE OF state ON allocations WHEN NEW.state='finalized_unpaid' BEGIN SELECT CASE WHEN OLD.state!='writing' OR (SELECT count(*) FROM allocation_lines WHERE content_hash=NEW.content_hash)!=(SELECT count(*) FROM participants WHERE run_key=NEW.run_key) OR coalesce((SELECT sum(total_units) FROM allocation_lines WHERE content_hash=NEW.content_hash),0)!=NEW.allocated_units THEN RAISE(ABORT,'incomplete allocation') END; END",
    "CREATE TRIGGER no_direct_finalize BEFORE INSERT ON allocations WHEN NEW.state!='writing' BEGIN SELECT RAISE(ABORT,'finalize through complete transaction'); END",
    "CREATE TRIGGER allocation_immutable BEFORE UPDATE ON allocations WHEN OLD.state='finalized_unpaid' BEGIN SELECT RAISE(ABORT,'finalized allocation is immutable'); END",
    "CREATE TRIGGER allocation_no_delete BEFORE DELETE ON allocations BEGIN SELECT RAISE(ABORT,'allocations cannot be deleted'); END",
]
for _table in ("policies", "runs", "participants", "round_evidence", "audit_events"):
    for _action in ("UPDATE", "DELETE"):
        _SCHEMA.append(
            f"CREATE TRIGGER {_table}_{_action.lower()} BEFORE {_action} ON {_table} BEGIN SELECT RAISE(ABORT,'immutable ledger record'); END"
        )
for _action in ("INSERT", "UPDATE", "DELETE"):
    _ref = "NEW" if _action == "INSERT" else "OLD"
    _SCHEMA.append(
        f"CREATE TRIGGER lines_{_action.lower()} BEFORE {_action} ON allocation_lines WHEN (SELECT state FROM allocations WHERE content_hash={_ref}.content_hash)='finalized_unpaid' BEGIN SELECT RAISE(ABORT,'finalized lines are immutable'); END"
    )


_BUDGET_SCHEMA = "CREATE TABLE run_budget_bindings (run_key TEXT PRIMARY KEY REFERENCES runs(run_key), payload TEXT NOT NULL, content_hash TEXT NOT NULL)"


def _binding_context(identity, registry, policy, adapter, reference, budget=None):
    base = (identity, registry, policy, adapter, reference)
    return base if budget is None else base + (budget,)


def _schema_signature(connection):
    return tuple(
        connection.execute(
            "SELECT type,name,sql FROM sqlite_master WHERE sql IS NOT NULL AND name NOT LIKE 'sqlite_%' ORDER BY type,name"
        )
    )


def _expected_schema(version=1):
    with sqlite3.connect(":memory:") as connection:
        for statement in _SCHEMA:
            connection.execute(statement)
        if version == 2:
            connection.execute(_BUDGET_SCHEMA)
        return _schema_signature(connection)


class RewardLedger:
    """One connection per instance/thread. All scopes remain nonpayable."""

    def __init__(self, path: Path, *, timeout: float = 10.0, read_only: bool = False):
        self.path = Path(path)
        sc.boolean(read_only, "read_only")
        if read_only:
            self._connection = sqlite3.connect(
                self.path.resolve().as_uri() + "?mode=ro",
                uri=True,
                timeout=timeout,
                isolation_level=None,
            )
            try:
                self._connection.execute("PRAGMA foreign_keys=ON")
                self._connection.execute("PRAGMA query_only=ON")
                if (
                    self._connection.execute("PRAGMA user_version").fetchone()[0]
                    not in (1, 2)
                    or self._connection.execute("PRAGMA application_id").fetchone()[0]
                    != APPLICATION_ID
                    or _schema_signature(self._connection)
                    != _expected_schema(
                        self._connection.execute("PRAGMA user_version").fetchone()[0]
                    )
                    or self._connection.execute("PRAGMA foreign_key_check").fetchone()
                    or self._connection.execute(
                        "SELECT 1 FROM allocations WHERE state!='finalized_unpaid' LIMIT 1"
                    ).fetchone()
                ):
                    raise LedgerIntegrityError(
                        "unsupported or corrupt read-only ledger"
                    )
                self._verify_budgets()
            except BaseException as exc:
                self._connection.close()
                if not isinstance(exc, Exception) or isinstance(exc, LedgerError):
                    raise
                raise LedgerIntegrityError(
                    "cannot verify read-only ledger integrity"
                ) from exc
            return
        self._connection = sqlite3.connect(
            str(self.path), timeout=timeout, isolation_level=None
        )
        try:
            self._connection.execute("PRAGMA foreign_keys=ON")
            self._connection.execute("BEGIN IMMEDIATE")
            version = self._connection.execute("PRAGMA user_version").fetchone()[0]
            app = self._connection.execute("PRAGMA application_id").fetchone()[0]
            signature = _schema_signature(self._connection)
            if version == 0 and app == 0 and not signature:
                for statement in _SCHEMA:
                    self._connection.execute(statement)
                self._connection.execute(f"PRAGMA user_version={VERSION}")
                self._connection.execute(f"PRAGMA application_id={APPLICATION_ID}")
            elif (
                version not in (1, 2)
                or app != APPLICATION_ID
                or signature != _expected_schema(version)
            ):
                raise LedgerIntegrityError(
                    "unsupported or modified SQLite ledger schema"
                )
            self._connection.execute("COMMIT")
            self._connection.execute("PRAGMA journal_mode=WAL")
            self._connection.execute("PRAGMA synchronous=FULL")
            if self._connection.execute("PRAGMA foreign_key_check").fetchone():
                raise LedgerIntegrityError("ledger foreign-key integrity failure")
            if self._connection.execute(
                "SELECT 1 FROM allocations WHERE state!='finalized_unpaid' LIMIT 1"
            ).fetchone():
                raise LedgerIntegrityError(
                    "ledger contains a committed incomplete allocation"
                )
            self._verify_budgets()
        except Exception as exc:
            if self._connection.in_transaction:
                self._connection.execute("ROLLBACK")
            self._connection.close()
            if isinstance(exc, LedgerError):
                raise
            raise LedgerIntegrityError("cannot initialize reward ledger") from exc

    def _verify_budgets(self):
        for (payload,) in self._connection.execute("SELECT identity_json FROM runs"):
            self._budget(decode_record(payload))

    def _budget(self, identity):
        from .budget import required_pin

        row = None
        if self._connection.execute("PRAGMA user_version").fetchone()[0] == 2:
            row = self._connection.execute(
                "SELECT payload,content_hash FROM run_budget_bindings WHERE run_key=?",
                (_run_key(identity),),
            ).fetchone()
        if row is None:
            sc.require(
                required_pin(identity) is None
                and required_prospective_pin(identity) is None,
                "required supplementary budget absent",
            )
            return None
        sc.require(_hash(row[0]) == row[1], "budget ledger content hash mismatch")
        binding = decode_record(row[0])
        sc.require(
            type(binding) in (BudgetBinding, ResolvedBudgetBinding),
            "invalid stored budget binding",
        )
        pin = required_prospective_pin(identity)
        sc.require(
            pin is None
            or (
                type(binding) is ResolvedBudgetBinding
                and binding.prospective_sha256 == pin
            ),
            "prospective ledger downgrade",
        )
        sc.require(binding.identity == identity, "budget belongs to another run")
        return binding

    def close(self):
        self._connection.close()

    def __enter__(self):
        return self

    def __exit__(self, *args):
        self.close()

    def _audit(self, kind, detail, identity=None, round_id=None, payload_hash=None):
        self._connection.execute(
            "INSERT INTO audit_events(run_key,round_id,kind,detail,payload_hash) VALUES(?,?,?,?,?)",
            (
                _run_key(identity) if identity else None,
                round_id,
                kind,
                detail,
                payload_hash,
            ),
        )

    def _bind_run(self, request):
        _revalidate(request)
        key = _run_key(request.identity)
        if (
            request.budget_binding is not None
            and self._connection.execute("PRAGMA user_version").fetchone()[0] == 1
        ):
            self._connection.execute(_BUDGET_SCHEMA)
            self._connection.execute("PRAGMA user_version=2")
        policy = canonical_record(request.policy)
        policy_hash = _hash(policy)
        registry = canonical_record(request.registry)
        binding = canonical_record(
            _binding_context(
                request.identity,
                request.registry,
                request.policy,
                request.adapter_id,
                request.run_reference,
                request.budget_binding,
            )
        )
        existing = self._connection.execute(
            "SELECT binding_hash FROM runs WHERE run_key=?", (key,)
        ).fetchone()
        if existing:
            if existing[0] != _hash(binding):
                raise LedgerConflict(
                    "run policy, precision, seed, registry or configuration is already frozen"
                )
            sc.require(
                self._budget(request.identity) == request.budget_binding,
                "frozen supplementary budget mismatch",
            )
            return key
        self._connection.execute(
            "INSERT OR IGNORE INTO policies VALUES(?,?,?,?)",
            (
                policy_hash,
                request.identity.scope.value,
                policy,
                str(request.policy.precision),
            ),
        )
        self._connection.execute(
            "INSERT INTO runs VALUES(?,?,?,?,?,?,?,?,?,?,?)",
            (
                key,
                request.identity.experiment_id,
                request.identity.run_id,
                request.identity.scope.value,
                canonical_record(request.identity),
                policy_hash,
                registry,
                _hash(registry),
                canonical_record(request.run_reference),
                request.adapter_id,
                _hash(binding),
            ),
        )
        if request.budget_binding is not None:
            payload = canonical_record(request.budget_binding)
            self._connection.execute(
                "INSERT INTO run_budget_bindings VALUES(?,?,?)",
                (key, payload, _hash(payload)),
            )
        for participant in request.registry.participants:
            self._connection.execute(
                "INSERT INTO participants VALUES(?,?,?,?,?,?)",
                (
                    key,
                    participant.participant_id,
                    participant.display_name,
                    participant.expected_identity,
                    participant.expected_identity.casefold()
                    if participant.expected_identity
                    else None,
                    canonical_record(participant.client_id)
                    if participant.client_id is not None
                    else None,
                ),
            )
        return key

    def register_run(self, request: fw.RoundRequest):
        sc.record(request, fw.RoundRequest, "request")
        try:
            self._connection.execute("BEGIN IMMEDIATE")
            self._bind_run(request)
            self._connection.execute("COMMIT")
        except BaseException:
            if self._connection.in_transaction:
                self._connection.execute("ROLLBACK")
            raise

    def _insert_line(self, content_hash, run_key, line):
        self._connection.execute(
            "INSERT INTO allocation_lines VALUES(?,?,?,?,?,?,?,?,?,?,?)",
            (
                content_hash,
                run_key,
                line.participant_id,
                int(line.basic_eligible),
                int(line.bonus_eligible),
                canonical_record(line.signed_value)
                if line.signed_value is not None
                else None,
                canonical_record(line.bonus_score)
                if line.bonus_score is not None
                else None,
                line.basic_units,
                line.bonus_units,
                line.total_units,
                line.reason,
            ),
        )

    def save_allocation(
        self, allocation, *, request: fw.RoundRequest | None = None
    ) -> StoredAllocation | None:
        identity = None
        round_id = None
        try:
            context, status, method, lines, completion, policy_ref, source_ref = _facts(
                allocation, request
            )
            verify_request_budget(context, allocation.budget_units)
            identity, round_id = context.identity, context.round_id
            if status in ("held", "evidence_incomplete"):
                self._audit(
                    "held",
                    getattr(allocation, "reason", None)
                    or getattr(allocation, "hold_reason", None)
                    or "allocation held",
                    identity,
                    round_id,
                )
                return None
            payload = canonical_record((context, allocation))
            content_hash = _hash(payload)
            self._connection.execute("BEGIN IMMEDIATE")
            key = self._bind_run(context)
            existing = self._connection.execute(
                "SELECT content_hash FROM allocations WHERE run_key=? AND round_id=?",
                (key, round_id),
            ).fetchone()
            if existing:
                if existing[0] != content_hash:
                    raise LedgerConflict(
                        "this run and round already have a different finalized allocation"
                    )
                stored = self._read(identity, round_id)
                if stored is None:
                    raise LedgerIntegrityError("existing allocation is incomplete")
                self._audit(
                    "identical_retry",
                    "existing finalized allocation reused",
                    identity,
                    round_id,
                    content_hash,
                )
                self._connection.execute("COMMIT")
                return stored
            self._connection.execute(
                "INSERT INTO round_evidence VALUES(?,?,?,?,?,?)",
                (
                    key,
                    round_id,
                    canonical_record(context.evidence_reference),
                    canonical_record(completion) if completion else None,
                    canonical_record(policy_ref) if policy_ref else None,
                    canonical_record(source_ref) if source_ref else None,
                ),
            )
            self._connection.execute(
                "INSERT INTO allocations VALUES(?,?,?,'writing',0,?,?,?,?,?,?)",
                (
                    content_hash,
                    key,
                    round_id,
                    allocation.allocation_id,
                    method,
                    allocation.budget_units,
                    sum(p.total_units for p in lines),
                    allocation.retained_units,
                    payload,
                ),
            )
            for line in lines:
                self._insert_line(content_hash, key, line)
            self._connection.execute(
                "UPDATE allocations SET state='finalized_unpaid' WHERE content_hash=?",
                (content_hash,),
            )
            self._audit(
                "saved",
                "finalized offline allocation stored; not payable",
                identity,
                round_id,
                content_hash,
            )
            stored = self._read(identity, round_id)
            self._connection.execute("COMMIT")
            return stored
        except BaseException as exc:
            if self._connection.in_transaction:
                self._connection.execute("ROLLBACK")
            kind = (
                "conflict"
                if isinstance(exc, LedgerConflict)
                else "integrity_failure"
                if isinstance(exc, LedgerIntegrityError)
                else "invalid_input"
            )
            try:
                self._audit(kind, str(exc) or type(exc).__name__, identity, round_id)
            except Exception:
                pass  # Audit cannot replace the original failure if storage itself is unavailable.
            if isinstance(exc, (LedgerError, KeyboardInterrupt, SystemExit)):
                raise
            raise LedgerError(f"allocation was not saved: {exc}") from exc

    @verification_scope()
    def _read(self, identity, round_id):
        key = _run_key(identity)
        row = self._connection.execute(
            "SELECT content_hash,payload,calculation_id,method,budget_units,allocated_units,retained_units,payable FROM allocations WHERE run_key=? AND round_id=? AND state='finalized_unpaid'",
            (key, round_id),
        ).fetchone()
        if row is None:
            return None
        (
            content_hash,
            payload,
            calculation_id,
            method,
            budget,
            allocated,
            retained,
            payable,
        ) = row
        if _hash(payload) != content_hash:
            raise LedgerIntegrityError("allocation content hash mismatch")
        context, record = decode_record(payload)
        context, status, expected_method, lines, completion, policy_ref, source_ref = (
            _facts(record, context)
        )
        verify_request_budget(context, record.budget_units)
        sc.require(
            self._budget(identity) == context.budget_binding,
            "stored supplementary budget mismatch",
        )
        sc.require(
            context.identity == identity and context.round_id == round_id,
            "stored allocation context mismatch",
        )
        run = self._connection.execute(
            "SELECT identity_json,policy_hash,registry_json,registry_hash,run_reference,adapter_id,binding_hash,experiment_id,attempt_id,scope FROM runs WHERE run_key=?",
            (key,),
        ).fetchone()
        binding = canonical_record(
            _binding_context(
                context.identity,
                context.registry,
                context.policy,
                context.adapter_id,
                context.run_reference,
                context.budget_binding,
            )
        )
        expected_run = (
            canonical_record(identity),
            _hash(canonical_record(context.policy)),
            canonical_record(context.registry),
            _hash(canonical_record(context.registry)),
            canonical_record(context.run_reference),
            context.adapter_id,
            _hash(binding),
            identity.experiment_id,
            identity.run_id,
            identity.scope.value,
        )
        sc.require(run == expected_run, "stored frozen run binding mismatch")
        policy = self._connection.execute(
            "SELECT policy_json,precision FROM policies WHERE policy_hash=? AND scope=?",
            (run[1], identity.scope.value),
        ).fetchone()
        sc.require(
            policy == (canonical_record(context.policy), str(context.policy.precision)),
            "stored policy mismatch",
        )
        registry_rows = tuple(
            self._connection.execute(
                "SELECT participant_id,display_name,identity_label,identity_key,client_json FROM participants WHERE run_key=? ORDER BY participant_id",
                (key,),
            )
        )
        expected_registry = tuple(
            (
                p.participant_id,
                p.display_name,
                p.expected_identity,
                p.expected_identity.casefold() if p.expected_identity else None,
                canonical_record(p.client_id) if p.client_id is not None else None,
            )
            for p in sorted(
                context.registry.participants, key=lambda p: p.participant_id
            )
        )
        sc.require(
            registry_rows == expected_registry, "stored participant registry mismatch"
        )
        evidence = self._connection.execute(
            "SELECT evidence_json,completion_json,policy_reference,source_reference FROM round_evidence WHERE run_key=? AND round_id=?",
            (key, round_id),
        ).fetchone()
        expected_evidence = (
            canonical_record(context.evidence_reference),
            canonical_record(completion) if completion else None,
            canonical_record(policy_ref) if policy_ref else None,
            canonical_record(source_ref) if source_ref else None,
        )
        sc.require(evidence == expected_evidence, "stored evidence binding mismatch")
        saved_lines = tuple(
            self._connection.execute(
                "SELECT participant_id,basic_eligible,bonus_eligible,signed_json,bonus_score_json,basic_units,bonus_units,total_units,reason FROM allocation_lines WHERE content_hash=? AND run_key=? ORDER BY participant_id",
                (content_hash, key),
            )
        )
        expected_lines = tuple(
            (
                p.participant_id,
                int(p.basic_eligible),
                int(p.bonus_eligible),
                canonical_record(p.signed_value)
                if p.signed_value is not None
                else None,
                canonical_record(p.bonus_score) if p.bonus_score is not None else None,
                p.basic_units,
                p.bonus_units,
                p.total_units,
                p.reason,
            )
            for p in lines
        )
        sc.require(
            saved_lines == expected_lines
            and status == "finalized_unpaid"
            and (calculation_id, method, budget, allocated, retained, payable)
            == (
                record.allocation_id,
                expected_method,
                record.budget_units,
                sum(p.total_units for p in lines),
                record.retained_units,
                0,
            ),
            "stored allocation rows are missing or inconsistent",
        )
        return StoredAllocation(content_hash, context, record)

    def get_allocation(
        self,
        identity: sc.RunIdentity,
        round_id: int,
        *,
        expected_content_hash: str | None = None,
    ):
        sc.integer(round_id, "round_id", 1)
        try:
            self._connection.execute("BEGIN")
            result = self._read(identity, round_id)
            if expected_content_hash is not None:
                sc.ArtifactReference("allocation.json", expected_content_hash)
                sc.require(
                    result is not None and result.content_hash == expected_content_hash,
                    "trusted allocation hash mismatch",
                )
            self._connection.execute("COMMIT")
            return result
        except Exception as exc:
            if self._connection.in_transaction:
                self._connection.execute("ROLLBACK")
            self._audit("integrity_failure", str(exc), identity, round_id)
            raise LedgerIntegrityError("stored allocation failed verification") from exc

    def list_allocations(
        self, identity: sc.RunIdentity, *, include_comparison: bool = False
    ):
        sc.boolean(include_comparison, "include_comparison")
        sc.require(
            identity.scope is not sc.CalculationScope.COMPARISON or include_comparison,
            "comparison queries require explicit include_comparison=True; comparison is never payable",
        )
        key = _run_key(identity)
        rounds = tuple(
            row[0]
            for row in self._connection.execute(
                "SELECT round_id FROM allocations WHERE run_key=? AND state='finalized_unpaid' ORDER BY round_id",
                (key,),
            )
        )
        return tuple(self.get_allocation(identity, r) for r in rounds)

    def allocation_lines(
        self, identity: sc.RunIdentity, round_id: int
    ) -> tuple[StoredLine, ...]:
        stored = self.get_allocation(identity, round_id)
        return _facts(stored.allocation, stored.request)[3] if stored else ()

    @verification_scope()
    def read_run_snapshot(
        self, identity: sc.RunIdentity, *, include_comparison: bool = False
    ) -> RunSnapshot:
        """Read only this run in a single transaction. Fail without writing audits.

        A registered run is required even when no allocations exist. Audit holds
        are observations, not training-completion evidence or zero payments.
        """
        key = _run_key(identity)
        sc.boolean(include_comparison, "include_comparison")
        sc.require(
            identity.scope is not sc.CalculationScope.COMPARISON or include_comparison,
            "comparison snapshots require explicit include_comparison=True",
        )
        try:
            self._connection.execute("BEGIN")
            row = self._connection.execute(
                "SELECT identity_json,policy_hash,registry_json,registry_hash,run_reference,adapter_id,binding_hash,experiment_id,attempt_id,scope FROM runs WHERE run_key=?",
                (key,),
            ).fetchone()
            sc.require(row is not None, "run is not registered in the ledger")
            (
                saved_identity,
                policy_hash,
                registry_json,
                registry_hash,
                run_json,
                adapter,
                binding_hash,
                experiment,
                attempt,
                scope,
            ) = row
            sc.require(
                saved_identity == canonical_record(identity)
                and (experiment, attempt, scope)
                == (identity.experiment_id, identity.run_id, identity.scope.value),
                "frozen run identity mismatch",
            )
            policy_row = self._connection.execute(
                "SELECT policy_json,precision FROM policies WHERE policy_hash=? AND scope=?",
                (policy_hash, scope),
            ).fetchone()
            sc.require(policy_row is not None, "missing frozen policy")
            policy = decode_record(policy_row[0])
            registry = decode_record(registry_json)
            run_reference = decode_record(run_json)
            sc.record(policy, fw.FrameworkPolicy, "policy")
            sc.record(registry, fw.ParticipantRegistry, "registry")
            sc.record(run_reference, sc.ArtifactReference, "run_reference")
            sc.text(adapter, "adapter_id")
            budget_binding = self._budget(identity)
            sc.require(
                policy_hash == _hash(policy_row[0])
                and policy_row[1] == str(policy.precision)
                and registry_hash == _hash(registry_json)
                and registry.identity == identity
                and policy.policy_version == identity.policy_version
                and binding_hash
                == _hash(
                    canonical_record(
                        _binding_context(
                            identity,
                            registry,
                            policy,
                            adapter,
                            run_reference,
                            budget_binding,
                        )
                    )
                ),
                "frozen policy, registry or configuration binding mismatch",
            )
            actual = tuple(
                self._connection.execute(
                    "SELECT participant_id,display_name,identity_label,identity_key,client_json FROM participants WHERE run_key=? ORDER BY participant_id",
                    (key,),
                )
            )
            expected = tuple(
                (
                    p.participant_id,
                    p.display_name,
                    p.expected_identity,
                    p.expected_identity.casefold() if p.expected_identity else None,
                    canonical_record(p.client_id) if p.client_id is not None else None,
                )
                for p in sorted(registry.participants, key=lambda p: p.participant_id)
            )
            sc.require(actual == expected, "stored participant registry mismatch")
            rounds = tuple(
                self._connection.execute(
                    "SELECT round_id,state FROM allocations WHERE run_key=? ORDER BY round_id",
                    (key,),
                )
            )
            sc.require(
                all(state == "finalized_unpaid" for _, state in rounds),
                "committed incomplete allocation in run",
            )
            allocations = tuple(self._read(identity, r) for r, _ in rounds)
            sc.require(
                all(a is not None for a in allocations), "missing finalized allocation"
            )
            lines = tuple(
                (a.request.round_id, _facts(a.allocation, a.request)[3])
                for a in allocations
            )
            finalized = {r for r, _ in rounds}
            holds = {}
            for r, reason in self._connection.execute(
                "SELECT round_id,detail FROM audit_events WHERE run_key=? AND kind='held' ORDER BY round_id,event_id",
                (key,),
            ):
                sc.integer(r, "held round", 1)
                sc.text(reason, "held reason")
                if r not in finalized:
                    holds.setdefault(r, set()).add(reason)
            result = RunSnapshot(
                identity,
                policy,
                registry,
                policy_hash,
                registry_hash,
                run_reference,
                adapter,
                allocations,
                lines,
                tuple(
                    (r, tuple(sorted(reasons))) for r, reasons in sorted(holds.items())
                ),
                budget_binding,
            )
            self._connection.execute("COMMIT")
            return result
        except BaseException as exc:
            if self._connection.in_transaction:
                self._connection.execute("ROLLBACK")
            if isinstance(exc, (KeyboardInterrupt, SystemExit)):
                raise
            raise LedgerIntegrityError(
                f"cannot read verified run snapshot: {exc}"
            ) from exc

    def audit_events(self, identity: sc.RunIdentity | None = None):
        if identity is None:
            return tuple(
                self._connection.execute(
                    "SELECT event_id,run_key,round_id,kind,detail,payload_hash,occurred_utc FROM audit_events ORDER BY event_id"
                )
            )
        return tuple(
            self._connection.execute(
                "SELECT event_id,run_key,round_id,kind,detail,payload_hash,occurred_utc FROM audit_events WHERE run_key=? ORDER BY event_id",
                (_run_key(identity),),
            )
        )
