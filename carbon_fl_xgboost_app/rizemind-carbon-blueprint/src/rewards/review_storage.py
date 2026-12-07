"""Separate append-only nonpayable review events, never a reward ledger.

Only approval.py performs live source verification. This module checks event
structure/integrity and writes one atomic decision plus audit event. Local
reviewer claims and hashes are not cryptographic authentication.
"""

import json
import sqlite3
from dataclasses import dataclass, fields
from datetime import datetime, timezone
from decimal import Decimal
from pathlib import Path

from .schema import (
    ArtifactReference,
    CalculationScope,
    RunIdentity,
    TrainingStatus,
    boolean,
    integer,
    require,
    text,
)
from .settlement import SettlementDraft, SettlementLine, _canonical, _digest
from .shapley import _document, _revalidate
from .storage import MAX_UNITS, _run_key

VERSION = 1
APPLICATION_ID = 0x52565231
DECISIONS = ("accepted_nonpayable", "rejected_nonpayable")
IDENTITY_LIMITATION = "Reviewer ID is a local allowlist claim, not cryptographically authenticated identity."


class ReviewStoreError(ValueError):
    """Invalid, unsupported or corrupt review storage."""


class ReviewConflict(ReviewStoreError):
    """Request conflict or reconsideration/supersession not supported."""


def _json(raw):
    def pairs(items):
        result = {}
        for key, value in items:
            require(key not in result, "duplicate review JSON key")
            result[key] = value
        return result

    def invalid(value):
        raise ReviewStoreError("floating/nonfinite review JSON is forbidden")

    value = json.loads(
        raw, object_pairs_hook=pairs, parse_float=invalid, parse_constant=invalid
    )
    _canonical(value)
    return value


def _identity(data):
    require(
        type(data) is dict and set(data) == {f.name for f in fields(RunIdentity)},
        "invalid review run identity",
    )
    return RunIdentity(**{**data, "scope": CalculationScope(data["scope"])})


def decode_review_draft(candidate):
    """Parse the existing Step 12 format; no new calculation or source trust."""
    if type(candidate) is SettlementDraft:
        _revalidate(candidate)
        return candidate
    data = _json(candidate) if type(candidate) is str else candidate
    require(
        type(data) is dict and set(data) == {f.name for f in fields(SettlementDraft)},
        "unsupported draft fields/version",
    )
    _canonical(data)
    result = dict(data)
    result["identity"] = _identity(data["identity"])
    for name in (
        "run_reference",
        "configuration_reference",
        "terminal_reference",
        "selected_model",
        "stopping_reference",
    ):
        result[name] = (
            ArtifactReference(**data[name]) if data[name] is not None else None
        )
    require(
        type(data["precision"]) is str,
        "precision must retain exact decimal representation",
    )
    result["precision"] = Decimal(data["precision"])
    result["termination_reason"] = TrainingStatus(data["termination_reason"])
    result["executed_round_ids"] = tuple(data["executed_round_ids"])
    result["source_allocations"] = tuple(
        tuple(item) for item in data["source_allocations"]
    )
    result["round_evidence"] = tuple(
        (r, ArtifactReference(**ref)) for r, ref in data["round_evidence"]
    )
    result["verification_results"] = tuple(data["verification_results"])
    result["lines"] = tuple(
        SettlementLine(
            **{
                **line,
                "source_allocations": tuple(
                    tuple(item) for item in line["source_allocations"]
                ),
            }
        )
        for line in data["lines"]
    )
    draft = SettlementDraft(**result)
    require(
        draft.to_json() == _canonical(data),
        "draft representation changed during decoding",
    )
    return draft


@dataclass(frozen=True, slots=True)
class OfflineReviewer:
    reviewer_id: str
    can_accept: bool
    can_reject: bool

    def __post_init__(self):
        text(self.reviewer_id, "reviewer_id")
        boolean(self.can_accept, "can_accept")
        boolean(self.can_reject, "can_reject")


@dataclass(frozen=True, slots=True)
class ReviewPolicy:
    version: str
    reviewers: tuple[OfflineReviewer, ...]

    def __post_init__(self):
        text(self.version, "review-policy version")
        require(
            type(self.reviewers) is tuple
            and all(type(p) is OfflineReviewer for p in self.reviewers),
            "invalid reviewer configuration",
        )
        for reviewer in self.reviewers:
            reviewer.__post_init__()
        ids = tuple(p.reviewer_id for p in self.reviewers)
        require(len(ids) == len(set(ids)), "duplicate reviewer ID")
        object.__setattr__(
            self,
            "reviewers",
            tuple(sorted(self.reviewers, key=lambda p: p.reviewer_id)),
        )

    def permits(self, reviewer_id, decision):
        return (
            any(
                p.reviewer_id == reviewer_id
                and (
                    p.can_accept if decision == "accepted_nonpayable" else p.can_reject
                )
                for p in self.reviewers
            )
            and decision in DECISIONS
        )

    @property
    def content_sha256(self):
        return _digest(_document(self))


@dataclass(frozen=True, slots=True)
class ReviewAction:
    request_id: str
    identity: RunIdentity
    reviewer_id: str
    decision: str
    confirmed_draft_sha256: str
    confirmed_total_units: int
    intent: str
    note: str

    def __post_init__(self):
        for value in (self.request_id, self.reviewer_id, self.note):
            text(value, "review action text")
        require(type(self.identity) is RunIdentity, "explicit run identity required")
        self.identity.__post_init__()
        require(
            self.identity.scope is CalculationScope.SIMULATION,
            "only nonpayable selected-policy simulation reviews supported",
        )
        require(
            self.decision in DECISIONS and type(self.decision) is str,
            "explicit supported decision required",
        )
        expected = (
            "accept_exact_nonpayable_draft"
            if self.decision == "accepted_nonpayable"
            else "reject_exact_nonpayable_draft"
        )
        require(
            type(self.intent) is str and self.intent == expected,
            "explicit exact-draft review intent required",
        )
        ArtifactReference("draft.json", self.confirmed_draft_sha256)
        integer(self.confirmed_total_units, "confirmed_total_units")
        require(
            self.confirmed_total_units <= MAX_UNITS,
            "confirmed total exceeds signed 64-bit range",
        )


def request_hash(action, policy, draft):
    return _digest(
        {
            "action": _document(action),
            "policy": _document(policy),
            "draft": draft.to_dict(),
        }
    )


def _utc_now():
    return (
        datetime.now(timezone.utc)
        .isoformat(timespec="microseconds")
        .replace("+00:00", "Z")
    )


@dataclass(frozen=True, slots=True)
class ReviewRecord:
    action: ReviewAction
    policy: ReviewPolicy
    draft_json: str
    decision_utc: str
    source_verified_at_recording: bool = True
    nonpayable: bool = True
    payment_authorized: bool = False
    reviewer_authenticated: bool = False
    identity_limitation: str = IDENTITY_LIMITATION
    schema_version: str = "offline_review_v1"

    def __post_init__(self):
        require(
            type(self.action) is ReviewAction and type(self.policy) is ReviewPolicy,
            "invalid review record",
        )
        self.action.__post_init__()
        self.policy.__post_init__()
        require(
            self.policy.permits(self.action.reviewer_id, self.action.decision),
            "reviewer not allowed by recorded review policy",
        )
        draft = decode_review_draft(self.draft_json)
        require(
            draft.to_json() == self.draft_json
            and draft.identity == self.action.identity
            and draft.content_sha256 == self.action.confirmed_draft_sha256
            and draft.total_allocated_units == self.action.confirmed_total_units,
            "review confirmation differs from exact draft",
        )
        text(self.decision_utc, "decision_utc")
        instant = datetime.fromisoformat(self.decision_utc.replace("Z", "+00:00"))
        require(
            self.decision_utc.endswith("Z")
            and instant.tzinfo is not None
            and instant.isoformat(timespec="microseconds").replace("+00:00", "Z")
            == self.decision_utc,
            "decision timestamp must be canonical UTC",
        )
        require(
            self.source_verified_at_recording is True
            and self.nonpayable is True
            and self.payment_authorized is False
            and self.reviewer_authenticated is False
            and self.identity_limitation == IDENTITY_LIMITATION
            and self.schema_version == "offline_review_v1",
            "review cannot create authentication or payment authority",
        )

    @property
    def draft(self):
        return decode_review_draft(self.draft_json)

    @property
    def record_id(self):
        return request_hash(self.action, self.policy, self.draft)

    @property
    def audit_event_id(self):
        return _digest([self.record_id, "decision_recorded"])

    def to_dict(self):
        return _document(self)

    @property
    def content_sha256(self):
        return _digest(self.to_dict())


def _decode_record(raw):
    data = _json(raw)
    require(
        type(data) is dict and set(data) == {f.name for f in fields(ReviewRecord)},
        "invalid review record fields/version",
    )
    action_data = dict(data["action"])
    require(
        set(action_data) == {f.name for f in fields(ReviewAction)},
        "invalid review action fields",
    )
    action_data["identity"] = _identity(action_data["identity"])
    policy_data = data["policy"]
    require(set(policy_data) == {"version", "reviewers"}, "invalid policy fields")
    policy = ReviewPolicy(
        policy_data["version"],
        tuple(OfflineReviewer(**p) for p in policy_data["reviewers"]),
    )
    record = ReviewRecord(
        **{**data, "action": ReviewAction(**action_data), "policy": policy}
    )
    require(
        _canonical(record.to_dict()) == raw, "noncanonical review record serialization"
    )
    return record


_SCHEMA = [
    "CREATE TABLE decisions (request_id TEXT PRIMARY KEY, record_id TEXT NOT NULL UNIQUE, run_key TEXT NOT NULL UNIQUE, experiment_id TEXT NOT NULL, run_id TEXT NOT NULL, policy_version TEXT NOT NULL, scope TEXT NOT NULL CHECK(scope='simulation'), reviewer_id TEXT NOT NULL, decision TEXT NOT NULL CHECK(decision IN ('accepted_nonpayable','rejected_nonpayable')), draft_sha256 TEXT NOT NULL, review_policy_sha256 TEXT NOT NULL, source_snapshot_sha256 TEXT NOT NULL, total_units INTEGER NOT NULL CHECK(typeof(total_units)='integer' AND total_units>=0), decision_utc TEXT NOT NULL, payload TEXT NOT NULL, content_sha256 TEXT NOT NULL, nonpayable INTEGER NOT NULL CHECK(nonpayable=1))",
    "CREATE TABLE audit_events (event_id TEXT PRIMARY KEY, request_id TEXT NOT NULL, record_id TEXT REFERENCES decisions(record_id), kind TEXT NOT NULL, detail TEXT NOT NULL, content_sha256 TEXT, occurred_utc TEXT NOT NULL)",
]
for _table in ("decisions", "audit_events"):
    for _op in ("UPDATE", "DELETE"):
        _SCHEMA.append(
            f"CREATE TRIGGER {_table}_{_op.lower()} BEFORE {_op} ON {_table} BEGIN SELECT RAISE(ABORT,'immutable review event'); END"
        )


def _signature(connection):
    return tuple(
        connection.execute(
            "SELECT type,name,sql FROM sqlite_master WHERE sql IS NOT NULL AND name NOT LIKE 'sqlite_%' ORDER BY type,name"
        )
    )


def _expected_schema():
    connection = sqlite3.connect(":memory:")
    try:
        for sql in _SCHEMA:
            connection.execute(sql)
        return _signature(connection)
    finally:
        connection.close()


class ReviewStore:
    """One connection per thread. No mutable decision or source ledger writes."""

    def __init__(self, path, *, timeout=10.0, read_only=False):
        self.path = Path(path)
        boolean(read_only, "read_only")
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
                require(
                    self._connection.execute("PRAGMA user_version").fetchone()[0]
                    == VERSION
                    and self._connection.execute("PRAGMA application_id").fetchone()[0]
                    == APPLICATION_ID
                    and _signature(self._connection) == _expected_schema()
                    and self._connection.execute("PRAGMA foreign_key_check").fetchone()
                    is None,
                    "unsupported or corrupt read-only review store",
                )
            except BaseException as exc:
                self._connection.close()
                if not isinstance(exc, Exception):
                    raise
                raise ReviewStoreError(
                    "cannot verify read-only review integrity"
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
            if version == 0 and app == 0 and not _signature(self._connection):
                for sql in _SCHEMA:
                    self._connection.execute(sql)
                self._connection.execute(f"PRAGMA user_version={VERSION}")
                self._connection.execute(f"PRAGMA application_id={APPLICATION_ID}")
            else:
                require(
                    version == VERSION
                    and app == APPLICATION_ID
                    and _signature(self._connection) == _expected_schema(),
                    "incompatible review schema/version",
                )
            self._connection.execute("COMMIT")
            self._connection.execute("PRAGMA journal_mode=WAL")
            self._connection.execute("PRAGMA synchronous=FULL")
            require(
                self._connection.execute("PRAGMA foreign_key_check").fetchone() is None,
                "review foreign key corruption",
            )
        except BaseException as exc:
            if self._connection.in_transaction:
                self._connection.execute("ROLLBACK")
            self._connection.close()
            raise ReviewStoreError(f"cannot open review store: {exc}") from exc

    def close(self):
        self._connection.close()

    def __enter__(self):
        return self

    def __exit__(self, *args):
        self.close()

    def _row(self, record):
        action, draft = record.action, record.draft
        return (
            action.request_id,
            record.record_id,
            _run_key(action.identity),
            action.identity.experiment_id,
            action.identity.run_id,
            action.identity.policy_version,
            action.identity.scope.value,
            action.reviewer_id,
            action.decision,
            action.confirmed_draft_sha256,
            record.policy.content_sha256,
            draft.ledger_snapshot_sha256,
            action.confirmed_total_units,
            record.decision_utc,
            _canonical(record.to_dict()),
            record.content_sha256,
            1,
        )

    def get(self, request_id):
        text(request_id, "request_id")
        try:
            row = self._connection.execute(
                "SELECT * FROM decisions WHERE request_id=?", (request_id,)
            ).fetchone()
            if row is None:
                return None
            record = _decode_record(row[14])
            require(
                row == self._row(record),
                "review record rows or content hash were modified",
            )
            audit = self._connection.execute(
                "SELECT request_id,record_id,kind,detail,content_sha256,occurred_utc FROM audit_events WHERE event_id=?",
                (record.audit_event_id,),
            ).fetchone()
            require(
                audit
                == (
                    request_id,
                    record.record_id,
                    "decision_recorded",
                    "Explicit nonpayable research review; no payment authority.",
                    record.content_sha256,
                    record.decision_utc,
                ),
                "review decision audit event is missing or modified",
            )
            return record
        except Exception as exc:
            raise ReviewStoreError(
                f"review record failed integrity checks: {exc}"
            ) from exc

    def list_reviews(self, identity):
        _revalidate(identity)
        rows = self._connection.execute(
            "SELECT request_id FROM decisions WHERE run_key=? ORDER BY request_id",
            (_run_key(identity),),
        ).fetchall()
        result = tuple(self.get(r[0]) for r in rows)
        require(
            all(r.action.identity == identity for r in result),
            "review belongs to a different run/policy/seed",
        )
        return result

    def audit_events(self):
        return tuple(
            self._connection.execute("SELECT * FROM audit_events ORDER BY event_id")
        )

    def blocked(self, request_id, detail):
        text(request_id, "request_id")
        text(detail, "detail")
        event_id = _digest(["review_blocked", request_id, detail])
        self._connection.execute(
            "INSERT OR IGNORE INTO audit_events VALUES(?,?,?,?,?,?,?)",
            (event_id, request_id, None, "review_blocked", detail, None, _utc_now()),
        )

    def _insert_audit(self, record):
        self._connection.execute(
            "INSERT INTO audit_events VALUES(?,?,?,?,?,?,?)",
            (
                record.audit_event_id,
                record.action.request_id,
                record.record_id,
                "decision_recorded",
                "Explicit nonpayable research review; no payment authority.",
                record.content_sha256,
                record.decision_utc,
            ),
        )

    def record_verified(self, action, policy, draft):
        """Trusted workflow boundary: approval.py must freshly verify sources first."""
        require(
            type(action) is ReviewAction
            and type(policy) is ReviewPolicy
            and type(draft) is SettlementDraft,
            "invalid review submission",
        )
        _revalidate((action, policy, draft))
        fingerprint = request_hash(action, policy, draft)
        try:
            self._connection.execute("BEGIN IMMEDIATE")
            existing = self.get(action.request_id)
            if existing is not None:
                if existing.record_id != fingerprint:
                    raise ReviewConflict(
                        "request ID already has different immutable content"
                    )
                self._connection.execute("COMMIT")
                return existing
            previous = self._connection.execute(
                "SELECT request_id FROM decisions WHERE run_key=?",
                (_run_key(action.identity),),
            ).fetchone()
            if previous:
                raise ReviewConflict(
                    "run already reviewed; reconsideration and supersession are not enabled"
                )
            record = ReviewRecord(action, policy, draft.to_json(), _utc_now())
            self._connection.execute(
                "INSERT INTO decisions VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
                self._row(record),
            )
            self._insert_audit(record)
            self.get(action.request_id)
            self._connection.execute("COMMIT")
            return record
        except BaseException as exc:
            if self._connection.in_transaction:
                self._connection.execute("ROLLBACK")
            if isinstance(exc, ReviewConflict):
                raise
            if isinstance(exc, (KeyboardInterrupt, SystemExit)):
                raise
            raise ReviewStoreError(f"review transaction rolled back: {exc}") from exc
