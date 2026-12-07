"""Explicit offline research review; no payment authorization or execution.

Draft preparation and source revalidation remain Step 12 responsibilities.
Review events live in a different SQLite file from finalized rewards. Sources
and separate databases are not atomically frozen together: every recorded
decision is checked again immediately, and on each subsequent consultation.
"""

from dataclasses import dataclass

from .review_storage import (
    IDENTITY_LIMITATION,
    OfflineReviewer,
    ReviewAction,
    ReviewConflict,
    ReviewPolicy,
    ReviewRecord,
    ReviewStore,
    decode_review_draft,
    request_hash,
)
from .schema import RunIdentity, require
from .settlement import prepare_settlement, validate_settlement_draft
from .shapley import _revalidate

__all__ = [
    "OfflineReviewer",
    "ReviewAction",
    "ReviewPolicy",
    "ReviewRecord",
    "ReviewStore",
    "ReviewOutcome",
    "prepare_review",
    "submit_review",
    "inspect_review",
]


@dataclass(frozen=True, slots=True)
class ReviewOutcome:
    record: ReviewRecord | None
    verification_status: str
    source_freshness: str
    reason_codes: tuple[str, ...]
    messages: tuple[str, ...]
    nonpayable: bool = True
    payment_authorized: bool = False
    identity_limitation: str = IDENTITY_LIMITATION

    def __post_init__(self):
        require(
            self.verification_status
            in ("verified_current", "historical_not_current", "held", "conflict"),
            "invalid review verification status",
        )
        require(
            self.source_freshness in ("current", "not_current", "unverified"),
            "invalid source freshness",
        )
        require(
            type(self.reason_codes) is tuple and type(self.messages) is tuple,
            "review outcome must be immutable",
        )
        require(
            self.nonpayable is True
            and self.payment_authorized is False
            and self.identity_limitation == IDENTITY_LIMITATION,
            "review never authorizes payment",
        )
        if self.verification_status == "verified_current":
            require(
                type(self.record) is ReviewRecord
                and self.source_freshness == "current",
                "current review requires a verified historical record",
            )

    @property
    def accepted_for_offline_research(self):
        return (
            self.verification_status == "verified_current"
            and self.source_freshness == "current"
            and self.record is not None
            and self.record.action.decision == "accepted_nonpayable"
        )


def prepare_review(ledger, identity, adapter, *, terminal_reference=None):
    """Present Step 12's draft and completion details. Never writes a decision."""
    return prepare_settlement(
        ledger, identity, adapter, terminal_reference=terminal_reference
    )


def inspect_review(
    review_store, request_id, ledger, identity, adapter, *, terminal_reference=None
):
    """Retrieve immutable history and freshly check whether it is still current.

    Not current includes changed or unavailable supporting evidence. Historical
    acceptance/rejection and its timestamp are never updated to reflect this.
    """
    record = None
    try:
        require(type(identity) is RunIdentity, "explicit run identity required")
        _revalidate(identity)
        found = review_store.get(request_id)
        require(found is not None, "review request not found")
        require(
            found.action.identity == identity,
            "review belongs to another experiment/run/policy/scope/seed",
        )
        record = found
        current = validate_settlement_draft(
            record.draft_json,
            ledger,
            identity,
            adapter,
            terminal_reference=terminal_reference,
        )
        if current.draft is None:
            return ReviewOutcome(
                record,
                "historical_not_current",
                "not_current",
                ("historical_review_not_current",) + current.reason_codes,
                current.messages,
            )
        require(
            current.draft.content_sha256 == record.action.confirmed_draft_sha256,
            "historical review draft hash mismatch",
        )
        return ReviewOutcome(
            record,
            "verified_current",
            "current",
            ("source_verified_current", "nonpayable_review"),
            (
                "Historical research decision matches current verified sources; no payment authority.",
            ),
        )
    except Exception as exc:
        return ReviewOutcome(
            record,
            "held",
            "unverified",
            ("review_verification_failed",),
            (str(exc) or type(exc).__name__,),
        )


def _blocked(store, action, detail):
    # A failed audit write cannot turn a blocked operation into an acceptance.
    try:
        if type(action) is ReviewAction:
            store.blocked(action.request_id, detail)
    except Exception:
        pass


def submit_review(
    review_store, ledger, adapter, *, action, policy, candidate, terminal_reference=None
):
    """Record only an explicit, allowlisted, exact-draft research decision.

    Identical retries consult the stored event and recheck its current sources.
    A stale retry returns historical-not-current, never a new acceptance.
    """
    existing = None
    try:
        require(
            type(action) is ReviewAction and type(policy) is ReviewPolicy,
            "explicit review action and policy are required",
        )
        _revalidate((action, policy))
        require(
            policy.permits(action.reviewer_id, action.decision),
            "unknown or unauthorized offline reviewer claim",
        )
        require(
            review_store.path.resolve() != ledger.path.resolve(),
            "review store must be separate from the reward ledger",
        )
        draft = decode_review_draft(candidate)
        require(
            draft.identity == action.identity,
            "review action belongs to another draft run/policy/scope",
        )
        require(
            draft.content_sha256 == action.confirmed_draft_sha256
            and draft.total_allocated_units == action.confirmed_total_units,
            "explicit confirmation does not match full draft hash and exact amount",
        )
        existing = review_store.get(action.request_id)
        if existing is not None:
            if existing.record_id != request_hash(action, policy, draft):
                raise ReviewConflict(
                    "review request ID reused with conflicting immutable content"
                )
            return inspect_review(
                review_store,
                action.request_id,
                ledger,
                action.identity,
                adapter,
                terminal_reference=terminal_reference,
            )
        verified = validate_settlement_draft(
            draft,
            ledger,
            action.identity,
            adapter,
            terminal_reference=terminal_reference,
        )
        if verified.draft is None:
            _blocked(
                review_store,
                action,
                "Source validation refused review: " + ",".join(verified.reason_codes),
            )
            return ReviewOutcome(
                None,
                "held",
                "not_current",
                ("review_source_invalid",) + verified.reason_codes,
                verified.messages,
            )
        record = review_store.record_verified(action, policy, verified.draft)
        result = inspect_review(
            review_store,
            record.action.request_id,
            ledger,
            action.identity,
            adapter,
            terminal_reference=terminal_reference,
        )
        if result.source_freshness != "current":
            _blocked(
                review_store,
                action,
                "Sources changed or could not be verified immediately after recording.",
            )
        return result
    except ReviewConflict as exc:
        _blocked(review_store, action, str(exc))
        return ReviewOutcome(
            existing, "conflict", "unverified", ("review_conflict",), (str(exc),)
        )
    except Exception as exc:
        _blocked(review_store, action, str(exc) or type(exc).__name__)
        return ReviewOutcome(
            None,
            "held",
            "unverified",
            ("review_not_recorded",),
            (str(exc) or type(exc).__name__,),
        )
