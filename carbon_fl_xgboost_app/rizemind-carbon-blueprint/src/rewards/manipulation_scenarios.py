"""Explicit synthetic cooperative games, not evidence of actual FL behaviour.

The confusion tables below are mathematical encodings of declared utilities,
not observed predictions. They let the existing exact attribution validator
check a complete game without changing its metric or trusting stale scores.
"""

from dataclasses import dataclass
from fractions import Fraction as F
from math import lcm

from .framework import (
    ExactLimits,
    FrameworkPolicy,
    Participant,
    ParticipantRegistry,
    Participation,
    RoundRequest,
    UtilityScore,
    UtilitySet,
    VerifiedRound,
    enumerate_coalitions,
    participant_ids,
)
from .metrics import EvaluationSpec
from .schema import (
    ArtifactReference,
    CalculationScope,
    IdentityEvidenceKind,
    RunIdentity,
    require,
    text,
)
from .settlement import _digest
from .shapley import _document, _revalidate


@dataclass(frozen=True, slots=True)
class SyntheticGame:
    scenario_id: str
    participant_ids: tuple[str, ...]
    utilities: tuple[tuple[tuple[str, ...], F], ...]
    assumptions: tuple[str, ...]
    limits: ExactLimits = ExactLimits()

    def __post_init__(self):
        text(self.scenario_id, "scenario ID")
        require(
            self.participant_ids == participant_ids(self.participant_ids),
            "canonical IDs required",
        )
        require(bool(self.participant_ids), "no completed game without participants")
        groups = enumerate_coalitions(self.participant_ids, self.limits)
        require(
            type(self.utilities) is tuple
            and tuple(g for g, _ in self.utilities) == groups,
            "complete canonical game required",
        )
        require(
            all(type(v) is F and -F(1, 2) <= v <= F(1, 2) for _, v in self.utilities),
            "synthetic Macro-F1 encoding requires exact utilities in [-1/2,1/2]",
        )
        require(self.utilities[0][1] == 0, "empty utility must be zero")
        require(
            type(self.assumptions) is tuple and bool(self.assumptions),
            "declare modeling assumptions",
        )
        for item in self.assumptions:
            text(item, "assumption")

    @property
    def content_sha256(self):
        return _digest(_document(self))


def additive_game(
    weights, *, scenario_id="additive", interactions=(), limits=ExactLimits()
):
    """Interactions are unanimity terms: active only if every member is present."""
    require(type(weights) is tuple, "immutable participant weights required")
    ids = participant_ids(tuple(p for p, _ in weights))
    groups = enumerate_coalitions(ids, limits)  # Check limits before exponential work.
    require(all(type(v) is F for _, v in weights), "exact Fraction weights required")
    require(type(interactions) is tuple, "immutable interactions required")
    for members, value in interactions:
        require(
            members == participant_ids(members)
            and bool(members)
            and set(members) <= set(ids),
            "invalid interaction membership",
        )
        require(type(value) is F, "exact interaction required")
    values = tuple(
        (
            g,
            sum((v for p, v in weights if p in g), F())
            + sum((v for members, v in interactions if set(members) <= set(g)), F()),
        )
        for g in groups
    )
    return SyntheticGame(
        scenario_id,
        ids,
        values,
        (
            "Additive participant effects plus declared unanimity interactions; no FL model was trained.",
        ),
        limits,
    )


def split_identity(game, owner, aliases):
    """Fractional substitutes: k/m aliases supply k/m of the owner's marginal.

    Every other coalition's value is retained. The full game's value is exactly
    conserved. This is one explicit economic model, not a claim about real updates.
    """
    require(type(game) is SyntheticGame, "synthetic game required")
    _revalidate(game)
    require(owner in game.participant_ids, "unknown economic owner")
    aliases = participant_ids(aliases)
    require(
        len(aliases) >= 2 and not set(aliases) & set(game.participant_ids),
        "fresh distinct aliases required",
    )
    ids = participant_ids(
        tuple(p for p in game.participant_ids if p != owner) + aliases
    )
    groups = enumerate_coalitions(ids, game.limits)
    values = dict(game.utilities)
    expanded = []
    for group in groups:
        others = tuple(p for p in group if p not in aliases)
        with_owner = participant_ids(others + (owner,))
        fraction = F(sum(p in group for p in aliases), len(aliases))
        expanded.append(
            (group, values[others] + fraction * (values[with_owner] - values[others]))
        )
    return SyntheticGame(
        game.scenario_id + "/split",
        ids,
        tuple(expanded),
        game.assumptions
        + (
            "Aliases are fractional substitutes for one owner; full utility conserved; independent ownership is NOT verified.",
        ),
        game.limits,
    )


def synthetic_utilities(game, *, basic_excluded=(), bonus_denied=()):
    """Build clearly simulated framework records; never real training evidence."""
    require(type(game) is SyntheticGame, "synthetic game required")
    _revalidate(game)
    require(
        set(basic_excluded) <= set(game.participant_ids)
        and set(bonus_denied) <= set(game.participant_ids),
        "unknown eligibility participant",
    )
    identity = RunIdentity(
        "synthetic_manipulation",
        game.content_sha256,
        "adaptive_v1",
        CalculationScope.SIMULATION,
    )
    registry = ParticipantRegistry(
        identity,
        "synthetic_registry_v1",
        tuple(
            Participant(p, "simulated:" + p, p, "client:" + p)
            for p in game.participant_ids
        ),
    )
    ref = ArtifactReference("synthetic/game.json", game.content_sha256)
    request = RoundRequest(
        identity, 2, registry, FrameworkPolicy(), "synthetic_game_v1", ref, ref
    )
    decisions = tuple(
        Participation(
            identity,
            2,
            registry.registry_version,
            p,
            "simulated:" + p,
            IdentityEvidenceKind.SIMULATED,
            ref,
            ref,
            True,
            p not in basic_excluded,
            bonus_allowed=p not in bonus_denied,
        )
        for p in registry.ids
    )
    evidence = VerifiedRound(request, ref, ref, decisions)
    denominator = lcm(*((F(1, 2) + v).denominator for _, v in game.utilities))
    scores = []
    for members, utility in game.utilities:
        correct = int((F(1, 2) + utility) * denominator)
        counts = ((correct, denominator - correct), (denominator - correct, correct))
        scores.append(UtilityScore(members, ref, F(1, 2) + utility, utility, counts))
    return UtilitySet(
        evidence,
        EvaluationSpec("macro_f1", (0, 1)),
        ref,
        ref,
        game.content_sha256,
        tuple(scores),
        game.limits,
    )


SCENARIO_CATALOG = (
    (
        "identity_split",
        "participant",
        "Register distinct identities under shared hidden ownership",
        "Independent beneficial-owner authentication is absent.",
    ),
    (
        "duplicate_replay",
        "external_caller",
        "Replay registrations, submissions or finalized allocations",
        "A permitted retry is not itself evidence of malicious intent.",
    ),
    (
        "nonproductive",
        "participant",
        "Submit valid zero/negative-benefit updates",
        "Basic payment is intentional; nonpositive benefit does not prove fraud.",
    ),
    (
        "repeated_nonpositive",
        "participant",
        "Repeat accepted nonproductive participation",
        "History is descriptive; no automatic penalty.",
    ),
    (
        "validation_gaming",
        "participant_or_controller",
        "Overfit validation or alter trusted validation references",
        "Hashes detect mismatches, not statistical overfitting or a fully compromised controller.",
    ),
    (
        "collusion",
        "participant",
        "Coordinate contribution interactions",
        "Genuine useful collaboration is not proof of fraud.",
    ),
    (
        "missing_late",
        "participant",
        "Submit missing, late or wrong-round evidence",
        "Lateness requires adapter deadline evidence; generic round IDs alone do not prove timing.",
    ),
    (
        "duplicate_accumulation",
        "external_caller",
        "Replay finalized allocations across imports/restarts",
        "SQLite integrity assumes trusted database administration.",
    ),
    (
        "premature_settlement",
        "external_caller",
        "Request drafts before verified success and full reward coverage",
        "Completion depends on the trusted adapter/controller boundary.",
    ),
    (
        "conflicting_review",
        "external_caller",
        "Replay or alter explicit offline decisions",
        "Allowlisted reviewer IDs are local claims, not cryptographic authentication.",
    ),
    (
        "wallet_substitution",
        "external_caller",
        "Inject unsupported recipient fields",
        "Actual wallet binding and payment execution are absent and untested.",
    ),
    (
        "tiny_positive",
        "participant",
        "Activate positive-score budget with tiny measured benefit",
        "Version 1 deliberately has no minimum-benefit threshold.",
    ),
    (
        "rounding_sensitivity",
        "participant",
        "Exploit smallest-unit rank distinctions",
        "A rank correlation can reflect rounding rather than meaningful alignment.",
    ),
    (
        "stale_evidence",
        "controller_or_caller",
        "Alter evidence or reuse stale trusted results",
        "Integrity mismatch detection is not independent source authenticity.",
    ),
)
