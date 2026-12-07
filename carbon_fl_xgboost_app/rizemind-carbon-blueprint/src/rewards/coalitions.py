"""Read-only V7 coalition reconstruction, without training or reward scoring."""

from dataclasses import dataclass
from enum import Enum
from itertools import combinations
from pathlib import Path

from .evidence import (
    _compatible,
    digest,
    document,
    json_bytes,
    model_metadata,
    read_json,
    read_reference,
    validate_round_evidence,
)
from .policy import RewardPolicy, load_policy, validate_policy
from .schema import (
    AGENCY_PARTITIONS,
    AgencyRegistry,
    ArtifactReference,
    RewardValidationError,
    RunIdentity,
    integer,
    record,
    require,
)

AGENCIES = tuple(a for a, _ in AGENCY_PARTITIONS)
COALITIONS = tuple(group for size in range(4) for group in combinations(AGENCIES, size))


class CoalitionStatus(Enum):
    VERIFIED = "verified"
    HELD = "held"


def canonical_members(members: tuple[str, ...]) -> tuple[str, ...]:
    require(type(members) is tuple, "coalition members must be a tuple")
    require(
        all(type(a) is str and a in AGENCIES for a in members),
        "unknown coalition agency",
    )
    require(len(set(members)) == len(members), "duplicate coalition agency")
    return tuple(a for a in AGENCIES if a in members)


@dataclass(frozen=True, slots=True)
class CoalitionModel:
    coalition_id: str
    agency_ids: tuple[str, ...]
    model: bytes
    model_sha256: str
    metadata_json: bytes

    def __post_init__(self):
        require(
            canonical_members(self.agency_ids) == self.agency_ids,
            "noncanonical coalition",
        )
        require(
            self.coalition_id == ("+".join(self.agency_ids) or "empty"),
            "incorrect coalition ID",
        )
        require(
            type(self.model) is bytes and digest(self.model) == self.model_sha256,
            "incorrect coalition model hash",
        )
        require(
            type(self.metadata_json) is bytes
            and read_json(self.metadata_json) == model_metadata(self.model),
            "incorrect coalition metadata",
        )

    @property
    def metadata(self) -> dict:
        """Return a fresh view; callers cannot mutate stored metadata."""
        return read_json(self.metadata_json)


@dataclass(frozen=True, slots=True)
class CoalitionReconstruction:
    identity: RunIdentity
    round_id: int
    run_reference: ArtifactReference
    evidence_reference: ArtifactReference
    policy_reference: ArtifactReference | None
    status: CoalitionStatus
    models: tuple[CoalitionModel, ...]
    verification_details: tuple[str, ...]
    failure_reason: str | None

    def __post_init__(self):
        record(self.identity, RunIdentity, "identity")
        integer(self.round_id, "round_id", 2)
        record(self.run_reference, ArtifactReference, "run_reference")
        record(self.evidence_reference, ArtifactReference, "evidence_reference")
        require(type(self.status) is CoalitionStatus, "invalid reconstruction status")
        require(
            type(self.models) is tuple and type(self.verification_details) is tuple,
            "reconstruction collections must be immutable",
        )
        if self.status is CoalitionStatus.VERIFIED:
            record(self.policy_reference, ArtifactReference, "policy_reference")
            require(
                all(type(m) is CoalitionModel for m in self.models)
                and len(self.models) == len(COALITIONS)
                and set(m.agency_ids for m in self.models) == set(COALITIONS),
                "verified reconstruction requires all eight canonical models",
            )
            require(
                self.failure_reason is None,
                "verified reconstruction cannot have failure reason",
            )
        else:
            require(
                not self.models and bool(self.failure_reason),
                "held reconstruction cannot expose accepted models",
            )


def build_coalition_model(
    starting_model: bytes,
    updates: tuple[tuple[str, bytes], ...],
    members: tuple[str, ...],
) -> CoalitionModel:
    """Low-level builder, not evidence authorization. Never retrains a model.

    Update arrival order is ignored. Only the existing V7 append function changes
    tree IDs and pointers. The empty coalition preserves original model bytes.
    """
    selected = canonical_members(members)
    require(type(updates) is tuple, "updates must be an immutable tuple")
    supplied = {}
    start_meta = model_metadata(starting_model)
    for item in updates:
        require(type(item) is tuple and len(item) == 2, "invalid update entry")
        agency, raw = item
        canonical_members((agency,))
        require(agency not in supplied, "duplicate agency update")
        _compatible(start_meta, model_metadata(raw), shared_start=True)
        supplied[agency] = raw
    require(all(a in supplied for a in selected), "missing selected agency update")
    from src.multiclass_fedxgb_bagging import _aggregate_multiclass_bagging

    raw = starting_model
    for agency in selected:
        raw = _aggregate_multiclass_bagging(raw, supplied[agency])
    metadata = model_metadata(raw)
    expected_trees = start_meta["num_trees"] + sum(
        model_metadata(supplied[a])["num_trees"] for a in selected
    )
    require(metadata["num_trees"] == expected_trees, "coalition tree count mismatch")
    _compatible(start_meta, metadata, shared_start=True)
    # V7 must preserve the complete starting prefix, not merely similar predictions.
    start_data, result_data = read_json(starting_model), read_json(raw)
    start_tree = start_data["learner"]["gradient_booster"]["model"]
    result_tree = result_data["learner"]["gradient_booster"]["model"]
    require(
        result_tree["trees"][: start_meta["num_trees"]] == start_tree["trees"],
        "coalition changed starting trees",
    )
    offset = start_meta["num_trees"]
    for agency in selected:
        trees = read_json(supplied[agency])["learner"]["gradient_booster"]["model"][
            "trees"
        ]
        for index, tree in enumerate(trees):
            require(
                result_tree["trees"][offset + index] == {**tree, "id": offset + index},
                "coalition changed or reordered submitted trees",
            )
        offset += len(trees)
    # Everything outside the append-controlled tree model must remain unchanged.
    del start_data["learner"]["gradient_booster"]["model"]
    del result_data["learner"]["gradient_booster"]["model"]
    require(start_data == result_data, "coalition changed starting model configuration")
    return CoalitionModel(
        "+".join(selected) or "empty", selected, raw, digest(raw), json_bytes(metadata)
    )


def reconstruct_coalitions(
    *,
    evidence_root: Path,
    identity: RunIdentity,
    registry: AgencyRegistry,
    round_id: int,
    expected_run_manifest_sha256: str,
    expected_round_manifest_sha256: str,
    policy: RewardPolicy | None = None,
) -> CoalitionReconstruction:
    """Return eight verified models or an explicit hold, using trusted hash pins.

    This API reads evidence/model files only. It does not open a validation or
    training dataset, compute metrics, call training, or publish model outputs.
    """
    record(identity, RunIdentity, "identity")
    record(registry, AgencyRegistry, "registry")
    integer(round_id, "round_id", 2)
    policy = (
        load_policy(
            Path(__file__).resolve().parents[2] / "reward_configs/adaptive_v1.json"
        )
        if policy is None
        else policy
    )
    validate_policy(policy)
    require(identity.policy_version == policy.policy_version, "policy version mismatch")
    run_ref = ArtifactReference("run_manifest.json", expected_run_manifest_sha256)
    evidence_ref = ArtifactReference(
        f"rounds/round_{round_id:06d}/manifest.json", expected_round_manifest_sha256
    )
    common = dict(
        identity=identity,
        round_id=round_id,
        run_reference=run_ref,
        evidence_reference=evidence_ref,
    )
    policy_ref = None
    try:
        evidence = validate_round_evidence(
            evidence_root,
            round_id,
            identity=identity,
            expected_run_manifest_sha256=run_ref.sha256,
            expected_round_manifest_sha256=evidence_ref.sha256,
        )
        root = Path(evidence_root)
        header = read_json(read_reference(root, run_ref))
        registry_ref = ArtifactReference(**header["references"]["registry.json"])
        require(
            read_json(read_reference(root, registry_ref)) == document(registry),
            "registry differs from pinned evidence",
        )
        policy_ref = ArtifactReference(**header["references"]["configuration.json"])
        require(
            read_json(read_reference(root, policy_ref))["reward_policy"]
            == document(policy),
            "policy differs from pinned evidence",
        )
        require(
            evidence.starting_model is not None
            and evidence.resulting_model is not None,
            "adaptive round requires starting and resulting model",
        )
        starting = read_reference(root, evidence.starting_model)
        updates = tuple(
            (u.agency_id, read_reference(root, u.artifact)) for u in evidence.updates
        )
        models = tuple(
            build_coalition_model(starting, updates, group) for group in COALITIONS
        )
        actual = read_reference(root, evidence.resulting_model)
        require(
            models[0].model == starting, "empty coalition differs from starting model"
        )
        require(
            models[-1].model == actual,
            "all-agency coalition differs from saved V7 global model",
        )
        require(
            models[-1].metadata == model_metadata(actual),
            "full coalition metadata mismatch",
        )
        return CoalitionReconstruction(
            **common,
            policy_reference=policy_ref,
            status=CoalitionStatus.VERIFIED,
            models=models,
            verification_details=(
                "trusted_manifest_hashes",
                "three_agency_step2_participation",
                "actual_previous_global_model",
                "empty_exact_bytes",
                "full_exact_bytes",
                "multiclass_metadata_and_starting_tree_prefix",
                "no_training_or_scoring",
            ),
            failure_reason=None,
        )
    except (RewardValidationError, OSError, KeyError, TypeError, ValueError) as exc:
        return CoalitionReconstruction(
            **common,
            policy_reference=policy_ref,
            status=CoalitionStatus.HELD,
            models=(),
            verification_details=(),
            failure_reason=f"Coalition reconstruction held: {exc}",
        )
