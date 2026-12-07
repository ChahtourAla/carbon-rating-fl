"""Offline round evidence: exact model bytes, checked references, staged commits.

Hashes establish consistency with a pinned manifest, not honest training or real
identity. No training records are copied and no coalition/reward is calculated.
"""

from __future__ import annotations

import hashlib
import importlib.metadata
import json
import math
import os
import platform
import uuid
from dataclasses import dataclass, fields, is_dataclass
from decimal import Decimal
from enum import Enum
from pathlib import Path, PurePosixPath

from .capture_diagnostics import commit_event, evidence_file, evidence_read_bytes
from .local_filesystem import native_path
from .registry import (
    ParticipationCheckStatus,
    ReplayParticipationEvidence,
    SubmittedUpdate,
    check_round_participation,
)
from .schema import (
    AGENCY_PARTITIONS,
    AgencyRegistration,
    AgencyRegistry,
    ArtifactReference,
    IdentityEvidenceKind,
    RewardValidationError,
    RoundEvidence,
    RunIdentity,
    UpdateReference,
    agency_partition,
    integer,
    record,
    require,
)


def json_bytes(value: object) -> bytes:
    """Canonical JSON for deterministic evidence; no time-dependent fields."""

    def convert(item):
        if is_dataclass(item):
            return {f.name: convert(getattr(item, f.name)) for f in fields(item)}
        if isinstance(item, Enum):
            return item.value
        if isinstance(item, Decimal):
            return str(item)
        if isinstance(item, (tuple, list)):
            return [convert(v) for v in item]
        if isinstance(item, dict):
            return {k: convert(v) for k, v in item.items()}
        return item

    return (
        json.dumps(convert(value), sort_keys=True, indent=2, allow_nan=False) + "\n"
    ).encode("utf-8")


def digest(raw: bytes) -> str:
    return hashlib.sha256(raw).hexdigest()


def document(value: object):
    return json.loads(json_bytes(value))


def _object(pairs):
    result = {}
    for key, value in pairs:
        require(key not in result, "duplicate JSON key in evidence")
        result[key] = value
    return result


def _invalid_constant(value):
    raise RewardValidationError(f"nonfinite JSON constant: {value}")


def read_json(raw: bytes):
    try:
        return json.loads(
            raw, object_pairs_hook=_object, parse_constant=_invalid_constant
        )
    except (ValueError, UnicodeError) as exc:
        raise RewardValidationError("invalid evidence JSON") from exc


def safe_path(root: Path, relative: str) -> Path:
    """Reject traversal, absolute paths, links, junctions, and alternate streams."""
    ArtifactReference(relative, "0" * 64)
    require(
        relative == PurePosixPath(relative).as_posix() and "\\" not in relative,
        "evidence paths must be normalized forward-slash paths",
    )
    root = Path(root).resolve()
    candidate = root / relative
    require(candidate.resolve().is_relative_to(root), "evidence path escapes its root")
    current = root
    for component in PurePosixPath(relative).parts:
        current = current / component
        require(
            not native_path(current).is_symlink()
            and not native_path(current).is_junction(),
            "evidence paths cannot follow links or junctions",
        )
    return candidate


def _write_new(root: Path, relative: str, raw: bytes) -> ArtifactReference:
    path = safe_path(root, relative)
    require(
        not native_path(path).exists(),
        "evidence files are immutable; choose a fresh output directory",
    )
    native_path(path.parent).mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(".w_" + uuid.uuid4().hex[:12] + ".tmp")
    with evidence_file(temporary, "xb", "_write_new") as handle:
        handle.write(raw)
        handle.flush()
        os.fsync(handle.fileno())
    os.replace(native_path(temporary), native_path(path))
    return ArtifactReference(relative, digest(raw))


def _write_state(root: Path, relative: str, value: dict) -> None:
    path = safe_path(root, relative)
    native_path(path.parent).mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(".s_" + uuid.uuid4().hex[:12] + ".tmp")
    with evidence_file(temporary, "xb", "_write_state") as handle:
        handle.write(json_bytes(value))
        handle.flush()
        os.fsync(handle.fileno())
    os.replace(native_path(temporary), native_path(path))


def read_reference(root: Path, reference: ArtifactReference) -> bytes:
    record(reference, ArtifactReference, "artifact reference")
    path = safe_path(root, reference.path)
    require(native_path(path).is_file(), f"missing evidence file: {reference.path}")
    raw = evidence_read_bytes(path, "read_reference")
    require(
        digest(raw) == reference.sha256, f"evidence hash mismatch: {reference.path}"
    )
    return raw


def _reference(data) -> ArtifactReference:
    require(
        type(data) is dict and set(data) == {"path", "sha256"},
        "invalid evidence reference",
    )
    return ArtifactReference(**data)


def runtime_provenance() -> dict:
    src = Path(__file__).resolve().parents[1]
    names = ("flwr", "xgboost", "numpy", "pandas", "scikit-learn", "joblib", "rizemind")
    return {
        "python": platform.python_version(),
        "platform": platform.platform(),
        "versions": {name: importlib.metadata.version(name) for name in names},
        "source_sha256": {
            p.relative_to(src.parent).as_posix(): digest(p.read_bytes())
            for p in sorted(src.rglob("*.py"))
        },
    }


def model_metadata(raw: bytes) -> dict:
    """Validate supported V7 multiclass tree groups without changing any bytes."""
    require(type(raw) is bytes and bool(raw), "model must contain nonempty JSON bytes")
    import xgboost as xgb

    try:
        data = read_json(raw)

        def finite_values(value):
            if isinstance(value, dict):
                return all(finite_values(v) for v in value.values())
            if isinstance(value, list):
                return all(finite_values(v) for v in value)
            return not isinstance(value, float) or math.isfinite(value)

        require(finite_values(data), "nonfinite model values")
        require(
            data["version"] == [3, 1, 3], "unsupported XGBoost serialization version"
        )
        learner = data["learner"]
        params = learner["learner_model_param"]
        booster = learner["gradient_booster"]
        model = booster["model"]
        count = int(model["gbtree_model_param"]["num_trees"])
        pointers = model["iteration_indptr"]
        classes = int(params["num_class"])
        features = int(params["num_feature"])
        require(
            booster["name"] == "gbtree"
            and learner["objective"]["name"] == "multi:softprob"
            and classes == 3
            and features > 0
            and int(params["num_target"]) == 1,
            "unsupported V7 model metadata",
        )
        require(
            count > 0 and len(model["trees"]) == len(model["tree_info"]) == count,
            "inconsistent XGBoost tree arrays",
        )
        require(
            pointers == list(range(0, count + 1, 3)) and count % 3 == 0,
            "unsupported or incomplete multiclass iteration groups",
        )
        require(
            model["tree_info"] == [0, 1, 2] * (count // 3), "invalid class tree groups"
        )
        require(
            [tree["id"] for tree in model["trees"]] == list(range(count)),
            "invalid tree IDs",
        )
        base = json.loads(params["base_score"])
        require(
            type(base) is list
            and len(base) == 3
            and all(math.isfinite(float(v)) for v in base),
            "unsupported multiclass starting score",
        )
        loaded = xgb.Booster()
        loaded.load_model(bytearray(raw))
        require(
            loaded.num_features() == features
            and loaded.num_boosted_rounds() == len(pointers) - 1,
            "loaded model disagrees with its tree metadata",
        )
        return {
            "booster": "gbtree",
            "objective": "multi:softprob",
            "num_class": classes,
            "num_feature": features,
            "num_target": 1,
            "num_trees": count,
            "iteration_indptr": pointers,
            "tree_info": model["tree_info"],
            "base_score": params["base_score"],
            "feature_names": learner.get("feature_names", []),
            "feature_types": learner.get("feature_types", []),
            "xgboost_format_version": data["version"],
        }
    except (KeyError, TypeError, ValueError, xgb.core.XGBoostError) as exc:
        raise RewardValidationError("invalid or unsupported V7 model") from exc


def _compatible(left: dict, right: dict, *, shared_start: bool = False) -> None:
    keys = (
        "booster",
        "objective",
        "num_class",
        "num_feature",
        "num_target",
        "feature_names",
        "feature_types",
    )
    require(
        all(left[k] == right[k] for k in keys),
        "incompatible update and starting-model metadata",
    )
    if shared_start:
        require(
            left["base_score"] == right["base_score"],
            "later-round update changed the starting score",
        )


@dataclass(frozen=True, slots=True)
class ObservedUpdate:
    """Controller observation of one actual client.fit return, not client claims."""

    agency_id: str
    partition_id: int
    raw_model: bytes
    transport_payload: bytes
    num_examples: int

    def __post_init__(self):
        agency_partition(self.agency_id, self.partition_id)
        integer(self.num_examples, "num_examples", 1)
        require(
            type(self.raw_model) is bytes and type(self.transport_payload) is bytes,
            "observed update must preserve immutable submitted bytes",
        )


class EvidenceStore:
    """Fresh per-run store. A round becomes visible only after verified rename."""

    def __init__(
        self,
        root: Path,
        *,
        identity: RunIdentity,
        registry: AgencyRegistry,
        configuration: dict,
        input_references: dict,
        provenance: dict,
    ):
        record(identity, RunIdentity, "identity")
        record(registry, AgencyRegistry, "registry")
        root = Path(root)
        require(
            not native_path(root).exists() and not native_path(root).is_symlink(),
            "output must be a fresh directory",
        )
        native_path(root).mkdir(parents=True, exist_ok=False)
        self.root = root.resolve()
        self.identity, self.registry = identity, registry
        self.configuration = read_json(json_bytes(configuration))
        self.completed: list[ArtifactReference] = []
        self.active = None
        self.common = {}
        for name, value in (
            ("registry.json", registry),
            ("configuration.json", configuration),
            ("input_references.json", input_references),
            ("provenance.json", provenance),
        ):
            self.common[name] = _write_new(self.root, name, json_bytes(value))
        header = {
            "schema_version": "reward_run_evidence_v1",
            "identity": document(identity),
            "references": document(self.common),
            "evidence_origin": "offline_simulated_replay",
            "blockchain_execution": False,
        }
        self.manifest = _write_new(self.root, "run_manifest.json", json_bytes(header))
        self.state("running", active_round=None)

    def state(
        self, status: str, *, active_round: int | None, error_type: str | None = None
    ):
        _write_state(
            self.root,
            "run_status.json",
            {
                "identity": document(self.identity),
                "status": status,
                "active_round": active_round,
                "completed_evidence_rounds": len(self.completed),
                "error_type": error_type,
                "not_a_settlement_approval": True,
                "blockchain_execution": False,
            },
        )

    def begin_round(self, round_id: int, starting_model: bytes | None):
        integer(round_id, "round_id", 1)
        require(
            starting_model is None or type(starting_model) is bytes,
            "starting model must be immutable bytes or absent",
        )
        require(
            self.active is None and round_id == len(self.completed) + 1,
            "round evidence must be sequential and unique",
        )
        require(
            (round_id == 1 and starting_model is None)
            or (round_id > 1 and bool(starting_model)),
            "Round 1 has no trained starting model; later rounds require one",
        )
        if self.completed:
            previous = read_json(read_reference(self.root, self.completed[-1]))
            require(
                digest(starting_model) == previous["aggregated_model"]["sha256"],
                "starting model is not the previous completed global model",
            )
        self.active = _RoundCapture(self, round_id, starting_model)
        self.state("running", active_round=round_id)
        return self.active


class _RoundCapture:
    def __init__(
        self, store: EvidenceStore, round_id: int, starting_model: bytes | None
    ):
        self.store, self.round_id = store, round_id
        self.prefix = f"rounds/round_{round_id:06d}"
        self.stage = safe_path(store.root, f".staging/round_{round_id:06d}")
        native_path(self.stage).mkdir(parents=True, exist_ok=False)
        self.updates = []
        self._observed: dict[str, ObservedUpdate] = {}
        self.starting = starting_model
        self.start_ref = (
            self.put("starting_model.json", starting_model)
            if starting_model is not None
            else None
        )
        _write_new(
            self.stage,
            "state.json",
            json_bytes(
                {
                    "identity": document(store.identity),
                    "round_id": round_id,
                    "status": "incomplete",
                    "evidence_origin": "offline_simulated_replay",
                }
            ),
        )

    def put(self, relative: str, raw: bytes) -> ArtifactReference:
        result = _write_new(self.stage, relative, raw)
        return ArtifactReference(f"{self.prefix}/{result.path}", result.sha256)

    def observe(self, update: ObservedUpdate):
        record(update, ObservedUpdate, "observed update")
        previous = self._observed.get(update.agency_id)
        if previous is not None:
            require(previous == update, "conflicting duplicate observed agency update")
            return  # Identical retry never adds another slot or rewrites files.
        metadata = model_metadata(update.raw_model)
        require(
            metadata["num_trees"]
            == 3 * self.store.configuration["local-boosting-rounds"],
            "submitted slice does not contain the configured local boosting steps",
        )
        from src.task import decompress_model_bytes

        require(
            decompress_model_bytes(update.transport_payload) == update.raw_model,
            "transport payload and raw update disagree",
        )
        agency = next(
            a for a in self.store.registry.agencies if a.agency_id == update.agency_id
        )
        require(
            agency.participant_identity is not None,
            "participation held: registry identity is unconfigured",
        )
        stem = f"updates/{update.partition_id}_{update.agency_id}"
        raw_ref = self.put(stem + ".json", update.raw_model)
        transport_ref = self.put(stem + ".payload", update.transport_payload)
        binding = {
            "identity": document(self.store.identity),
            "round_id": self.round_id,
            "registry_version": self.store.registry.registry_version,
            "agency_id": update.agency_id,
            "partition_id": update.partition_id,
            "participant_identity": agency.participant_identity,
            "update_sha256": raw_ref.sha256,
            "identity_kind": "simulated",
            "observation": "controller_invoked_registered_client_fit",
        }
        identity_ref = self.put(stem + "_identity.json", json_bytes(binding))
        validation_ref = self.put(
            stem + "_acceptance.json",
            json_bytes(
                {
                    **binding,
                    "metadata": metadata,
                    "num_examples": update.num_examples,
                    "v7_update_accepted": True,
                    "basic_participation_allowed": True,
                }
            ),
        )
        self.updates.append(
            {
                "identity": document(self.store.identity),
                "round_id": self.round_id,
                "agency_id": update.agency_id,
                "partition_id": update.partition_id,
                "update_model": document(raw_ref),
                "transport_payload": document(transport_ref),
                "identity_evidence": document(identity_ref),
                "acceptance_evidence": document(validation_ref),
                "metadata": metadata,
                "num_examples": update.num_examples,
            }
        )
        self._observed[update.agency_id] = update

    def commit(
        self, aggregated: bytes, validation: dict, predictions: list, validation_matrix
    ) -> ArtifactReference:
        post = self.put("aggregated_model.json", aggregated)
        validation_ref = self.put("validation.json", json_bytes(validation))
        predictions_ref = self.put(
            "validation_predictions.json", json_bytes(predictions)
        )
        state = {
            "identity": document(self.store.identity),
            "round_id": self.round_id,
            "status": "complete",
            "evidence_origin": "offline_simulated_replay",
        }
        _write_state(self.stage, "state.json", state)
        manifest = {
            "schema_version": "reward_round_evidence_v1",
            "identity": document(self.store.identity),
            "round_id": self.round_id,
            "evidence_snapshot_id": f"round_{self.round_id:06d}",
            "status": "complete",
            "completion_kind": "offline_training_and_central_validation",
            "agency_order": [a for a, _ in AGENCY_PARTITIONS],
            "run_manifest": document(self.store.manifest),
            "starting_model": document(self.start_ref),
            "updates": sorted(self.updates, key=lambda u: u["partition_id"]),
            "aggregated_model": document(post),
            "validation": document(validation_ref),
            "validation_predictions": document(predictions_ref),
            "round_state": document(
                ArtifactReference(
                    f"{self.prefix}/state.json", digest(json_bytes(state))
                )
            ),
        }
        self.put("manifest.json", json_bytes(manifest))
        _validate_round(
            self.store.root,
            self.stage,
            self.round_id,
            self.store.identity,
            self.store.manifest.sha256,
            validation_matrix,
        )
        destination = safe_path(self.store.root, self.prefix)
        expected = ArtifactReference(
            f"{self.prefix}/manifest.json", digest(json_bytes(manifest))
        )
        if native_path(destination).exists():
            commit_event(
                "commit_rejected",
                self,
                destination,
                expected,
                RewardValidationError("round evidence already exists"),
            )
            raise RewardValidationError("round evidence already exists")
        native_path(destination.parent).mkdir(parents=True, exist_ok=True)
        commit_event("before_commit", self, destination, expected)
        try:
            os.rename(native_path(self.stage), native_path(destination))
        except OSError as exc:
            commit_event("commit_failed", self, destination, expected, exc)
            raise
        commit_event("commit_succeeded", self, destination, expected)
        result = ArtifactReference(
            f"{self.prefix}/manifest.json", digest(json_bytes(manifest))
        )
        self.store.completed.append(result)
        self.store.active = None
        return result


def _registry(data: dict) -> AgencyRegistry:
    registrations = []
    for entry in data["agencies"]:
        values = dict(entry)
        if values["verification_reference"] is not None:
            values["verification_reference"] = _reference(
                values["verification_reference"]
            )
        registrations.append(AgencyRegistration(**values))
    return AgencyRegistry(data["registry_version"], tuple(registrations))


def _validate_round(
    root: Path,
    directory: Path,
    round_id: int,
    identity: RunIdentity,
    expected_run_manifest_sha256: str | None,
    validation_matrix=None,
) -> RoundEvidence:
    prefix = f"rounds/round_{round_id:06d}/"
    manifest = read_json(evidence_read_bytes(safe_path(directory, "manifest.json")))
    require(
        type(manifest) is dict
        and manifest.get("schema_version") == "reward_round_evidence_v1"
        and manifest.get("status") == "complete",
        "round evidence is incomplete or unsupported",
    )
    require(
        manifest["identity"] == document(identity)
        and type(manifest["round_id"]) is int
        and manifest["round_id"] == round_id,
        "wrong experiment, run, scope, policy, seed, or round",
    )
    require(
        manifest["evidence_snapshot_id"] == f"round_{round_id:06d}", "wrong snapshot ID"
    )
    require(
        manifest["completion_kind"] == "offline_training_and_central_validation",
        "unsupported round completion kind",
    )
    run_ref = _reference(manifest["run_manifest"])
    require(run_ref.path == "run_manifest.json", "unexpected run manifest reference")
    if expected_run_manifest_sha256 is not None:
        require(
            run_ref.sha256 == expected_run_manifest_sha256,
            "run manifest does not match the trusted reference",
        )
    header = read_json(read_reference(root, run_ref))
    require(
        header["schema_version"] == "reward_run_evidence_v1"
        and header["identity"] == document(identity)
        and header["blockchain_execution"] is False
        and header["evidence_origin"] == "offline_simulated_replay",
        "wrong run header or evidence origin",
    )
    common = {}
    for name in (
        "registry.json",
        "configuration.json",
        "input_references.json",
        "provenance.json",
    ):
        ref = _reference(header["references"][name])
        require(ref.path == name, "inconsistent common evidence reference")
        common[name] = read_json(read_reference(root, ref))
    registry = _registry(common["registry.json"])
    registered = {a.agency_id: a for a in registry.agencies}
    configuration = common["configuration.json"]
    require(
        configuration["params"]["num_class"] == 3
        and configuration["params"]["objective"] == "multi:softprob",
        "unsupported training configuration",
    )
    provenance = common["provenance.json"]
    require(
        provenance["versions"]["xgboost"] == "3.1.3"
        and provenance["versions"]["flwr"] == "1.25.0"
        and any(p.startswith("src/rewards/") for p in provenance["source_sha256"]),
        "missing or incompatible runtime/source provenance",
    )
    required_sources = {
        "src/client.py",
        "src/task.py",
        "src/v7_runtime.py",
        "src/v7_bundle.py",
        "src/multiclass_fedxgb_bagging.py",
        "src/rewards/runner.py",
        "src/rewards/evidence.py",
        "src/rewards/registry.py",
    }
    require(
        required_sources.issubset(provenance["source_sha256"]),
        "incomplete training/reward source provenance",
    )
    for path, sha256 in provenance["source_sha256"].items():
        ArtifactReference(path, sha256)
    from .policy import policy_from_dict

    require(
        policy_from_dict(configuration["reward_policy"]).policy_version
        == identity.policy_version,
        "recorded policy version disagrees with this run",
    )
    validation_input = _reference(common["input_references.json"]["validation"])
    expected_inputs = {
        "bundle_manifest": "manifest.json",
        "validation": "shared_human_validation.csv",
        "preprocessor": "preprocessor.joblib",
        "feature_schema": "feature_schema.json",
    }
    require(
        set(common["input_references.json"]) == set(expected_inputs),
        "incomplete input references",
    )
    for key, path in expected_inputs.items():
        require(
            _reference(common["input_references.json"][key]).path == path,
            "unexpected frozen input reference",
        )

    seen_paths = set()

    def payload(data, expected_name):
        ref = _reference(data)
        require(
            ref.path == prefix + expected_name,
            "round reference does not match its declared artifact role",
        )
        local = ref.path[len(prefix) :]
        require(local not in seen_paths, "duplicate evidence reference")
        seen_paths.add(local)
        return ref, read_reference(directory, ArtifactReference(local, ref.sha256))

    start_ref, starting = None, None
    if manifest["starting_model"] is not None:
        start_ref, starting = payload(manifest["starting_model"], "starting_model.json")
        start_meta = model_metadata(starting)
    require(
        (round_id == 1 and starting is None) or (round_id > 1 and starting is not None),
        "incorrect starting-model state",
    )
    if round_id > 1:
        previous = read_json(
            evidence_read_bytes(
                safe_path(root, f"rounds/round_{round_id - 1:06d}/manifest.json")
            )
        )
        require(
            previous["identity"] == document(identity)
            and previous["round_id"] == round_id - 1,
            "previous round identity is inconsistent",
        )
        previous_ref = _reference(previous["aggregated_model"])
        require(
            previous_ref.path
            == f"rounds/round_{round_id - 1:06d}/aggregated_model.json",
            "previous model reference is inconsistent",
        )
        require(
            read_reference(root, previous_ref) == starting,
            "starting model does not match the previous completed round",
        )
    updates = manifest["updates"]
    require(
        type(updates) is list and len(updates) == 3,
        "round requires exactly three agency updates",
    )
    require(
        [(u["agency_id"], u["partition_id"]) for u in updates]
        == list(AGENCY_PARTITIONS),
        "unknown, missing, duplicate, or incorrectly ordered agency updates",
    )
    require(
        manifest["agency_order"] == [a for a, _ in AGENCY_PARTITIONS],
        "wrong aggregation agency order",
    )
    submissions, replay, refs = [], [], []
    raw_global = starting
    from src.multiclass_fedxgb_bagging import _aggregate_multiclass_bagging
    from src.task import decompress_model_bytes

    for index, entry in enumerate(updates):
        require(
            entry["identity"] == document(identity)
            and type(entry["round_id"]) is int
            and entry["round_id"] == round_id,
            "wrong update run or round",
        )
        agency_partition(entry["agency_id"], entry["partition_id"])
        stem = f"updates/{entry['partition_id']}_{entry['agency_id']}"
        raw_ref, raw = payload(entry["update_model"], stem + ".json")
        _, transport = payload(entry["transport_payload"], stem + ".payload")
        identity_ref, identity_raw = payload(
            entry["identity_evidence"], stem + "_identity.json"
        )
        acceptance_ref, acceptance_raw = payload(
            entry["acceptance_evidence"], stem + "_acceptance.json"
        )
        metadata = model_metadata(raw)
        integer(entry["num_examples"], "num_examples", 1)
        require(
            entry["metadata"] == metadata
            and metadata["num_trees"] == 3 * configuration["local-boosting-rounds"],
            "incorrect update metadata or slice length",
        )
        require(
            decompress_model_bytes(transport) == raw,
            "saved transport does not reproduce the submitted update",
        )
        if starting is not None:
            _compatible(start_meta, metadata, shared_start=True)
        elif index:
            _compatible(updates[0]["metadata"], metadata)
        binding = read_json(identity_raw)
        expected_binding = {
            "identity": document(identity),
            "round_id": round_id,
            "registry_version": registry.registry_version,
            "agency_id": entry["agency_id"],
            "partition_id": entry["partition_id"],
            "participant_identity": registered[entry["agency_id"]].participant_identity,
            "update_sha256": raw_ref.sha256,
            "identity_kind": "simulated",
            "observation": "controller_invoked_registered_client_fit",
        }
        require(
            binding == expected_binding, "inconsistent controller identity evidence"
        )
        accepted = read_json(acceptance_raw)
        require(
            accepted.get("v7_update_accepted") is True
            and accepted.get("basic_participation_allowed") is True,
            "acceptance flags must be explicit booleans",
        )
        require(
            accepted
            == {
                **binding,
                "metadata": metadata,
                "num_examples": entry["num_examples"],
                "v7_update_accepted": True,
                "basic_participation_allowed": True,
            },
            "inconsistent submission acceptance evidence",
        )
        submission = SubmittedUpdate(
            f"round_{round_id:06d}_partition_{index}",
            identity,
            round_id,
            entry["agency_id"],
            entry["partition_id"],
            binding["participant_identity"],
            raw_ref,
            identity_ref,
            IdentityEvidenceKind.SIMULATED,
        )
        submissions.append(submission)
        replay.append(
            ReplayParticipationEvidence(
                identity,
                round_id,
                registry.registry_version,
                entry["agency_id"],
                entry["partition_id"],
                binding["participant_identity"],
                raw_ref.sha256,
                identity_ref,
                acceptance_ref,
                True,
                True,
                "observed offline V7 fit and metadata checks",
            )
        )
        refs.append(UpdateReference(entry["agency_id"], entry["partition_id"], raw_ref))
        raw_global = _aggregate_multiclass_bagging(raw_global, raw)
    post_ref, post = payload(manifest["aggregated_model"], "aggregated_model.json")
    model_metadata(post)
    require(post == raw_global, "saved global model differs from exact V7 aggregation")
    _, state_raw = payload(manifest["round_state"], "state.json")
    require(
        read_json(state_raw)
        == {
            "identity": document(identity),
            "round_id": round_id,
            "status": "complete",
            "evidence_origin": "offline_simulated_replay",
        },
        "inconsistent round completion state",
    )
    validation_ref, validation_raw = payload(manifest["validation"], "validation.json")
    _, predictions_raw = payload(
        manifest["validation_predictions"], "validation_predictions.json"
    )
    validation = read_json(validation_raw)
    require(
        set(validation) == {"loss", "metrics"}
        and set(validation["metrics"])
        == {"val_accuracy", "val_f1_macro", "val_f1_weighted"},
        "incomplete central validation record",
    )
    require(
        all(
            type(v) in (int, float) and math.isfinite(v)
            for v in (validation["loss"], *validation["metrics"].values())
        ),
        "invalid central validation values",
    )
    predictions = read_json(predictions_raw)
    import numpy as np
    import xgboost as xgb

    values = np.asarray(predictions, dtype=float)
    require(
        values.ndim == 2
        and values.shape[1] == 3
        and values.shape[0] > 0
        and np.isfinite(values).all(),
        "invalid saved validation predictions",
    )
    if validation_matrix is not None:
        loaded = xgb.Booster()
        loaded.load_model(bytearray(post))
        require(
            np.array_equal(loaded.predict(validation_matrix).astype(float), values),
            "saved model predictions changed",
        )
        from src.task import evaluate_booster

        metrics = evaluate_booster(loaded, validation_matrix, 3)
        require(
            validation
            == {
                "loss": 1.0 - metrics["f1_macro"],
                "metrics": {f"val_{k}": v for k, v in metrics.items()},
            },
            "saved validation results differ from the existing V7 evaluator",
        )
    participation = check_round_participation(
        registry,
        identity=identity,
        round_id=round_id,
        submissions=tuple(submissions),
        replay_evidence=tuple(replay),
    )
    require(
        participation.status is ParticipationCheckStatus.COMPLETE,
        "participation evidence is held",
    )
    manifest_ref = ArtifactReference(
        prefix + "manifest.json",
        digest(evidence_read_bytes(safe_path(directory, "manifest.json"))),
    )
    return RoundEvidence(
        identity,
        round_id,
        manifest["evidence_snapshot_id"],
        validation_input,
        start_ref,
        tuple(refs),
        participation.participation,
        post_ref,
        True,
        manifest_ref,
    )


def validate_round_evidence(
    root: Path,
    round_id: int,
    *,
    identity: RunIdentity,
    expected_run_manifest_sha256: str | None = None,
    expected_round_manifest_sha256: str | None = None,
    validation_matrix=None,
    bundle_root: Path | None = None,
) -> RoundEvidence:
    """Validate committed files, model metadata, and exact full aggregation.

    Pass approved validation_matrix to additionally verify saved predictions and
    metrics. Pin manifest hashes from a trusted caller to detect manifest rewrites.
    """
    integer(round_id, "round_id", 1)
    record(identity, RunIdentity, "identity")
    root = Path(root).resolve()
    try:
        if bundle_root is not None:
            header = read_json(
                evidence_read_bytes(safe_path(root, "run_manifest.json"))
            )
            inputs = read_json(
                read_reference(
                    root, _reference(header["references"]["input_references.json"])
                )
            )
            names = {
                "bundle_manifest": "manifest.json",
                "validation": "shared_human_validation.csv",
                "preprocessor": "preprocessor.joblib",
                "feature_schema": "feature_schema.json",
            }
            require(set(inputs) == set(names), "incomplete frozen input references")
            for key, name in names.items():
                ref = _reference(inputs[key])
                require(ref.path == name, "unexpected frozen input path")
                read_reference(Path(bundle_root), ref)
        directory = safe_path(root, f"rounds/round_{round_id:06d}")
        require(native_path(directory).is_dir(), "round evidence is not committed")
        if expected_round_manifest_sha256 is not None:
            require(
                digest(evidence_read_bytes(safe_path(directory, "manifest.json")))
                == expected_round_manifest_sha256,
                "round manifest differs from the trusted reference",
            )
        return _validate_round(
            root,
            directory,
            round_id,
            identity,
            expected_run_manifest_sha256,
            validation_matrix,
        )
    except (KeyError, TypeError, OSError, ValueError) as exc:
        raise RewardValidationError(
            "round evidence is missing, inconsistent, or unsupported"
        ) from exc
