"""Prospective nonpayable rates and independently resolved exact schedules.

Hashes are controller pins, not authenticated signatures. No training is called.
Only the implemented V7 training-evidence provider is currently supported.
"""

from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass
from decimal import Decimal
from pathlib import Path
from types import SimpleNamespace

from .budget import PROJECT, BudgetBinding, _json, canonical_hash
from .local_filesystem import local_entries, native_path
from .schema import ArtifactReference, CalculationScope, RunIdentity, integer, require

AUTH_VERSION = "prospective_research_budget_v1"
RESOLVED_VERSION = "resolved_research_budget_v1"
MAX_UNITS = 2**63 - 1
_VERIFIED = {}
_VALIDATING = ContextVar("prospective_validation_scope", default=None)


@contextmanager
def verification_scope():
    """Deduplicate new bindings within one recursive validation, then recheck.

    No state survives the operation. Every distinct binding is fully checked at
    entry and exit; file bytes are rehashed, not trusted from stat metadata.
    Historical record validation and monetary mathematics are unchanged.
    """
    if _VALIDATING.get() is not None:
        yield
        return
    bindings = {}
    token = _VALIDATING.set(bindings)
    try:
        yield
    except BaseException:
        _VALIDATING.reset(token)
        raise
    else:
        _VALIDATING.reset(token)
        for binding in bindings.values():
            binding.__post_init__()


def _read(ref, checked_paths=None):
    from .evidence import digest
    from .reporting import local_path

    require(
        type(ref) is dict and set(ref) == {"path", "sha256"}, "invalid source reference"
    )
    # These are external local locators, not evidence-root-relative artifacts.
    # Validate their digest with the existing SHA type and their path separately.
    ArtifactReference("source.json", ref["sha256"])
    path = (PROJECT / local_path(ref["path"])).resolve()
    raw_path = PROJECT / local_path(ref["path"])
    checked = set() if checked_paths is None else checked_paths
    for candidate in (raw_path, *raw_path.parents):
        if candidate not in checked:
            require(
                not candidate.is_symlink() and not candidate.is_junction(),
                "authorization source links refused",
            )
            checked.add(candidate)
    raw = path.read_bytes()
    require(digest(raw) == ref["sha256"], "authorization source content changed")
    return raw


def _envelope(path, pin):
    data = _json(path)
    require(
        set(data) == {"payload", "canonical_sha256"}, "authorization envelope fields"
    )
    require(
        canonical_hash(data["payload"]) == data["canonical_sha256"] == pin,
        "authorization canonical hash mismatch",
    )
    return data["payload"]


def _publish_new(target, envelope, validate=None):
    """Atomically install a closed, flushed file without overwriting another."""
    import json
    import os
    import tempfile

    from .reporting import local_path

    target = local_path(target)
    require(
        not any(p.is_symlink() or p.is_junction() for p in (target, *target.parents)),
        "budget publication links refused",
    )
    target = target.resolve()
    require(
        not any(
            target.is_relative_to(PROJECT / name)
            for name in (
                "artifacts",
                "src",
                "tests",
                "data",
                "reward_configs",
                ".venv",
                ".git",
            )
        ),
        "budget output overlaps protected project files",
    )
    with tempfile.NamedTemporaryFile(
        mode="w",
        encoding="utf-8",
        newline="\n",
        dir=target.parent,
        prefix=".budget_",
        suffix=".tmp",
        delete=False,
    ) as stream:
        temporary = Path(stream.name)
        try:
            json.dump(envelope, stream, sort_keys=True, indent=2, allow_nan=False)
            stream.write("\n")
            stream.flush()
            os.fsync(stream.fileno())
        except BaseException:
            stream.close()
            temporary.unlink()
            raise
    try:
        if validate is not None:
            validate(temporary)
        try:
            os.link(temporary, target)
        except FileExistsError:
            require(
                _json(target) == envelope,
                "conflicting resolved schedule; original preserved",
            )
    finally:
        temporary.unlink()


def required_prospective_pin(identity):
    path = PROJECT / "reward_configs/prospective_budget_requirements_v1.json"
    data = _json(path)
    require(
        data["schema_version"] == "prospective_budget_requirements_v1",
        "prospective catalog version",
    )
    keys = [(r["experiment_id"], r["run_id"], r["scope"]) for r in data["requirements"]]
    require(len(keys) == len(set(keys)), "duplicate prospective requirements")
    for row in data["requirements"]:
        require(
            set(row)
            == {"experiment_id", "run_id", "scope", "seed", "canonical_sha256"},
            "prospective requirement fields",
        )
        ArtifactReference("authorization.json", row["canonical_sha256"])
        if (row["experiment_id"], row["run_id"], row["scope"]) == (
            identity.experiment_id,
            identity.run_id,
            identity.scope.value,
        ):
            require(row["seed"] == identity.seed, "prospective seed mismatch")
            return row["canonical_sha256"]
    return None


@dataclass(frozen=True, slots=True)
class ProspectiveAuthorization:
    manifest_locator: str
    canonical_sha256: str
    identity: RunIdentity

    def __post_init__(self):
        from .evidence import document, read_json
        from .policy import load_policy
        from .schema import text, validate_precision

        require(type(self.identity) is RunIdentity, "authorization identity required")
        self.identity.__post_init__()
        require(
            self.identity.scope is CalculationScope.SIMULATION,
            "nonpayable simulation only",
        )
        checked_paths = set()

        def read(ref):
            return _read(ref, checked_paths)

        p = self.payload
        require(
            set(p)
            == {
                "schema_version",
                "source_identity",
                "adapter_id",
                "training_policy_reference",
                "reward_policy_reference",
                "registry_reference",
                "input_references",
                "source_references",
                "rate_units",
                "precision",
                "minimum_executed_rounds",
                "maximum_permitted_rounds",
                "maximum_rounds_path",
                "calculation_scope",
                "nonpayable",
                "unit_definition",
                "approval_basis",
            },
            "prospective authorization fields",
        )
        require(
            p["schema_version"] == AUTH_VERSION
            and p["source_identity"] == document(self.identity)
            and p["calculation_scope"] == "simulation"
            and p["nonpayable"] is True,
            "prospective run, seed or scope mismatch",
        )
        integer(p["rate_units"], "positive prospective rate", 1)
        require(p["rate_units"] <= MAX_UNITS, "rate overflow")
        require(type(p["precision"]) is str, "exact precision string required")
        validate_precision(Decimal(p["precision"]))
        text(p["unit_definition"], "unit definition")
        text(p["approval_basis"], "approval basis")
        integer(p["minimum_executed_rounds"], "minimum executed rounds", 1)
        integer(p["maximum_permitted_rounds"], "maximum executed rounds", 1)
        frozen = read_json(read(p["training_policy_reference"]))
        require(
            p["adapter_id"] == "v7_xgboost_v1", "unsupported training evidence provider"
        )
        from .adapters.v7 import verify_prospective_inputs

        verify_prospective_inputs(p, frozen, self.identity)
        config = frozen
        route = p["maximum_rounds_path"]
        require(
            type(route) is list and bool(route) and all(type(k) is str for k in route),
            "maximum bound path required",
        )
        for key in route:
            require(
                type(config) is dict and key in config, "missing frozen maximum bound"
            )
            config = config[key]
        integer(config, "frozen maximum rounds", 1)
        require(
            p["minimum_executed_rounds"] <= p["maximum_permitted_rounds"] == config,
            "execution bound differs from frozen configuration",
        )
        require(config * p["rate_units"] <= MAX_UNITS, "aggregate bound overflow")
        reward = p["reward_policy_reference"]
        read(reward)
        policy = load_policy(PROJECT / reward["path"])
        require(
            policy.policy_version == self.identity.policy_version
            and policy.precision == Decimal(p["precision"]),
            "reward policy or precision mismatch",
        )
        read(p["registry_reference"])
        for name in ("input_references", "source_references"):
            refs = p[name]
            require(
                type(refs) is list and bool(refs), "frozen source references required"
            )
            require(
                len({x["path"] for x in refs}) == len(refs),
                "duplicate source references",
            )
            for ref in refs:
                read(ref)
        pin = required_prospective_pin(self.identity)
        require(
            pin is None or pin == self.canonical_sha256,
            "required prospective pin mismatch",
        )

    @property
    def payload(self):
        return _envelope(self.manifest_locator, self.canonical_sha256)


def create_prospective_authorization(payload, *, identity, destination):
    """Freeze an explicitly approved rate before capture; creates no entitlement."""
    pin = canonical_hash(payload)
    _publish_new(
        destination,
        dict(payload=payload, canonical_sha256=pin),
        validate=lambda temporary: ProspectiveAuthorization(
            str(temporary), pin, identity
        ),
    )
    return ProspectiveAuthorization(str(Path(destination).resolve()), pin, identity)


def _verify_training(
    authorization, evidence_root, run_reference, terminal_reference, *, _validated=False
):
    """Content-keyed reuse; every byte is rehashed before a cached result is used."""
    from .adapters.v7 import V7Adapter, participant_registry
    from .evidence import _registry, digest, document, read_json, read_reference
    from .framework import FrameworkPolicy
    from .storage import canonical_record

    if not _validated:
        authorization.__post_init__()
    p = authorization.payload
    require(
        p["adapter_id"] == "v7_xgboost_v1", "unsupported training evidence provider"
    )
    root = Path(evidence_root).resolve()
    read_reference(root, terminal_reference)
    files = {}
    for path in local_entries(root):
        require(
            not native_path(path).is_symlink() and not native_path(path).is_junction(),
            "capture links refused",
        )
        if native_path(path).is_file():
            files[path.relative_to(root).as_posix()] = digest(
                native_path(path).read_bytes()
            )
    header = read_json(read_reference(root, run_reference))
    require(
        header["identity"] == p["source_identity"], "resolved run identity mismatch"
    )
    registry_ref = ArtifactReference(**header["references"]["registry.json"])
    registry_bytes = read_reference(root, registry_ref)
    from .registry_representation import (
        verifier_sha256,
        verify_authorized_representation,
    )

    representation = verify_authorized_representation(authorization, registry_bytes)
    key = canonical_hash(
        {
            "authorization": authorization.canonical_sha256,
            "root": str(root),
            "run": document(run_reference),
            "terminal": document(terminal_reference),
            "files": files,
            "verifier": digest(Path(__file__).read_bytes()),
            "adapter": digest((PROJECT / "src/rewards/adapters/v7.py").read_bytes()),
            "registry_representation": representation,
            "registry_verifier": verifier_sha256(),
        }
    )
    if key in _VERIFIED:
        return _VERIFIED[key]
    registry = _registry(read_json(registry_bytes))
    frozen = read_json(_read(p["training_policy_reference"]))
    from .policy import load_policy

    policy = load_policy(PROJECT / p["reward_policy_reference"]["path"])
    configuration = read_json(
        read_reference(
            root, ArtifactReference(**header["references"]["configuration.json"])
        )
    )
    require(
        configuration
        == {
            **frozen["resolved_run_config"],
            "stopping": frozen["stopping"],
            "reward_policy": document(policy),
        },
        "frozen training configuration differs",
    )
    require(frozen["seed"] == authorization.identity.seed, "frozen seed differs")
    bundle_root = (PROJECT / p["training_policy_reference"]["path"]).resolve().parent
    input_refs = read_json(
        read_reference(
            root, ArtifactReference(**header["references"]["input_references.json"])
        )
    )
    require(
        input_refs["bundle_manifest"]["sha256"]
        == p["training_policy_reference"]["sha256"],
        "training input manifest differs",
    )
    if key not in _VERIFIED:
        participants = participant_registry(authorization.identity, registry)
        framework_policy = FrameworkPolicy(precision=Decimal(p["precision"]))
        snapshot = SimpleNamespace(
            identity=authorization.identity,
            registry=participants,
            policy=framework_policy,
            policy_sha256=digest(canonical_record(framework_policy).encode()),
            registry_sha256=digest(canonical_record(participants).encode()),
            run_reference=run_reference,
            adapter_id=p["adapter_id"],
            budget_binding=None,
        )
        result = V7Adapter(root, bundle_root, registry).verify_training_completion(
            snapshot, terminal_reference
        )
        ids = tuple(r.round_id for r in result.rounds)
        require(
            ids == tuple(range(1, len(ids) + 1))
            and p["minimum_executed_rounds"]
            <= len(ids)
            <= p["maximum_permitted_rounds"],
            "missing, noncontiguous or out-of-bound executed rounds",
        )
        require(
            all(r.accepted_participant_ids == participants.ids for r in result.rounds),
            "incomplete accepted participant set",
        )
        _VERIFIED[key] = result
    return _VERIFIED[key]


@dataclass(frozen=True, slots=True)
class ResolvedBudgetBinding(BudgetBinding):
    prospective_locator: str = ""
    prospective_sha256: str = ""
    terminal_reference: ArtifactReference | None = None
    manifest_schema_version: str = RESOLVED_VERSION
    schema_version: str = "prospective_budget_binding_v1"

    def _versions(self):
        return "prospective_budget_binding_v1", RESOLVED_VERSION

    def __post_init__(self):
        active = _VALIDATING.get()
        if active is not None:
            from .storage import canonical_record

            key = canonical_record(self)
            if key in active:
                return
        BudgetBinding.__post_init__(self)
        auth = ProspectiveAuthorization(
            self.prospective_locator, self.prospective_sha256, self.identity
        )
        p = _envelope(self.manifest_locator, self.canonical_sha256)
        require(
            set(p)
            == {
                "schema_version",
                "source_identity",
                "policy_version",
                "calculation_scope",
                "nonpayable",
                "precision",
                "unit_definition",
                "executed_round_ids",
                "budget_schedule",
                "total_budget_units",
                "frozen_policy_reference",
                "registry_reference",
                "source_run_manifest_reference",
                "prospective_reference",
                "terminal_reference",
                "terminal_status",
            },
            "unsupported resolved budget fields",
        )
        require(
            p["prospective_reference"]
            == {"path": self.prospective_locator, "sha256": self.prospective_sha256},
            "prospective reference mismatch",
        )
        from .evidence import document

        require(
            p["registry_reference"] == document(self.registry_reference),
            "resolved registry reference mismatch",
        )
        require(
            type(self.terminal_reference) is ArtifactReference
            and p["terminal_reference"] == document(self.terminal_reference),
            "terminal reference mismatch",
        )
        require(
            self.policy_reference
            == ArtifactReference(**auth.payload["reward_policy_reference"])
            and self.precision == Decimal(auth.payload["precision"])
            and self.unit_definition == auth.payload["unit_definition"],
            "resolved approval context differs",
        )
        result = _verify_training(
            auth,
            self.evidence_root,
            self.run_reference,
            self.terminal_reference,
            _validated=True,
        )
        require(
            self.schedule
            == tuple((r.round_id, auth.payload["rate_units"]) for r in result.rounds)
            and p["terminal_status"] == result.reason.value,
            "resolved schedule or original terminal status differs",
        )
        if active is not None:
            active[key] = self


def load_resolved_budget(
    manifest, *, expected_canonical_sha256, authorization, evidence_root
):
    from .evidence import digest

    authorization.__post_init__()
    root = Path(evidence_root).resolve()
    p = _envelope(manifest, expected_canonical_sha256)
    return ResolvedBudgetBinding(
        manifest_locator=str(Path(manifest).resolve()),
        canonical_sha256=expected_canonical_sha256,
        identity=authorization.identity,
        policy_reference=ArtifactReference(**p["frozen_policy_reference"]),
        registry_reference=ArtifactReference(**p["registry_reference"]),
        run_reference=ArtifactReference(
            "run_manifest.json", digest((root / "run_manifest.json").read_bytes())
        ),
        evidence_root=str(root),
        schedule=tuple(
            (x["round_id"], x["budget_units"]) for x in p["budget_schedule"]
        ),
        total_units=p["total_budget_units"],
        precision=Decimal(p["precision"]),
        unit_definition=p["unit_definition"],
        prospective_locator=authorization.manifest_locator,
        prospective_sha256=authorization.canonical_sha256,
        terminal_reference=ArtifactReference(**p["terminal_reference"]),
    )


def resolve_budget_schedule(
    authorization, *, evidence_root, run_reference, terminal_reference, destination
):
    """N comes only from an allowlisted live verifier, never a caller count."""
    from .evidence import document, read_json, read_reference

    result = _verify_training(
        authorization, evidence_root, run_reference, terminal_reference
    )
    a = authorization.payload
    root = Path(evidence_root).resolve()
    header = read_json(read_reference(root, run_reference))
    payload = dict(
        schema_version=RESOLVED_VERSION,
        source_identity=document(authorization.identity),
        policy_version=authorization.identity.policy_version,
        calculation_scope="simulation",
        nonpayable=True,
        precision=a["precision"],
        unit_definition=a["unit_definition"],
        executed_round_ids=[r.round_id for r in result.rounds],
        budget_schedule=[
            dict(round_id=r.round_id, budget_units=a["rate_units"])
            for r in result.rounds
        ],
        total_budget_units=len(result.rounds) * a["rate_units"],
        frozen_policy_reference=a["reward_policy_reference"],
        registry_reference=header["references"]["registry.json"],
        source_run_manifest_reference=dict(
            path=str(root / run_reference.path), sha256=run_reference.sha256
        ),
        prospective_reference=dict(
            path=authorization.manifest_locator, sha256=authorization.canonical_sha256
        ),
        terminal_reference=document(terminal_reference),
        terminal_status=result.reason.value,
    )
    pin = canonical_hash(payload)
    target = Path(destination)
    require(
        not target.resolve().is_relative_to(root),
        "resolved schedule cannot modify captured evidence",
    )
    envelope = dict(payload=payload, canonical_sha256=pin)
    _publish_new(target, envelope)
    return load_resolved_budget(
        target,
        expected_canonical_sha256=pin,
        authorization=authorization,
        evidence_root=root,
    )
