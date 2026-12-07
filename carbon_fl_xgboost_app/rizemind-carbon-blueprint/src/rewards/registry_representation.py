"""Pinned registry representation proofs, never monetary/execution permission.

Raw references remain authoritative. Strict bytes are the default; the only opt-in
transformation is CRLF to LF, with every other byte unchanged. No semantic fallback.
"""

from pathlib import Path

from .budget import PROJECT, canonical_hash
from .evidence import _registry, digest, document, json_bytes, read_json
from .schema import ArtifactReference, require

CATALOG = PROJECT / "reward_configs/registry_representation_requirements_v1.json"
VERSION = "registry_representation_proof_v1"
TRANSFORM = "crlf_to_lf_v1"


def compare_registry_bytes(approved, captured, *, transformation=None):
    require(
        type(approved) is bytes and type(captured) is bytes, "registry bytes required"
    )
    _registry(read_json(approved))
    _registry(read_json(captured))
    if transformation is None:
        require(approved == captured, "resolved registry mismatch")
        return
    require(transformation == TRANSFORM, "unsupported registry transformation")
    require(b"\r\n" in approved, "CRLF representation proof requires CRLF source")
    converted = approved.replace(b"\r\n", b"\n")
    require(b"\r" not in converted, "bare CR registry bytes refused")
    require(converted == captured, "registry transformation changed content")
    require(
        captured == json_bytes(document(_registry(read_json(approved)))),
        "noncanonical registry evidence representation",
    )


def _locator(value):
    from .reporting import local_path

    path = PROJECT / local_path(value)
    require(
        not any(
            "finaltest" in p.lower().replace("_", "").replace("-", "")
            for p in path.parts
        ),
        "locked final-test path refused",
    )
    require(
        not any(p.is_symlink() or p.is_junction() for p in (path, *path.parents)),
        "registry proof links refused",
    )
    return path.resolve()


def proof_payload(authorization, approved, *, transformation=TRANSFORM):
    """Prepare a representation fact; caller must pin it explicitly before use."""
    authorization.__post_init__()
    captured = approved.replace(b"\r\n", b"\n")
    compare_registry_bytes(approved, captured, transformation=transformation)
    from .prospective import _read

    require(
        _read(authorization.payload["registry_reference"]) == approved,
        "wrong approved registry source",
    )
    return dict(
        schema_version=VERSION,
        source_identity=document(authorization.identity),
        prospective_sha256=authorization.canonical_sha256,
        approved_registry_reference=authorization.payload["registry_reference"],
        evidence_registry_sha256=digest(captured),
        transformation=transformation,
        nonpayable=True,
    )


def verify_authorized_representation(authorization, captured):
    """Recheck both raw byte pins and any explicit proof at every read boundary."""
    from .prospective import _read

    approved = _read(authorization.payload["registry_reference"])
    catalog = read_json(_locator(CATALOG).read_bytes())
    require(
        set(catalog) == {"schema_version", "requirements"}
        and catalog["schema_version"] == "registry_representation_requirements_v1",
        "registry representation catalog version/fields",
    )
    require(type(catalog["requirements"]) is list, "registry proof requirements list")
    keys = []
    matches = []
    for row in catalog["requirements"]:
        require(
            type(row) is dict and set(row) == {"identity", "reference"},
            "registry proof requirement fields",
        )
        require(type(row["identity"]) is dict, "registry proof identity required")
        from .schema import CalculationScope, RunIdentity

        identity = row["identity"]
        require(
            set(identity)
            == {"experiment_id", "run_id", "policy_version", "scope", "seed"}
            and identity["scope"] == "simulation",
            "registry proof identity fields/scope",
        )
        RunIdentity(**{**identity, "scope": CalculationScope.SIMULATION})
        keys.append(canonical_hash(row["identity"]))
        if row["identity"] == document(authorization.identity):
            matches.append(row)
    require(len(keys) == len(set(keys)), "duplicate registry proof requirements")
    if not matches:
        compare_registry_bytes(approved, captured)
        return None
    ref = matches[0]["reference"]
    require(
        type(ref) is dict and set(ref) == {"path", "sha256"},
        "registry proof reference fields",
    )
    ArtifactReference("proof.json", ref["sha256"])
    envelope = read_json(_locator(ref["path"]).read_bytes())
    require(
        set(envelope) == {"payload", "canonical_sha256"},
        "registry proof envelope fields",
    )
    body = envelope["payload"]
    require(
        canonical_hash(body) == envelope["canonical_sha256"] == ref["sha256"],
        "registry proof content changed",
    )
    require(
        set(body)
        == {
            "schema_version",
            "source_identity",
            "prospective_sha256",
            "approved_registry_reference",
            "evidence_registry_sha256",
            "transformation",
            "nonpayable",
        },
        "registry proof payload fields",
    )
    require(
        body["schema_version"] == VERSION and body["nonpayable"] is True,
        "registry proof version/scope",
    )
    require(
        body["source_identity"] == document(authorization.identity)
        and body["prospective_sha256"] == authorization.canonical_sha256
        and body["approved_registry_reference"]
        == authorization.payload["registry_reference"],
        "registry proof source binding mismatch",
    )
    ArtifactReference("registry.json", body["evidence_registry_sha256"])
    require(
        digest(captured) == body["evidence_registry_sha256"],
        "captured registry proof hash mismatch",
    )
    compare_registry_bytes(approved, captured, transformation=body["transformation"])
    return dict(reference=ref, payload=body)


def preflight_serialization(authorization, registry):
    """Detect incompatible source serialization before starting any new capture."""
    return verify_authorized_representation(
        authorization, json_bytes(document(registry))
    )


def verifier_sha256():
    return digest(Path(__file__).read_bytes())
