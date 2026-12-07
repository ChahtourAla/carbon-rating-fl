"""Pinned offline orchestration primitives, not scientific or approval logic."""

import json
import shutil
import tempfile
from contextlib import contextmanager
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from src.rewards.adapters.v7 import V7Adapter, participant_registry
from src.rewards.budget import canonical_hash
from src.rewards.evidence import (
    _registry,
    digest,
    document,
    read_json,
    read_reference,
    runtime_provenance,
)
from src.rewards.framework import FrameworkPolicy
from src.rewards.local_filesystem import local_entries, native_path
from src.rewards.reporting import local_path
from src.rewards.runner import _load_bundle, _offline_environment
from src.rewards.schema import ArtifactReference, CalculationScope, RunIdentity, require
from src.rewards.storage import RewardLedger, canonical_record

PROJECT = Path(__file__).resolve().parents[1]
PERMISSIONS = PROJECT / "reward_configs/research_workflow_permissions_v1.json"


def orchestration_pins():
    pins = {
        "scripts/" + name + ".py": digest(
            (PROJECT / "scripts" / (name + ".py")).read_bytes()
        )
        for name in (
            "reward_workflow_v1",
            "reward_analysis_v1",
            "matched_baseline_v1",
            "aggregate_rewards_v1",
            "research_tools_v1",
            "guarded_reward_capture_v5",
        )
    }
    for name in (
        "seed2026_baseline",
        "guarded_reward_capture_v2",
        "guarded_reward_capture_v4",
    ):
        pins["scripts/" + name + ".py"] = digest(
            (PROJECT / "scripts" / (name + ".py")).read_bytes()
        )
    return pins


def path(value):
    result = PROJECT / local_path(value)
    require(
        not any(
            "finaltest" in part.lower().replace("_", "").replace("-", "")
            for part in result.parts
        ),
        "locked final-test path refused",
    )
    require(
        not any(
            native_path(p).is_symlink() or native_path(p).is_junction()
            for p in (result, *result.parents)
        ),
        "workflow links refused",
    )
    return result.resolve()


def pinned(reference):
    require(
        type(reference) is dict and set(reference) == {"path", "sha256"},
        "pinned reference required",
    )
    raw = native_path(path(reference["path"])).read_bytes()
    require(digest(raw) == reference["sha256"], "source hash mismatch")
    return raw


def reference(file):
    file = path(file)
    return dict(path=str(file), sha256=digest(native_path(file).read_bytes()))


def read_config(file, expected, version):
    raw = pinned(dict(path=str(file), sha256=expected))
    config = read_json(raw)
    require(
        config.get("schema_version") == version and config.get("nonpayable") is True,
        "workflow version/nonpayable scope",
    )
    require(
        config.get("orchestration_sha256") == orchestration_pins(),
        "orchestration source pin changed",
    )
    require(
        config.get("source_sha256") == runtime_provenance()["source_sha256"],
        "scientific source pin changed",
    )
    body = config["identity"]
    require(body["scope"] == "simulation", "simulation only")
    identity = RunIdentity(**{**body, "scope": CalculationScope.SIMULATION})
    return config, identity


def authorize(file, expected, config, action, *, approved):
    require(approved is True, "explicit execution acknowledgement required")
    require(digest(path(file).read_bytes()) == expected, "configuration changed")
    catalog = read_json(PERMISSIONS.read_bytes())
    require(
        catalog["schema_version"] == "research_workflow_permissions_v1",
        "workflow permission version",
    )
    rows = [
        r
        for r in catalog["permissions"]
        if r.get("identity") == config["identity"] and r.get("action") == action
    ]
    require(
        len(rows) == 1
        and rows[0].get("configuration_sha256") == expected
        and rows[0].get("execution_enabled") is True,
        "workflow execution not approved",
    )


def inventory(root):
    root = path(root)
    result = {}
    for p in local_entries(root):
        require(
            not native_path(p).is_symlink() and not native_path(p).is_junction(),
            "inventory links refused",
        )
        if native_path(p).is_file():
            path(p)
            result[p.relative_to(root).as_posix()] = digest(native_path(p).read_bytes())
    return result


def verify_inventory(root, ref):
    expected = read_json(pinned(ref))
    require(
        set(expected) == {"files"} and expected["files"] == inventory(root),
        "incomplete or changed source inventory",
    )
    return expected["files"]


def new_output(value, protected=()):
    target = path(value)
    require(
        not target.exists() and target.parent.is_dir(), "fresh workflow output required"
    )
    protected = tuple(path(p) for p in protected) + tuple(
        PROJECT / p
        for p in (
            "src",
            "scripts",
            "tests",
            "artifacts",
            "data",
            "reward_configs",
            ".venv",
            ".git",
        )
    )
    require(
        not any(
            target.is_relative_to(p) or p.is_relative_to(target) for p in protected
        ),
        "protected workflow output",
    )
    require(
        shutil.disk_usage(target.parent).free >= 64 * 1024**2,
        "insufficient workflow disk space",
    )
    return target


def save(root, name, value):
    from src.rewards.reporting import exact_document

    with (root / name).open("x", encoding="utf-8", newline="\n") as stream:
        json.dump(
            exact_document(value), stream, sort_keys=True, indent=2, allow_nan=False
        )
        stream.write("\n")


def verify_capture(config, identity):
    """Training verification only; no allocation, coalition evaluation or writes."""
    _offline_environment()
    require(
        runtime_provenance()["source_sha256"] == config["source_sha256"],
        "training source pin changed",
    )
    source = path(config["capture_root"])
    files = verify_inventory(source, config["capture_inventory"])
    bundle_root = path(config["bundle_root"])
    bundle = _load_bundle(bundle_root, config["manifest_sha256"])
    require(
        bundle.manifest["seed"] == bundle.params["seed"] == identity.seed,
        "wrong frozen seed",
    )
    approved_registry = pinned(config["registry_reference"])
    registry = _registry(read_json(approved_registry))
    header = read_json(
        read_reference(source, ArtifactReference(**config["run_reference"]))
    )
    registry_ref = ArtifactReference(**header["references"]["registry.json"])
    require(registry_ref.path == "registry.json", "wrong capture registry path")
    captured_registry = read_reference(source, registry_ref)
    if approved_registry != captured_registry:
        require(config["budget"]["kind"] == "prospective", "wrong capture registry")
        from src.rewards.prospective import ProspectiveAuthorization
        from src.rewards.registry_representation import verify_authorized_representation

        ref = config["budget"]["reference"]
        auth = ProspectiveAuthorization(str(path(ref["path"])), ref["sha256"], identity)
        require(
            config["registry_reference"] == auth.payload["registry_reference"],
            "registry representation source substitution",
        )
        verify_authorized_representation(auth, captured_registry)
    from src.rewards.policy import load_policy

    policy_path = path(config["reward_policy_reference"]["path"])
    pinned(config["reward_policy_reference"])
    policy = load_policy(policy_path)
    require(
        document(policy)
        == document(load_policy(PROJECT / "reward_configs/adaptive_v1.json")),
        "unsupported reward policy",
    )
    participants = participant_registry(identity, registry)
    framework_policy = FrameworkPolicy(precision=policy.precision)
    adapter = V7Adapter(source, bundle_root, registry)
    run = ArtifactReference(**config["run_reference"])
    terminal = ArtifactReference(**config["terminal_reference"])
    read_reference(source, run)
    snapshot = SimpleNamespace(
        identity=identity,
        registry=participants,
        policy=framework_policy,
        policy_sha256=digest(canonical_record(framework_policy).encode()),
        registry_sha256=digest(canonical_record(participants).encode()),
        run_reference=run,
        adapter_id=adapter.adapter_id,
        budget_binding=None,
    )
    termination = adapter.verify_training_completion(snapshot, terminal)
    require(
        termination.reason.value in ("success_full", "success_early_stop"),
        "unsuccessful training",
    )
    ids = tuple(r.round_id for r in termination.rounds)
    require(ids == tuple(range(1, len(ids) + 1)) and bool(ids), "executed round gaps")
    return adapter, snapshot, termination, files


@contextmanager
def readonly_ledger(original):
    """Never let SQLite open original artifacts, even in mode=ro (WAL sidecars)."""
    original = path(original)

    def fingerprint():
        return {
            suffix: digest(path(str(original) + suffix).read_bytes())
            if Path(str(original) + suffix).exists()
            else None
            for suffix in ("", "-wal", "-shm")
        }

    before = fingerprint()
    with tempfile.TemporaryDirectory(prefix="reward_workflow_readonly_") as temporary:
        copy = Path(temporary) / "ledger.sqlite3"
        for suffix in ("", "-wal", "-shm"):
            source = Path(str(original) + suffix)
            if source.exists():
                target = Path(str(copy) + suffix)
                shutil.copyfile(source, target)
                require(
                    digest(source.read_bytes()) == digest(target.read_bytes()),
                    "ledger copy changed",
                )
        with RewardLedger(copy, read_only=True) as ledger:
            yield ledger
        require(
            fingerprint() == before, "ledger or sidecar changed during verification"
        )


@contextmanager
def analysis_safety():
    """No training or network call is permitted inside analysis/aggregation."""
    with (
        patch(
            "src.rewards.runner.run_offline",
            side_effect=RuntimeError("training forbidden"),
        ),
        patch("xgboost.train", side_effect=RuntimeError("training forbidden")),
        patch("socket.socket.connect", side_effect=RuntimeError("network forbidden")),
    ):
        yield


def seal(root):
    payload = dict(schema_version="research_result_inventory_v1", files=inventory(root))
    envelope = dict(payload=payload, canonical_sha256=canonical_hash(payload))
    save(root, "result_manifest.json", envelope)
    return reference(root / "result_manifest.json")
