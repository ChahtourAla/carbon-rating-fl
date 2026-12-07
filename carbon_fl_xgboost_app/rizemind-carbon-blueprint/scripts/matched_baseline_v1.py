"""Prepare/verify frozen matched baselines; execution requires a separate permission."""

import argparse
import shutil
import tempfile
from pathlib import Path
from unittest.mock import patch

from scripts import reward_workflow_v1 as wf
from scripts.seed2026_baseline import observe_strategy
from scripts.seed2026_baseline import verify as independent_verify
from src.rewards import runner
from src.rewards.adapters.v7 import _validate_stopping_configuration
from src.rewards.evidence import (
    EvidenceStore,
    _registry,
    _write_new,
    document,
    json_bytes,
    read_json,
    runtime_provenance,
)
from src.rewards.schema import CalculationScope, RunIdentity, require

VERSION = "matched_baseline_orchestration_v1"
MINIMUM_FREE_BYTES = 5 * 1024**3  # Preserve the existing matched-baseline floor.
FIELDS = {
    "minimum_free_bytes",
    "orchestration_sha256",
    "schema_version",
    "identity",
    "bundle_root",
    "manifest_sha256",
    "registry_reference",
    "attempt_directory",
    "source_sha256",
    "environment",
    "nonpayable",
    "capture_evidence",
    "maximum_rounds",
}


def prepare(
    *,
    identity,
    bundle_root,
    manifest_sha256,
    registry_reference,
    output,
    destination,
    minimum_free_bytes=MINIMUM_FREE_BYTES,
):
    """Create a disabled plan; never a training approval or inferred duration."""
    current = runtime_provenance()
    bundle = runner._load_bundle(wf.path(bundle_root), manifest_sha256)
    require(
        identity.seed == bundle.manifest["seed"] == bundle.params["seed"],
        "wrong baseline seed",
    )
    config = dict(
        orchestration_sha256=wf.orchestration_pins(),
        schema_version=VERSION,
        identity=document(identity),
        bundle_root=str(wf.path(bundle_root)),
        manifest_sha256=manifest_sha256,
        registry_reference=registry_reference,
        attempt_directory=str(wf.new_output(output, (bundle_root,))),
        source_sha256=current["source_sha256"],
        environment={k: current[k] for k in ("python", "platform", "versions")},
        nonpayable=True,
        capture_evidence=False,
        maximum_rounds=bundle.config["comparison-cycles"],
        minimum_free_bytes=minimum_free_bytes,
    )
    # Verify every semantic field before publishing a new immutable configuration.
    _check(config, identity)
    target = wf.new_output(destination, (bundle_root, output))
    wf.save(target.parent, target.name, config)
    return wf.reference(target)


def _check(config, identity, *, fresh=True):
    require(
        set(config) == FIELDS and config["capture_evidence"] is False,
        "capture-disabled baseline configuration required",
    )
    require(
        identity.scope is CalculationScope.SIMULATION and config["nonpayable"] is True,
        "baseline simulation only",
    )
    current = runtime_provenance()
    require(
        config["source_sha256"] == current["source_sha256"]
        and config["environment"]
        == {k: current[k] for k in ("python", "platform", "versions")},
        "baseline source/environment changed",
    )
    root = wf.path(config["bundle_root"])
    bundle = runner._load_bundle(root, config["manifest_sha256"])
    require(
        identity.seed == bundle.manifest["seed"] == bundle.params["seed"],
        "wrong frozen seed",
    )
    require(
        identity.seed in read_json((root / "execution.json").read_bytes())["seeds"],
        "seed not explicitly frozen",
    )
    _validate_stopping_configuration(bundle.manifest["stopping"])
    require(
        type(config["maximum_rounds"]) is int
        and config["maximum_rounds"] == bundle.config["comparison-cycles"],
        "frozen maximum changed",
    )
    registry = _registry(read_json(wf.pinned(config["registry_reference"])))
    require(
        [(p.agency_id, p.partition_id) for p in registry.agencies]
        == [("calyx", 0), ("bezero", 1), ("sylvera", 2)],
        "V7 registry mismatch",
    )
    output = (
        wf.new_output(config["attempt_directory"], (root,))
        if fresh
        else wf.path(config["attempt_directory"])
    )
    require(
        type(config["minimum_free_bytes"]) is int
        and config["minimum_free_bytes"] >= MINIMUM_FREE_BYTES,
        "baseline disk floor cannot be weakened",
    )
    require(
        shutil.disk_usage(output.parent).free >= config["minimum_free_bytes"],
        "insufficient baseline disk space",
    )
    runner._offline_environment()
    bundle.validation()
    return registry, root, output


def preflight(file, expected):
    config, identity = wf.read_config(file, expected, VERSION)
    registry, root, output = _check(config, identity)
    return config, identity, registry, root, output


def verify(file, expected, inventory_reference):
    config, identity = wf.read_config(file, expected, VERSION)
    _check(config, identity, fresh=False)
    root = wf.path(config["attempt_directory"]) / "capture_disabled"
    with wf.analysis_safety():
        result = independent_verify(root, inventory_reference, config)
    wf.read_config(file, expected, VERSION)
    return result


def bind_capture(file, expected, inventory_reference, capture_config):
    """Return a newly pinned disabled binding; never activate a guarded catalog."""
    classification = verify(file, expected, inventory_reference)
    config, identity = wf.read_config(file, expected, VERSION)
    require(
        capture_config["identity"]["seed"] == identity.seed
        and capture_config["identity"]["run_id"] != identity.run_id,
        "cross-seed or reused baseline identity",
    )
    require(
        capture_config["manifest_sha256"] == config["manifest_sha256"]
        and capture_config["source_sha256"] == config["source_sha256"]
        and capture_config["registry_reference"] == config["registry_reference"],
        "capture baseline provenance differs",
    )
    version = capture_config.get("schema_version")
    require(
        version in ("guarded_capture_v4", "guarded_capture_v5"),
        "unsupported guarded runner version",
    )
    if version == "guarded_capture_v5":
        from scripts import guarded_reward_capture_v5 as guarded
    else:
        from scripts import guarded_reward_capture_v4 as guarded

    require(
        capture_config.get("schema_version") == version
        and capture_config.get("wrapper_sha256")
        == wf.digest(Path(guarded.__file__).read_bytes()),
        "unsupported/unpinned guarded runner",
    )
    bound = {
        **capture_config,
        "baseline_root": str(wf.path(config["attempt_directory"]) / "capture_disabled"),
        "baseline_inventory_reference": inventory_reference,
    }
    with tempfile.TemporaryDirectory(prefix="disabled_capture_binding_") as temporary:
        root = Path(temporary)
        wf.save(root, "capture.json", bound)
        ref = wf.reference(root / "capture.json")
        wf.save(
            root,
            "disabled_catalog.json",
            dict(
                schema_version=version.replace("capture_v", "capture_approvals_v"),
                approvals=[
                    dict(
                        identity=bound["identity"],
                        configuration_sha256=ref["sha256"],
                        prospective_sha256=bound["prospective_reference"]["sha256"],
                        execution_enabled=False,
                    )
                ],
            ),
        )
        with patch.object(guarded, "APPROVALS", root / "disabled_catalog.json"):
            guarded.preflight(root / "capture.json")
    return dict(
        classification=classification["classification"],
        execution_enabled=False,
        baseline_root=str(wf.path(config["attempt_directory"]) / "capture_disabled"),
        baseline_inventory_reference=inventory_reference,
        capture_configuration=bound,
        capture_configuration_sha256=ref["sha256"],
        guarded_runner_verified=True,
    )


def execute(file, expected, *, approved=False):
    config, _ = wf.read_config(file, expected, VERSION)
    wf.authorize(file, expected, config, "matched_baseline", approved=approved)
    config, identity, registry, bundle_root, attempt = preflight(file, expected)
    from scripts.diagnose_reward_commit import probe

    require(
        probe(attempt.parent, "closed_file")["success"], "filesystem preflight failed"
    )
    attempt.mkdir(exist_ok=False)
    wf.save(
        attempt,
        "attempt_inputs.json",
        dict(
            configuration=config,
            provenance=runtime_provenance(),
            capture_evidence=False,
        ),
    )
    output, records = attempt / "capture_disabled", []
    try:
        with (
            patch.object(
                runner,
                "_make_strategy",
                observe_strategy(runner._make_strategy, output, records),
            ),
            patch.object(
                EvidenceStore,
                "begin_round",
                side_effect=RuntimeError("reward capture forbidden in baseline"),
            ),
            patch(
                "socket.socket.connect", side_effect=RuntimeError("network forbidden")
            ),
        ):
            result = runner.run_offline(
                bundle_root=bundle_root,
                expected_manifest_sha256=config["manifest_sha256"],
                identity=identity,
                registry=registry,
                output=output,
                capture_evidence=False,
            )
        require(
            len(records) == result.completed_rounds and not result.round_manifests,
            "baseline observer coverage mismatch",
        )
        _write_new(
            output, "round_predictions.json", json_bytes(list(result.round_predictions))
        )
        _write_new(output, "baseline_observations.json", json_bytes(records))
        require(
            runtime_provenance()["source_sha256"] == config["source_sha256"],
            "source changed during baseline",
        )
        inventory = dict(
            schema_version="guarded_baseline_inventory_v1", files=wf.inventory(output)
        )
        _write_new(attempt, "baseline_inventory_v1.json", json_bytes(inventory))
        ref = wf.reference(attempt / "baseline_inventory_v1.json")
        assessment = verify(file, expected, ref)
        wf.save(attempt, "baseline_verification.json", assessment)
        return assessment
    except BaseException as exc:
        wf.save(
            attempt,
            "baseline_failure.json",
            dict(
                status="failed",
                exception=type(exc).__name__,
                reason=str(exc),
                retry=False,
                capture_evidence=False,
            ),
        )
        raise


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True)
    parser.add_argument("--config-sha256", required=True)
    parser.add_argument(
        "--inventory", help="Pinned inventory JSON reference file for verification"
    )
    parser.add_argument("--execute-approved-baseline", action="store_true")
    parser.add_argument(
        "--prepare",
        action="store_true",
        help="Read a pinned matched_baseline_preparation_v1 specification; write only a disabled configuration",
    )
    args = parser.parse_args()
    require(
        sum((args.prepare, args.execute_approved_baseline, bool(args.inventory))) <= 1,
        "choose one baseline operation",
    )
    if args.prepare:
        spec = read_json(wf.pinned(dict(path=args.config, sha256=args.config_sha256)))
        require(
            set(spec)
            == {
                "schema_version",
                "identity",
                "bundle_root",
                "manifest_sha256",
                "registry_reference",
                "output",
                "destination",
            }
            and spec["schema_version"] == "matched_baseline_preparation_v1",
            "baseline preparation fields",
        )
        body = spec["identity"]
        require(body["scope"] == "simulation", "simulation only")
        identity = RunIdentity(**{**body, "scope": CalculationScope.SIMULATION})
        print(
            prepare(
                identity=identity,
                **{
                    k: spec[k]
                    for k in (
                        "bundle_root",
                        "manifest_sha256",
                        "registry_reference",
                        "output",
                        "destination",
                    )
                },
            )
        )
    elif args.execute_approved_baseline:
        print(execute(args.config, args.config_sha256, approved=True))
    elif args.inventory:
        print(
            verify(
                args.config,
                args.config_sha256,
                read_json(wf.path(args.inventory).read_bytes()),
            )
        )
    else:
        preflight(args.config, args.config_sha256)
        print("verified_no_training")


if __name__ == "__main__":
    main()
