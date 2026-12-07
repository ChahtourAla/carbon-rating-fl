"""Safe V7 environment, synthetic demonstration, planning and read-only verification.

This entry point never executes real training or real reward analysis. Those stages
retain their separate, pinned permission gates in their existing entry points.
"""

import argparse
import importlib
import json
from pathlib import Path

from scripts import reward_workflow_v1 as wf
from src.rewards.evidence import digest, document, read_json, runtime_provenance
from src.rewards.prospective import ProspectiveAuthorization, _verify_training
from src.rewards.schema import require


def environment():
    from src.rewards.runner import _offline_environment

    _offline_environment()
    current = runtime_provenance()
    require(
        current["versions"]["xgboost"] == "3.1.3"
        and current["versions"]["flwr"] == "1.25.0",
        "unsupported V7 dependency versions",
    )
    for file in (wf.PROJECT / "src/rewards").rglob("*.py"):
        name = file.relative_to(wf.PROJECT).with_suffix("").as_posix().replace("/", ".")
        importlib.import_module(name)
    return dict(
        status="environment_verified_no_execution", provenance=current, nonpayable=True
    )


def verify_capture(file, pin):
    from scripts.reward_analysis_v1 import verify

    with wf.analysis_safety():
        config, adapter, snapshot, termination, inventory = verify(
            file, pin, require_new_output=False
        )
        proof = None
        if config["budget"]["kind"] == "prospective":
            ref = config["budget"]["reference"]
            auth = ProspectiveAuthorization(
                str(wf.path(ref["path"])), ref["sha256"], snapshot.identity
            )
            _verify_training(
                auth,
                adapter.evidence_root,
                snapshot.run_reference,
                termination.terminal_reference,
            )
            from src.rewards.registry_representation import preflight_serialization

            proof = preflight_serialization(auth, adapter.registry)
    return dict(
        schema_version="independent_capture_verification_v1",
        status="verified_exact_capture_parity",
        identity=document(snapshot.identity),
        executed_rounds=[r.round_id for r in termination.rounds],
        selected_round=termination.best_round
        if hasattr(termination, "best_round")
        else read_json((adapter.evidence_root / "run_result.json").read_bytes())[
            "best_round"
        ],
        termination=termination.reason.value,
        capture_files=len(inventory),
        registry_representation=proof,
        original_execution_status_preserved=True,
        nonpayable=True,
    )


def prepare_capture(spec_file, pin, output):
    from scripts import guarded_reward_capture_v5 as guarded
    from scripts import matched_baseline_v1 as baseline

    spec = read_json(wf.pinned(dict(path=str(spec_file), sha256=pin)))
    require(
        set(spec)
        == {
            "schema_version",
            "baseline_configuration",
            "baseline_inventory_reference",
            "capture_configuration",
        }
        and spec["schema_version"] == "guarded_capture_preparation_v1",
        "capture preparation fields/version",
    )
    config = spec["capture_configuration"]
    require(
        config["schema_version"] == "guarded_capture_v5"
        and config["wrapper_sha256"] == digest(Path(guarded.__file__).read_bytes()),
        "pinned guarded v5 required",
    )
    ref = spec["baseline_configuration"]
    binding = baseline.bind_capture(
        ref["path"], ref["sha256"], spec["baseline_inventory_reference"], config
    )
    target = wf.new_output(output)
    wf.save(target.parent, target.name, binding["capture_configuration"])
    return dict(
        configuration=wf.reference(target),
        execution_enabled=False,
        baseline=binding["classification"],
        no_live_permission_activated=True,
    )


def verify_ledger(config_file, pin, ledger_reference):
    from scripts.reward_analysis_v1 import verify
    from src.rewards.accumulation import accumulate_unpaid
    from src.rewards.completion import verify_completion
    from src.rewards.reporting import exact_document

    ref = read_json(wf.path(ledger_reference).read_bytes())
    wf.pinned(ref)
    with wf.analysis_safety():
        _, adapter, snapshot, terminal, _ = verify(
            config_file, pin, require_new_output=False
        )
        with wf.readonly_ledger(ref["path"]) as ledger:
            accumulated = accumulate_unpaid(ledger, snapshot.identity)
            completion = verify_completion(
                ledger,
                snapshot.identity,
                adapter,
                terminal_reference=terminal.terminal_reference,
            )
            require(completion.status == "verified_offline", "ledger completion held")
    return dict(
        status="verified_nonpayable_ledger",
        accumulation=accumulated.to_dict(),
        completion=exact_document(completion),
    )


def demo(output, seeds):
    # Explicit generated fixture builder, never user-selected dataset/model paths.
    # Requires this research checkout's test fixtures, not a live execution catalog.
    from scripts import aggregate_rewards_v1 as aggregate
    from tests.reward_workflow_fixtures import descriptor, fixture

    require(
        type(seeds) is list
        and 2 <= len(seeds) <= 5
        and len(set(seeds)) == len(seeds)
        and all(seed in (42, 123, 2026, 777, 1001) for seed in seeds),
        "two through five distinct synthetic research seeds required",
    )
    root = wf.new_output(output)
    root.mkdir(exist_ok=False)
    catalogs = {
        p: p.read_bytes()
        for p in (
            wf.PERMISSIONS,
            wf.PROJECT / "reward_configs/guarded_capture_approvals_v5.json",
        )
    }
    refs = []
    for i, seed in enumerate(seeds):
        case = fixture(
            root / f"synthetic_{seed}", seed, early=bool(i % 2), prospective=bool(i % 2)
        )
        refs.append(descriptor(case))
    wf.save(root, "sources.json", refs)
    report = aggregate.aggregate(refs)
    aggregate.export(report, root / "aggregate")
    require(
        all(p.read_bytes() == raw for p, raw in catalogs.items()),
        "synthetic demo changed live permissions",
    )
    wf.save(
        root,
        "demo.json",
        dict(
            schema_version="synthetic_workflow_demo_v1",
            seeds=seeds,
            generated_data_only=True,
            nonpayable=True,
            status="verified_synthetic_workflow",
        ),
    )
    return wf.seal(root)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="operation", required=True)
    commands.add_parser("environment")
    synthetic = commands.add_parser("demo")
    synthetic.add_argument("--output", required=True)
    synthetic.add_argument("--seeds", default="42,123")
    for command in ("verify-capture", "prepare-capture", "verify-ledger"):
        child = commands.add_parser(command)
        child.add_argument("--config", required=True)
        child.add_argument("--config-sha256", required=True)
        if command == "prepare-capture":
            child.add_argument("--output", required=True)
        if command == "verify-ledger":
            child.add_argument("--ledger-reference", required=True)
    args = parser.parse_args()
    if args.operation == "environment":
        result = environment()
    elif args.operation == "demo":
        result = demo(args.output, [int(value) for value in args.seeds.split(",")])
    elif args.operation == "verify-capture":
        result = verify_capture(args.config, args.config_sha256)
    elif args.operation == "prepare-capture":
        result = prepare_capture(args.config, args.config_sha256, args.output)
    else:
        result = verify_ledger(args.config, args.config_sha256, args.ledger_reference)
    print(json.dumps(result, sort_keys=True, default=str))


if __name__ == "__main__":
    main()
