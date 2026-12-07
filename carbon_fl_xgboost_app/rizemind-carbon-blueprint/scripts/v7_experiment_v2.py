"""Versioned V7 experiment preparation and source-verified paired reporting.

This tool has no training, analysis execution, approval registration or retry mode.
Historical runners and their source pins are deliberately unchanged.
"""

import argparse
import copy
from fractions import Fraction
from pathlib import Path

from scripts import aggregate_rewards_v1 as aggregate
from scripts import matched_baseline_v1 as baseline
from scripts import reward_workflow_v1 as wf
from src.rewards.evidence import document, json_bytes, read_json, runtime_provenance
from src.rewards.reporting import exact_document
from src.rewards.runner import _load_bundle
from src.rewards.schema import CalculationScope, RunIdentity, require

VERSION = "v7_experiment_preparation_v2"
EXPERIMENT = "V7_100_ROUND_EXPERIMENT_V1"
SEEDS = (42, 123, 2026, 777, 1001)
STOPPING = dict(patience=15, minimum_cycles=15, min_delta=1e-12)


def save_json(root, name, value):
    """Configuration JSON retains its existing numerical min_delta contract."""
    with (root / name).open("xb") as stream:
        stream.write(json_bytes(value))


def upgraded_manifest(original, execution_sha256=None):
    """Only the declared round ceiling and derived capacity fields may change."""
    require(original["seed"] in SEEDS, "seed outside frozen study")
    require(original["stopping"] == STOPPING, "original stopping protocol differs")
    require(original["final_test_features_included"] is False, "final test forbidden")
    config = original["resolved_run_config"]
    require(config["comparison-cycles"] == 60, "expected original 60-round version")
    result = copy.deepcopy(original)
    config = result["resolved_run_config"]
    config["comparison-cycles"] = 100
    capacity = config["budget"]
    require(
        capacity["client_count"] == capacity["clients_per_server_round"] == 3,
        "original V7 participants differ",
    )
    for key in ("comparison_cycles", "server_rounds"):
        require(capacity[key] == 60, "inconsistent old round capacity")
        capacity[key] = 100
    for key in ("total_client_updates", "total_local_boosting_steps"):
        require(capacity[key] == 180, "inconsistent old update capacity")
        capacity[key] = 300
    # This is a new preparation identity, never a claim that old results used 100.
    result["experiment_version"] = EXPERIMENT
    if execution_sha256 is not None:
        result["files"]["execution.json"] = execution_sha256
    return result


def upgraded_execution(original, target):
    result = copy.deepcopy(original)
    require(result["federated"]["comparison_cycles"] == 60, "execution maximum differs")
    require(
        result["seeds"] == list(SEEDS)
        and result["overwrite_allowed"] is False
        and result["final_test_access_during_selection"] is False,
        "execution safety differs",
    )
    require(
        result["federated"]["early_stopping_patience"] == 15
        and result["federated"]["early_stopping_minimum_cycles"] == 15,
        "execution stopping differs",
    )
    result["federated"]["comparison_cycles"] = 100
    result["experiment_version"] = EXPERIMENT
    result["configuration_path"] = str((target / "inputs/execution.json").resolve())
    result["output_root"] = str((target / "future_runs").resolve())
    return result


def validate_plan(file, pin):
    plan = read_json(wf.pinned(dict(path=str(file), sha256=pin)))
    require(
        plan["schema_version"] == VERSION and plan["experiment_id"] == EXPERIMENT,
        "wrong experiment version",
    )
    require(
        plan["execution_enabled"] is False and plan["nonpayable"] is True,
        "preparation cannot grant authority",
    )
    require(
        plan["maximum_rounds"] == 100 and plan["stopping"] == STOPPING,
        "new protocol differs",
    )
    bundle = _load_bundle(wf.path(plan["bundle_root"]), plan["manifest_sha256"])
    original = read_json(wf.pinned(plan["parent_manifest_reference"]))
    source = Path(plan["parent_manifest_reference"]["path"]).resolve().parent
    require(
        wf.digest((source / "execution.json").read_bytes())
        == original["files"]["execution.json"],
        "parent execution changed",
    )
    old_execution = read_json((source / "execution.json").read_bytes())
    new_execution = upgraded_execution(old_execution, Path(file).resolve().parent)
    require(
        read_json((wf.path(plan["bundle_root"]) / "execution.json").read_bytes())
        == new_execution,
        "unexpected execution change",
    )
    execution_pin = wf.digest(json_bytes(new_execution))
    require(
        bundle.manifest == upgraded_manifest(original, execution_pin),
        "unexpected manifest change",
    )
    require(plan["seed"] == bundle.manifest["seed"], "wrong plan seed")
    require(
        plan["source_provenance"] == runtime_provenance(), "source/environment stale"
    )
    require(
        plan["preparation_tool_sha256"] == wf.digest(Path(__file__).read_bytes()),
        "preparation tool stale",
    )
    registry = wf.pinned(plan["registry_reference"])
    require(bool(registry), "missing registry")
    ref = plan["baseline_configuration"]
    baseline.preflight(ref["path"], ref["sha256"])
    for role in ("baseline", "capture", "analysis"):
        identity = plan[role + "_identity"]
        require(
            identity["experiment_id"] == EXPERIMENT
            and identity["seed"] == plan["seed"],
            "cross-version or cross-seed identity",
        )
        wf.new_output(plan[role + "_output"], (plan["bundle_root"],))
    require(
        len(
            {
                plan[role + "_identity"]["run_id"]
                for role in ("baseline", "capture", "analysis")
            }
        )
        == 3,
        "run identities must be separate",
    )
    budget = read_json(wf.pinned(plan["prospective_inputs_reference"]))
    require(
        budget["schema_version"] == "prospective_budget_preparation_inputs_v1"
        and budget["authorization_status"] == "not_approved_not_registered"
        and budget["source_identity"] == plan["capture_identity"]
        and budget["rate_units"] == 10000
        and type(budget["rate_units"]) is int
        and budget["precision"] == "0.01"
        and budget["maximum_permitted_rounds"] == bundle.config["comparison-cycles"]
        and budget["training_policy_reference"]["sha256"] == plan["manifest_sha256"],
        "wrong prepared budget inputs",
    )
    require(
        plan["capture_prerequisites"]
        == [
            "new_verified_exact_comparable_baseline",
            "new_approved_prospective_authorization",
            "valid_run_specific_registry_proof",
            "separate_exact_live_capture_permission",
        ],
        "missing capture execution gates",
    )
    return dict(
        status="prepared_disabled",
        seed=plan["seed"],
        maximum_rounds=100,
        baseline_ready=False,
        capture_execution_ready=False,
        budget_authorized=False,
        execution_enabled=False,
    )


def prepare_seed(*, seed, parent_manifest_reference, registry_reference, output):
    require(seed in SEEDS and type(seed) is int, "unsupported frozen seed")
    source = Path(parent_manifest_reference["path"]).resolve().parent
    original = read_json(wf.pinned(parent_manifest_reference))
    require(original["seed"] == seed, "wrong original seed")
    _load_bundle(source, parent_manifest_reference["sha256"])
    target = wf.new_output(output, (source,))
    target.mkdir(parents=True, exist_ok=False)
    inputs = target / "inputs"
    inputs.mkdir()
    for name, sha in original["files"].items():
        # The existing bundle loader checked allowed roles, paths and all hashes.
        raw = (source / name).read_bytes()
        require(wf.digest(raw) == sha, "input changed during preparation")
        destination = inputs / name
        destination.parent.mkdir(parents=True, exist_ok=True)
        destination.write_bytes(raw)
    new_execution = upgraded_execution(
        read_json((source / "execution.json").read_bytes()), target
    )
    (inputs / "execution.json").write_bytes(json_bytes(new_execution))
    manifest = upgraded_manifest(
        original, wf.digest((inputs / "execution.json").read_bytes())
    )
    save_json(inputs, "manifest.json", manifest)
    manifest_pin = wf.digest((inputs / "manifest.json").read_bytes())
    _load_bundle(inputs, manifest_pin)
    identities = {
        role: RunIdentity(
            EXPERIMENT,
            f"v7_100_seed{seed}_{role}_attempt_01",
            "adaptive_v1",
            CalculationScope.SIMULATION,
            seed,
        )
        for role in ("baseline", "capture", "analysis")
    }
    outputs = {role: target / "future_runs" / role for role in identities}
    (target / "future_runs").mkdir()
    base = baseline.prepare(
        identity=identities["baseline"],
        bundle_root=inputs,
        manifest_sha256=manifest_pin,
        registry_reference=registry_reference,
        output=outputs["baseline"],
        destination=target / "baseline.disabled.json",
    )
    budget = dict(
        schema_version="prospective_budget_preparation_inputs_v1",
        authorization_status="not_approved_not_registered",
        source_identity=document(identities["capture"]),
        training_policy_reference=wf.reference(inputs / "manifest.json"),
        registry_reference=registry_reference,
        reward_policy_reference=wf.reference(
            wf.PROJECT / "reward_configs/adaptive_v1.json"
        ),
        rate_units=10000,
        precision="0.01",
        minimum_executed_rounds=1,
        maximum_permitted_rounds=100,
        maximum_rounds_path=["resolved_run_config", "comparison-cycles"],
        nonpayable=True,
        calculation_scope="simulation",
    )
    wf.save(target, "prospective_inputs.NOT_APPROVED.json", budget)
    plan = dict(
        schema_version=VERSION,
        experiment_id=EXPERIMENT,
        seed=seed,
        execution_enabled=False,
        nonpayable=True,
        maximum_rounds=100,
        stopping=STOPPING,
        parent_manifest_reference=parent_manifest_reference,
        bundle_root=str(inputs.resolve()),
        manifest_sha256=manifest_pin,
        registry_reference=registry_reference,
        source_provenance=runtime_provenance(),
        preparation_tool_sha256=wf.digest(Path(__file__).read_bytes()),
        baseline_configuration=base,
        prospective_inputs_reference=wf.reference(
            target / "prospective_inputs.NOT_APPROVED.json"
        ),
        capture_prerequisites=[
            "new_verified_exact_comparable_baseline",
            "new_approved_prospective_authorization",
            "valid_run_specific_registry_proof",
            "separate_exact_live_capture_permission",
        ],
        **{
            role + "_identity": document(identity)
            for role, identity in identities.items()
        },
        **{role + "_output": str(path.resolve()) for role, path in outputs.items()},
    )
    save_json(target, "experiment.disabled.json", plan)
    ref = wf.reference(target / "experiment.disabled.json")
    validate_plan(ref["path"], ref["sha256"])
    return ref


def verified_group(references, maximum, experiment_id):
    """Validate the version boundary before invoking the unchanged aggregator."""
    require(type(maximum) is int and maximum in (60, 100), "unknown maximum version")
    require(bool(experiment_id), "explicit experiment identity required")
    require(
        (maximum == 100) == (experiment_id == EXPERIMENT), "version identity differs"
    )
    for ref in references:
        descriptor = read_json(wf.pinned(ref))
        config = read_json(wf.pinned(descriptor["analysis_configuration"]))
        frozen = read_json(
            wf.pinned(
                dict(
                    path=str(wf.path(config["bundle_root"]) / "manifest.json"),
                    sha256=config["manifest_sha256"],
                )
            )
        )
        require(
            config["identity"]["experiment_id"] == experiment_id
            and frozen["resolved_run_config"]["comparison-cycles"] == maximum,
            "mixed experimental versions",
        )
        if maximum == 100:
            require(
                frozen.get("experiment_version") == EXPERIMENT,
                "new manifest identity missing",
            )
    report = aggregate.aggregate(references)
    return dict(experiment_id=experiment_id, maximum_rounds=maximum, result=report)


def paired_report(original_refs, new_refs, original_id):
    old = verified_group(original_refs, 60, original_id)
    new = verified_group(new_refs, 100, EXPERIMENT)
    left = {row["seed"]: row for row in old["result"]["seeds"]}
    right = {row["seed"]: row for row in new["result"]["seeds"]}
    fields = (
        "executed_rounds",
        "selected_round",
        "validation_accuracy",
        "validation_macro_f1",
        "allocation_fraction",
        "retention_fraction",
        "no_positive_fallback_frequency",
    )
    pairs = []
    for seed in sorted(left.keys() & right.keys()):
        a, b = left[seed], right[seed]
        verify_paired_sources(a, b)
        differences = {
            key: None
            if a[key] is None or b[key] is None
            else Fraction(b[key]) - Fraction(a[key])
            for key in fields
        }
        for row, maximum in ((a, 60), (b, 100)):
            require(
                1 <= row["executed_rounds"] <= maximum,
                "executed count outside version bound",
            )

        def rational(value):
            return aggregate.fraction(value) if type(value) is dict else Fraction(value)

        for key in ("standard", "normalized"):
            before, after = a["reward_gini"][key], b["reward_gini"][key]
            differences["reward_gini_" + key] = (
                None
                if before is None or after is None
                else rational(after) - rational(before)
            )
        pairs.append(
            dict(
                seed=seed,
                original=a,
                new=b,
                new_minus_original=differences,
                original_early_stopped=a["executed_rounds"] < 60,
                new_early_stopped=b["executed_rounds"] < 100,
            )
        )
    return exact_document(
        dict(
            schema_version="v7_paired_maximum_comparison_v1",
            original=old,
            new=new,
            paired_seed_count=len(pairs),
            pairs=pairs,
            nonpayable=True,
            interpretation="Matched-seed descriptive comparisons; no significance or causal claim. Each version aggregates separately; raw totals depend on actual duration.",
        )
    )


def verify_paired_sources(original_row, new_row):
    """A paired maximum comparison must not silently compare changed inputs."""
    configurations = []
    manifests = []
    for row in (original_row, new_row):
        descriptor = read_json(wf.pinned(row["descriptor_reference"]))
        config = read_json(wf.pinned(descriptor["analysis_configuration"]))
        configurations.append(config)
        manifests.append(
            read_json(
                wf.pinned(
                    dict(
                        path=str(wf.path(config["bundle_root"]) / "manifest.json"),
                        sha256=config["manifest_sha256"],
                    )
                )
            )
        )
    old, new = manifests
    require(
        new == upgraded_manifest(old, new["files"]["execution.json"]),
        "paired scientific inputs or parameters differ",
    )
    require(
        configurations[0]["reward_policy_reference"]["sha256"]
        == configurations[1]["reward_policy_reference"]["sha256"]
        and configurations[0]["registry_reference"]["sha256"]
        == configurations[1]["registry_reference"]["sha256"],
        "paired registry or reward policy differs",
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="operation", required=True)
    for name in ("prepare", "verify", "compare"):
        child = commands.add_parser(name)
        child.add_argument("--config", required=True)
        child.add_argument("--config-sha256", required=True)
    args = parser.parse_args()
    if args.operation == "verify":
        result = validate_plan(args.config, args.config_sha256)
    else:
        spec = read_json(wf.pinned(dict(path=args.config, sha256=args.config_sha256)))
        if args.operation == "prepare":
            require(
                set(spec)
                == {
                    "seed",
                    "parent_manifest_reference",
                    "registry_reference",
                    "output",
                },
                "unexpected preparation fields",
            )
            result = prepare_seed(**spec)
        else:
            require(
                set(spec)
                == {
                    "original_sources",
                    "new_sources",
                    "original_experiment_id",
                    "output",
                },
                "unexpected comparison fields",
            )
            result = paired_report(
                read_json(wf.pinned(spec["original_sources"])),
                read_json(wf.pinned(spec["new_sources"])),
                spec["original_experiment_id"],
            )
            destination = wf.new_output(spec["output"])
            destination.mkdir(parents=True, exist_ok=False)
            wf.save(destination, "paired_comparison.json", result)
    print(result)


if __name__ == "__main__":
    main()
