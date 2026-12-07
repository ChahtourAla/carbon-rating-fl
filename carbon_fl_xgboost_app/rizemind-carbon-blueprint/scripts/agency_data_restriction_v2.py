"""Prepare separate project-level Calyx or BeZero restrictions; never execute experiments."""

import argparse
import copy
import csv
import hashlib
import io
import json
import math
from collections import Counter, defaultdict
from decimal import Decimal
from fractions import Fraction
from pathlib import Path
from statistics import mean, stdev

from scripts import matched_baseline_v1 as baseline
from scripts import reward_workflow_v1 as wf
from src.rewards.evidence import document, json_bytes, runtime_provenance
from src.rewards.runner import _load_bundle
from src.rewards.schema import CalculationScope, RunIdentity, require

VERSION = "agency_data_restriction_v2"
EXPERIMENT = "V7_100_AGENCY_DATA_RESTRICTION_V2"
SEEDS = (42, 123, 777, 1001)
RATIOS = {
    "moderate": Fraction(1, 2),
    "strong": Fraction(1, 4),
    "ten_percent": Fraction(1, 10),
    "five_percent": Fraction(1, 20),
}
AGENCIES = {"calyx": 0, "bezero": 1}
STOPPING = dict(patience=15, minimum_cycles=15, min_delta=1e-12)
CAPTURE_GATES = [
    "new_same_condition_verified_exact_baseline",
    "separate_capture_approval",
    "new_registered_prospective_authorization",
    "run_specific_registry_proof",
    "exact_one_attempt_live_permission",
]


def decode(raw):
    reader = csv.DictReader(io.StringIO(raw.decode("utf-8-sig"), newline=""))
    rows = list(reader)
    require(
        bool(rows) and len(set(reader.fieldnames)) == len(reader.fieldnames),
        "invalid CSV",
    )
    return reader.fieldnames, rows


def encode(fields, rows):
    stream = io.StringIO(newline="")
    writer = csv.DictWriter(stream, fieldnames=fields, lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
    return stream.getvalue().encode("utf-8")


def stratum(row):
    return (
        row["y_encoded"],
        row["has_human_rating"],
        row["has_cadt_predicted"],
        row["label_source_type"],
    )


def project_quotas(sizes, ratio):
    """Hamilton first; fill empty strata and remove exact surplus from donors.

    The original Hamilton allocation is unchanged unless a stratum is empty.
    Donations minimize the current excess over the proportional ideal, with
    deterministic lexical stratum ties. Total projects and maximum sizes remain
    fixed. No observed model or reward outcome enters selection.
    """
    require(
        bool(sizes) and all(type(n) is int and n > 0 for n in sizes.values()),
        "invalid stratum sizes",
    )
    require(type(ratio) is Fraction and 0 < ratio < 1, "invalid project fraction")
    target = sum(sizes.values()) * ratio.numerator // ratio.denominator
    require(target >= len(sizes), "requested total cannot retain every stratum")
    ideals = {key: size * ratio for key, size in sizes.items()}
    quotas = {
        key: value.numerator // value.denominator for key, value in ideals.items()
    }
    order = sorted(sizes, key=lambda key: (-(ideals[key] % 1), key))
    for key in order[: target - sum(quotas.values())]:
        quotas[key] += 1
    original = dict(quotas)
    for key in sorted(sizes):
        if quotas[key] == 0:
            quotas[key] = 1
    while sum(quotas.values()) > target:
        donors = [key for key in sizes if quotas[key] > 1]
        require(bool(donors), "minimum-one donation infeasible")
        donor = min(donors, key=lambda key: (-(quotas[key] - ideals[key]), key))
        quotas[donor] -= 1
    require(
        sum(quotas.values()) == target
        and all(1 <= quotas[key] <= sizes[key] for key in sizes),
        "invalid bounded quotas",
    )
    return quotas, original


def nested_groups(rows, seed, *, agency, conditions=None):
    """Hamilton quotas by class/source; deterministic SHA ordering within strata.

    Fractions refer to unique projects. Mixed-stratum projects fail closed rather
    than silently splitting projects or inventing a representative class.
    """
    require(type(seed) is int and seed in SEEDS, "unsupported control seed")
    require(agency in AGENCIES, "unsupported target agency")
    conditions = tuple(RATIOS) if conditions is None else tuple(conditions)
    require(
        bool(conditions)
        and len(set(conditions)) == len(conditions)
        and set(conditions) <= set(RATIOS),
        "invalid conditions",
    )
    groups = defaultdict(list)
    for row in rows:
        require(
            row["split"] == "train" and row["project_group_id"], "invalid training row"
        )
        require(row["y_encoded"] in ("0", "1", "2"), "invalid class")
        require(row["agency_name"].lower() == agency, "wrong agency")
        weight = Decimal(row["sample_weight"])
        require(weight.is_finite() and weight > 0, "invalid sample weight")
        groups[row["project_group_id"]].append(row)
    require(bool(groups), "empty local data")
    strata = defaultdict(list)
    for group, members in groups.items():
        keys = {stratum(row) for row in members}
        require(
            len(keys) == 1,
            "mixed class/source project requires a separate sampling protocol",
        )
        strata[next(iter(keys))].append(group)
    for values in strata.values():
        values.sort(
            key=lambda group: hashlib.sha256(
                f"sylvera_data_restriction_v1:{seed}:{group}".encode()
            ).hexdigest()
        )
    result = {}
    for name, ratio in RATIOS.items():
        if name not in conditions:
            continue
        quotas, _ = project_quotas(
            {key: len(values) for key, values in strata.items()}, ratio
        )
        result[name] = {
            group for key, values in strata.items() for group in values[: quotas[key]]
        }
    chain = [set(groups), *result.values()]
    require(
        all(b < a for a, b in zip(chain, chain[1:])),
        "non-nested or degenerate restrictions",
    )
    return result


def summary(rows):
    return dict(
        rows=len(rows),
        projects=len({r["project_group_id"] for r in rows}),
        class_source_counts={
            json.dumps(key): count
            for key, count in sorted(Counter(stratum(r) for r in rows).items())
        },
        sample_weight_sum=str(
            sum((Decimal(r["sample_weight"]) for r in rows), Decimal(0))
        ),
    )


def restricted_files(source, manifest, seed, condition, target, *, agency):
    require(agency in AGENCIES, "unsupported target agency")
    train = f"clients/{AGENCIES[agency]}_{agency}_train.csv"
    require(manifest["seed"] == seed and seed in SEEDS, "wrong seed")
    require(
        manifest["experiment_version"] == "V7_100_ROUND_EXPERIMENT_V1",
        "wrong parent experiment",
    )
    require(
        manifest["stopping"] == STOPPING
        and manifest["resolved_run_config"]["comparison-cycles"] == 100,
        "changed stopping",
    )
    require(manifest["final_test_features_included"] is False, "final test forbidden")
    require(condition in RATIOS, "unknown restriction")
    raw = {}
    for name, pin in manifest["files"].items():
        path = (source / name).resolve()
        require(path.is_relative_to(source.resolve()), "unsafe input path")
        raw[name] = path.read_bytes()
        require(wf.digest(raw[name]) == pin, "parent input changed")
    fields, rows = decode(raw[train])
    selected = nested_groups(rows, seed, agency=agency, conditions=(condition,))[
        condition
    ]
    kept = [row for row in rows if row["project_group_id"] in selected]
    project_strata = {row["project_group_id"]: stratum(row) for row in rows}
    sizes = Counter(project_strata.values())
    bounded, original = project_quotas(sizes, RATIOS[condition])
    quota_records = [
        dict(
            stratum=list(key),
            full_projects=sizes[key],
            ideal_projects=str(sizes[key] * RATIOS[condition]),
            unconstrained_hamilton_projects=original[key],
            retained_projects=bounded[key],
            adjustment=bounded[key] - original[key],
        )
        for key in sorted(sizes)
    ]
    raw[train] = encode(fields, kept)
    columns, clients = decode(raw["client_manifest.csv"])
    require(
        [(r["partition_id"], r["agency"]) for r in clients]
        == [("0", "calyx"), ("1", "bezero"), ("2", "sylvera")],
        "wrong participant order",
    )
    counts = {
        "sample_count": len(kept),
        "human_count": sum(r["has_human_rating"] == "1" for r in kept),
        "cadt_count": sum(r["has_cadt_predicted"] == "1" for r in kept),
        **{
            f"tier_{label + 1}_count": sum(r["y_encoded"] == str(label) for r in kept)
            for label in range(3)
        },
    }
    clients[AGENCIES[agency]].update({key: str(value) for key, value in counts.items()})
    raw["client_manifest.csv"] = encode(columns, clients)
    execution = json.loads(raw["execution.json"])
    require(
        execution["overwrite_allowed"] is False
        and execution["final_test_access_during_selection"] is False,
        "unsafe parent execution",
    )
    execution.update(
        experiment_version=EXPERIMENT,
        configuration_path=str((target / "inputs/execution.json").resolve()),
        output_root=str((target / "future_runs").resolve()),
    )
    raw["execution.json"] = json_bytes(execution)
    new = copy.deepcopy(manifest)
    new["experiment_version"] = EXPERIMENT
    new["files"] = {name: wf.digest(data) for name, data in raw.items()}
    new["controlled_restriction"] = dict(
        version=VERSION,
        condition=condition,
        target_agency=agency,
        sampling_rule="hamilton_minimum_one_v1",
        project_fraction=str(RATIOS[condition]),
        parent_manifest_sha256=wf.digest((source / "manifest.json").read_bytes()),
    )
    return (
        raw,
        new,
        dict(
            full=summary(rows),
            restricted=summary(kept),
            selected_project_ids=sorted(selected),
            quota_records=quota_records,
        ),
    )


def prepare(*, parent_plan, parent_sha256, output, agency, conditions=None):
    """Publish disabled single-agency baseline plans; never execute or register."""
    require(agency in AGENCIES, "unsupported target agency")
    conditions = tuple(RATIOS) if conditions is None else tuple(conditions)
    require(
        bool(conditions)
        and len(set(conditions)) == len(conditions)
        and set(conditions) <= set(RATIOS),
        "invalid conditions",
    )
    parent = json.loads(wf.pinned(dict(path=str(parent_plan), sha256=parent_sha256)))
    seed = parent["seed"]
    require(seed in SEEDS and type(seed) is int, "unsupported paired control")
    source = wf.path(parent["bundle_root"])
    frozen = wf.pinned(
        dict(path=str(source / "manifest.json"), sha256=parent["manifest_sha256"])
    )
    original = json.loads(frozen)
    require(
        parent["source_provenance"] == runtime_provenance(),
        "parent source/environment changed",
    )
    _load_bundle(source, parent["manifest_sha256"])
    target = wf.new_output(output, (source, Path(parent_plan).parent))
    # Check sampling and all inputs before creating any new output.
    prepared = {
        condition: restricted_files(
            source, original, seed, condition, target / condition, agency=agency
        )
        for condition in conditions
    }
    target.mkdir(parents=True, exist_ok=False)
    refs = []
    for condition, (files, manifest, selection) in prepared.items():
        root = target / condition
        inputs = root / "inputs"
        inputs.mkdir(parents=True)
        for name, data in files.items():
            destination = inputs / name
            destination.parent.mkdir(parents=True, exist_ok=True)
            destination.write_bytes(data)
        (inputs / "manifest.json").write_bytes(json_bytes(manifest))
        pin = wf.digest((inputs / "manifest.json").read_bytes())
        bundle = _load_bundle(inputs, pin)
        bundle.validation()
        for partition in range(3):
            bundle.client(partition)
        (root / "future_runs").mkdir()
        identities = {
            role: RunIdentity(
                EXPERIMENT,
                f"{agency}_{condition}_seed{seed}_{role}_01",
                "adaptive_v1",
                CalculationScope.SIMULATION,
                seed,
            )
            for role in ("baseline", "capture", "analysis")
        }
        base = baseline.prepare(
            identity=identities["baseline"],
            bundle_root=inputs,
            manifest_sha256=pin,
            registry_reference=parent["registry_reference"],
            output=root / "future_runs/baseline",
            destination=root / "baseline.disabled.json",
        )
        budget = dict(
            schema_version="prospective_budget_preparation_inputs_v1",
            authorization_status="not_approved_not_registered",
            source_identity=document(identities["capture"]),
            training_policy_reference=wf.reference(inputs / "manifest.json"),
            registry_reference=parent["registry_reference"],
            reward_policy_reference=wf.reference(
                wf.PROJECT / "reward_configs/adaptive_v1.json"
            ),
            rate_units=10000,
            precision="0.01",
            maximum_permitted_rounds=100,
            minimum_executed_rounds=1,
            maximum_rounds_path=["resolved_run_config", "comparison-cycles"],
            nonpayable=True,
            calculation_scope="simulation",
        )
        wf.save(root, "prospective_inputs.NOT_APPROVED.json", budget)
        plan = dict(
            schema_version=VERSION,
            experiment_id=EXPERIMENT,
            seed=seed,
            condition=condition,
            target_agency=agency,
            execution_enabled=False,
            capture_configuration_prepared=False,
            nonpayable=True,
            parent_plan_reference=dict(
                path=str(Path(parent_plan).resolve()), sha256=parent_sha256
            ),
            parent_manifest_reference=dict(
                path=str(source / "manifest.json"), sha256=parent["manifest_sha256"]
            ),
            baseline_configuration=base,
            registry_reference=parent["registry_reference"],
            bundle_root=str(inputs.resolve()),
            manifest_sha256=pin,
            selection=selection,
            source_provenance=runtime_provenance(),
            tool_sha256=wf.digest(Path(__file__).read_bytes()),
            identities={
                role: document(identity) for role, identity in identities.items()
            },
            prospective_inputs_reference=wf.reference(
                root / "prospective_inputs.NOT_APPROVED.json"
            ),
            capture_prerequisites=CAPTURE_GATES,
            historical_files_are_parent_context_only=True,
        )
        (root / "restriction.disabled.json").write_bytes(json_bytes(plan))
        ref = wf.reference(root / "restriction.disabled.json")
        verify(ref["path"], ref["sha256"])
        refs.append(ref)
    return refs


def verify(file, pin):
    plan = json.loads(wf.pinned(dict(path=str(file), sha256=pin)))
    require(
        plan["schema_version"] == VERSION
        and plan["experiment_id"] == EXPERIMENT
        and plan["execution_enabled"] is False
        and plan["nonpayable"] is True,
        "invalid disabled plan",
    )
    require(
        plan["tool_sha256"] == wf.digest(Path(__file__).read_bytes())
        and plan["source_provenance"] == runtime_provenance(),
        "source changed",
    )
    agency = plan["target_agency"]
    require(agency in AGENCIES, "unsupported target agency")
    parent = json.loads(wf.pinned(plan["parent_plan_reference"]))
    require(
        parent["manifest_sha256"] == plan["parent_manifest_reference"]["sha256"]
        and parent["seed"] == plan["seed"],
        "wrong parent binding",
    )
    original = json.loads(wf.pinned(plan["parent_manifest_reference"]))
    root = Path(file).resolve().parent
    files, manifest, selection = restricted_files(
        Path(plan["parent_manifest_reference"]["path"]).parent,
        original,
        plan["seed"],
        plan["condition"],
        root,
        agency=agency,
    )
    require(selection == plan["selection"], "selection changed")
    require(
        plan["bundle_root"] == str((root / "inputs").resolve()),
        "unsafe bundle destination",
    )
    for name, expected in files.items():
        require(
            (root / "inputs" / name).read_bytes() == expected,
            "unexpected condition input change",
        )
    require(
        (root / "inputs/manifest.json").read_bytes() == json_bytes(manifest),
        "condition manifest changed",
    )
    require(
        wf.digest(json_bytes(manifest)) == plan["manifest_sha256"],
        "wrong condition pin",
    )
    base = json.loads(wf.pinned(plan["baseline_configuration"]))
    require(
        base["identity"] == plan["identities"]["baseline"]
        and base["manifest_sha256"] == plan["manifest_sha256"]
        and base["registry_reference"] == parent["registry_reference"]
        and base["bundle_root"] == plan["bundle_root"]
        and base["attempt_directory"] == str((root / "future_runs/baseline").resolve())
        and plan["registry_reference"] == parent["registry_reference"]
        and plan["capture_prerequisites"] == CAPTURE_GATES
        and plan["historical_files_are_parent_context_only"] is True
        and set(plan["identities"]) == {"baseline", "capture", "analysis"},
        "wrong baseline binding",
    )
    for role, identity in plan["identities"].items():
        require(
            identity
            == document(
                RunIdentity(
                    EXPERIMENT,
                    f"{agency}_{plan['condition']}_seed{plan['seed']}_{role}_01",
                    "adaptive_v1",
                    CalculationScope.SIMULATION,
                    plan["seed"],
                )
            ),
            "wrong condition identity",
        )
    budget = json.loads(wf.pinned(plan["prospective_inputs_reference"]))
    require(
        budget["source_identity"] == plan["identities"]["capture"]
        and budget["training_policy_reference"]
        == wf.reference(root / "inputs/manifest.json")
        and budget["registry_reference"] == parent["registry_reference"]
        and budget["reward_policy_reference"]
        == wf.reference(wf.PROJECT / "reward_configs/adaptive_v1.json")
        and type(budget["rate_units"]) is int
        and budget["rate_units"] == 10000
        and budget["precision"] == "0.01"
        and budget["maximum_permitted_rounds"] == 100
        and budget["minimum_executed_rounds"] == 1
        and budget["maximum_rounds_path"]
        == ["resolved_run_config", "comparison-cycles"]
        and budget["calculation_scope"] == "simulation"
        and budget["authorization_status"] == "not_approved_not_registered"
        and budget["nonpayable"] is True,
        "invalid prospective inputs",
    )
    require(
        plan["capture_configuration_prepared"] is False, "capture not yet preparable"
    )
    baseline.preflight(
        plan["baseline_configuration"]["path"], plan["baseline_configuration"]["sha256"]
    )
    return dict(
        status="prepared_execution_disabled",
        seed=plan["seed"],
        condition=plan["condition"],
        selection=selection,
    )


def paired_summary(full, restricted):
    """Summarize one per-seed measurement; never pool training rounds as seeds."""
    require(
        set(full) == set(restricted) == set(SEEDS),
        "four complete matched seeds required",
    )
    differences = [restricted[seed] - full[seed] for seed in SEEDS]
    require(
        all(math.isfinite(value) for value in differences),
        "nonfinite paired observation",
    )
    return dict(
        seed_count=len(SEEDS),
        mean_change=mean(differences),
        sample_sd_change=stdev(differences),
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    prep = commands.add_parser("prepare")
    prep.add_argument("--parent-plan", required=True)
    prep.add_argument("--parent-sha256", required=True)
    prep.add_argument("--output", required=True)
    prep.add_argument("--agency", choices=tuple(AGENCIES), required=True)
    prep.add_argument("--condition", choices=tuple(RATIOS), action="append")
    check = commands.add_parser("verify")
    check.add_argument("--config", required=True)
    check.add_argument("--config-sha256", required=True)
    args = parser.parse_args()
    if args.command == "prepare":
        result = prepare(
            parent_plan=args.parent_plan,
            parent_sha256=args.parent_sha256,
            output=args.output,
            agency=args.agency,
            conditions=args.condition,
        )
    else:
        result = verify(args.config, args.config_sha256)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
