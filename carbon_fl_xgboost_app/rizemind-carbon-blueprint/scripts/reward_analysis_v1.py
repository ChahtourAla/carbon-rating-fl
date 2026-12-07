"""Versioned offline V7 reward analysis; verification is the default, never training."""

import argparse

from scripts import reward_workflow_v1 as wf
from scripts.guarded_reward_capture_v4 import verify_baseline
from src.rewards.accumulation import accumulate_unpaid
from src.rewards.allocation import allocate_adaptive, shapley_result_sha256
from src.rewards.budget import load_budget_binding
from src.rewards.comparison import compare_policies
from src.rewards.completion import verify_completion
from src.rewards.evidence import (
    _write_new,
    read_json,
    read_reference,
    runtime_provenance,
)
from src.rewards.fairness import analyze_fairness
from src.rewards.framework import (
    ExactLimits,
    RoundRequest,
    allocate_initial_round,
    evaluate_round,
)
from src.rewards.metrics import EvaluationSpec
from src.rewards.prospective import (
    ProspectiveAuthorization,
    _verify_training,
    required_prospective_pin,
    resolve_budget_schedule,
)
from src.rewards.reporting import export_report, make_report
from src.rewards.schema import ArtifactReference, require
from src.rewards.settlement import prepare_settlement, validate_settlement_draft
from src.rewards.shapley import calculate_shapley, utility_set_sha256
from src.rewards.storage import RewardLedger

VERSION = "reward_analysis_orchestration_v1"
FIELDS = {
    "evidence_kind",
    "orchestration_sha256",
    "schema_version",
    "identity",
    "nonpayable",
    "capture_root",
    "capture_inventory",
    "bundle_root",
    "manifest_sha256",
    "registry_reference",
    "reward_policy_reference",
    "run_reference",
    "terminal_reference",
    "source_sha256",
    "baseline",
    "budget",
    "output",
}


def verify(file, expected, *, require_new_output=True):
    """Read-only and deterministic: never resolve a schedule or create outputs."""
    config, identity = wf.read_config(file, expected, VERSION)
    require(set(config) == FIELDS, "analysis configuration fields")
    require(
        config["evidence_kind"]
        in ("verified_synthetic_test_data", "verified_offline_experiment_evidence"),
        "analysis evidence kind required",
    )
    adapter, snapshot, termination, files = wf.verify_capture(config, identity)
    bundle = wf._load_bundle(wf.path(config["bundle_root"]), config["manifest_sha256"])
    baseline = config["baseline"]
    require(
        set(baseline) == {"root", "inventory_reference"}, "baseline binding required"
    )
    result = verify_baseline(
        wf.path(baseline["root"]),
        baseline["inventory_reference"],
        identity=identity,
        bundle_manifest_sha256=config["manifest_sha256"],
        configuration=bundle.config,
        stopping=bundle.manifest["stopping"],
        provenance=runtime_provenance(),
    )
    summary = read_json((adapter.evidence_root / "run_result.json").read_bytes())
    for key in (
        "completed_rounds",
        "best_round",
        "training_status",
        "round_model_sha256",
    ):
        require(result[key] == summary[key], "capture/baseline parity mismatch: " + key)
    require(
        (wf.path(baseline["root"]) / "history.json").read_bytes()
        == (adapter.evidence_root / "history.json").read_bytes(),
        "capture/baseline metric mismatch",
    )
    probabilities = wf.path(baseline["root"]) / "round_predictions.json"
    if probabilities.exists():
        baseline_predictions = read_json(probabilities.read_bytes())
        for i, round_info in enumerate(termination.rounds):
            manifest = read_json(
                (
                    adapter.evidence_root / round_info.evidence_reference.path
                ).read_bytes()
            )
            # Existing evidence verifier already checks probabilities against models.
            from src.rewards.evidence import validate_round_evidence

            evidence = validate_round_evidence(
                adapter.evidence_root,
                i + 1,
                identity=identity,
                expected_run_manifest_sha256=snapshot.run_reference.sha256,
                expected_round_manifest_sha256=round_info.evidence_reference.sha256,
                validation_matrix=bundle.validation(),
                bundle_root=wf.path(config["bundle_root"]),
            )
            require(
                evidence.completed and bool(manifest), "incomplete capture evidence"
            )
            predicted = read_json(
                (
                    adapter.evidence_root / manifest["validation_predictions"]["path"]
                ).read_bytes()
            )
            require(
                predicted == baseline_predictions[i],
                "capture/baseline prediction mismatch",
            )
    budget = config["budget"]
    require(set(budget) == {"kind", "reference"}, "budget binding fields")
    ref = budget["reference"]
    if budget["kind"] == "prospective":
        authorization = ProspectiveAuthorization(
            str(wf.path(ref["path"])), ref["sha256"], identity
        )
        require(
            authorization.payload["rate_units"] == 10000
            and authorization.payload["precision"] == "0.01",
            "unsupported approved rate/precision",
        )
        _verify_training(
            authorization,
            adapter.evidence_root,
            snapshot.run_reference,
            termination.terminal_reference,
        )
    else:
        require(budget["kind"] == "exact", "unsupported budget format")
        binding = load_budget_binding(
            wf.path(ref["path"]),
            expected_canonical_sha256=ref["sha256"],
            identity=identity,
            evidence_root=adapter.evidence_root,
        )
        require(
            binding.schedule == tuple((r.round_id, 10000) for r in termination.rounds)
            and str(binding.precision) == "0.01",
            "exact schedule differs from executed rounds",
        )
    if require_new_output:
        wf.new_output(
            config["output"],
            (config["capture_root"], config["bundle_root"], baseline["root"]),
        )
    return config, adapter, snapshot, termination, files


def execute(file, expected, *, approved=False):
    config, _ = wf.read_config(file, expected, VERSION)
    wf.authorize(file, expected, config, "reward_analysis", approved=approved)
    with wf.analysis_safety():
        config, adapter, snapshot, termination, before = verify(file, expected)
        identity = snapshot.identity
        if config["budget"]["kind"] == "prospective":
            require(
                required_prospective_pin(identity)
                == config["budget"]["reference"]["sha256"],
                "prospective requirement is not registered",
            )
        output = wf.new_output(
            config["output"],
            (config["capture_root"], config["bundle_root"], config["baseline"]["root"]),
        )
        output.mkdir(exist_ok=False)
        try:
            ref = config["budget"]["reference"]
            if config["budget"]["kind"] == "prospective":
                auth = ProspectiveAuthorization(
                    str(wf.path(ref["path"])), ref["sha256"], identity
                )
                binding = resolve_budget_schedule(
                    auth,
                    evidence_root=adapter.evidence_root,
                    run_reference=snapshot.run_reference,
                    terminal_reference=termination.terminal_reference,
                    destination=output / "resolved_budget_schedule_v1.json",
                )
                request_version = "framework_prospective_v3"
            else:
                binding = load_budget_binding(
                    wf.path(ref["path"]),
                    expected_canonical_sha256=ref["sha256"],
                    identity=identity,
                    evidence_root=adapter.evidence_root,
                )
                request_version = "framework_budget_v2"
            require(
                binding.schedule
                == tuple((r.round_id, 10000) for r in termination.rounds),
                "verified budget coverage differs",
            )
            allocations = []
            for entry in termination.rounds:
                request = RoundRequest(
                    identity,
                    entry.round_id,
                    snapshot.registry,
                    snapshot.policy,
                    adapter.adapter_id,
                    snapshot.run_reference,
                    entry.evidence_reference,
                    request_version,
                    binding,
                )
                budget = dict(binding.schedule)[entry.round_id]
                if entry.round_id == 1:
                    allocation = allocate_initial_round(adapter, request, budget)
                else:
                    artifacts = adapter.reconstruct_round(request, ExactLimits())
                    require(
                        len(artifacts) == 2 ** len(snapshot.registry.ids) == 8,
                        "V7 requires eight exact coalitions",
                    )
                    for artifact in artifacts:
                        model_name = "coalition_models/" + artifact.sha256 + ".json"
                        target = output / model_name
                        if wf.native_path(target).exists():
                            require(
                                read_reference(
                                    output,
                                    ArtifactReference(model_name, artifact.sha256),
                                )
                                == artifact.payload,
                                "reconstructed model conflict",
                            )
                        else:
                            _write_new(output, model_name, artifact.payload)
                    utility = evaluate_round(
                        adapter, request, EvaluationSpec("macro_f1", (0, 1, 2))
                    )
                    require(
                        tuple(a.sha256 for a in artifacts)
                        == tuple(s.model_reference.sha256 for s in utility.scores),
                        "coalition references differ",
                    )
                    for score in utility.scores:
                        read_reference(output, score.model_reference)
                    signed = calculate_shapley(
                        utility,
                        expected_request=request,
                        expected_utility_sha256=utility_set_sha256(utility),
                    )
                    require(signed.efficiency_verified, "exact attribution held")
                    allocation = allocate_adaptive(
                        signed,
                        expected_request=request,
                        expected_attribution_sha256=shapley_result_sha256(signed),
                        budget_units=budget,
                    )
                    wf.save(
                        output, f"round_{entry.round_id:06d}_utilities.json", utility
                    )
                    wf.save(output, f"round_{entry.round_id:06d}_shapley.json", signed)
                require(allocation.status == "finalized_unpaid", "allocation held")
                allocations.append(allocation)
                wf.save(
                    output, f"round_{entry.round_id:06d}_allocation.json", allocation
                )
            require(
                len(allocations) == len(termination.rounds)
                and wf.inventory(adapter.evidence_root) == before,
                "incomplete or stale analysis Stage A",
            )
            wf.read_config(file, expected, VERSION)
            with RewardLedger(output / "rewards.sqlite3") as ledger:
                for allocation in allocations:
                    first = ledger.save_allocation(allocation)
                    require(
                        first == ledger.save_allocation(allocation),
                        "allocation retry conflict",
                    )
                accumulated = accumulate_unpaid(ledger, identity)
                completion = verify_completion(
                    ledger,
                    identity,
                    adapter,
                    terminal_reference=termination.terminal_reference,
                )
                require(
                    completion.status == "verified_offline", "completion/coverage held"
                )
                settlement = prepare_settlement(
                    ledger,
                    identity,
                    adapter,
                    terminal_reference=termination.terminal_reference,
                )
                require(settlement.draft is not None, "settlement held")
                check = validate_settlement_draft(
                    settlement.draft,
                    ledger,
                    identity,
                    adapter,
                    terminal_reference=termination.terminal_reference,
                )
                require(check.draft == settlement.draft, "draft revalidation failed")
                fairness = analyze_fairness(
                    ledger,
                    identity,
                    adapter,
                    terminal_reference=termination.terminal_reference,
                )
                comparison = compare_policies(
                    ledger,
                    identity,
                    adapter,
                    terminal_reference=termination.terminal_reference,
                )
                require(
                    fairness.report is not None and comparison.report is not None,
                    "fairness/comparison held",
                )
                current = ledger.read_run_snapshot(identity)
                for name, value in (
                    ("accumulation", accumulated),
                    ("completion", completion),
                    ("settlement", settlement),
                    ("fairness", fairness),
                    ("comparison", comparison),
                ):
                    wf.save(output, name + ".json", value)
                    report = make_report(
                        name,
                        value,
                        identity=identity,
                        snapshot=current,
                        adapter=adapter,
                        evidence_kind=config["evidence_kind"],
                        status="verified_current_nonpayable",
                        included_rounds=completion.executed_round_ids,
                    )
                    for fmt, extension in (
                        ("json", "json"),
                        ("markdown", "md"),
                        ("csv", "csv"),
                    ):
                        export_report(
                            report, output / f"{name}_report.{extension}", format=fmt
                        )
            require(
                wf.inventory(adapter.evidence_root) == before,
                "capture changed during analysis",
            )
            wf.read_config(file, expected, VERSION)
            wf.save(output, "configuration.json", config)
            wf.save(
                output,
                "status.json",
                dict(
                    status="verified_nonpayable",
                    identity=identity,
                    actual_rounds=len(termination.rounds),
                    selected_round=termination.selected_round,
                    review="unapproved",
                    training_executed=False,
                ),
            )
            return wf.seal(output)
        except BaseException as exc:
            wf.save(
                output,
                "failure.json",
                dict(
                    status="incomplete",
                    exception=type(exc).__name__,
                    reason=str(exc),
                    retry=False,
                    nonpayable=True,
                ),
            )
            raise


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True)
    parser.add_argument("--config-sha256", required=True)
    parser.add_argument("--execute-approved-analysis", action="store_true")
    args = parser.parse_args()
    if args.execute_approved_analysis:
        print(execute(args.config, args.config_sha256, approved=True))
    else:
        _, _, _, termination, _ = verify(args.config, args.config_sha256)
        print(
            dict(
                status="verified_no_execution",
                actual_rounds=len(termination.rounds),
                selected_round=termination.selected_round,
            )
        )


if __name__ == "__main__":
    main()
