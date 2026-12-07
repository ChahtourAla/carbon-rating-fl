"""Approved capture-only reward analysis. No training or review acceptance."""

import argparse
import csv
import json
import traceback
from pathlib import Path
from unittest.mock import patch

from src.rewards.accumulation import accumulate_unpaid
from src.rewards.adapters.v7 import V7Adapter, participant_registry
from src.rewards.allocation import allocate_adaptive, shapley_result_sha256
from src.rewards.budget import load_budget_binding
from src.rewards.comparison import compare_policies
from src.rewards.completion import verify_completion
from src.rewards.evidence import (
    _registry,
    digest,
    document,
    read_json,
    runtime_provenance,
    validate_round_evidence,
)
from src.rewards.fairness import analyze_fairness
from src.rewards.framework import (
    ExactLimits,
    FrameworkPolicy,
    RoundRequest,
    allocate_initial_round,
    evaluate_round,
)
from src.rewards.metrics import EvaluationSpec
from src.rewards.reporting import exact_document, export_report, make_report
from src.rewards.runner import _load_bundle
from src.rewards.schema import ArtifactReference, CalculationScope, RunIdentity, require
from src.rewards.settlement import prepare_settlement
from src.rewards.shapley import calculate_shapley, utility_set_sha256
from src.rewards.storage import RewardLedger, canonical_record

BUDGET_PIN = "8af8a8b0adebd348545b84e15227aeea68d400ab8ae9bd71a9044dea68a932ef"
CAPTURE = Path("reward_validation/step18_seed42_guarded_attempt_02")
AUDIT = Path("reward_validation/step18_guarded_execution_20261114")
APPROVED_CHANGES = {
    "src/rewards/framework.py",
    "src/rewards/storage.py",
    "src/rewards/allocation.py",
    "src/rewards/shapley.py",
    "src/rewards/reporting.py",
    "src/rewards/adapters/v7.py",
    "src/rewards/completion.py",
}


def capture_inventory():
    return {
        p.relative_to(CAPTURE).as_posix(): digest(p.read_bytes())
        for p in CAPTURE.rglob("*")
        if p.is_file()
    }


def safe_output(analysis_root):
    root = Path(analysis_root)
    require(
        not any(p.is_symlink() or p.is_junction() for p in (root, *root.parents)),
        "analysis output links refused",
    )
    root = root.resolve()
    allowed = Path("reward_validation/step18_seed42_reward_analysis_01").resolve()
    require(root == allowed, "only approved analysis output is allowed")
    require(
        root.is_dir() and not (root / "results_v1").exists(),
        "fresh analysis results required",
    )
    return root


def preflight(analysis_root):
    root = safe_output(analysis_root)
    trusted_path = AUDIT / "captured_output_manifest.json"
    trusted = read_json(trusted_path.read_bytes())
    before = capture_inventory()
    require(
        len(before) == 360 and before == trusted["files"], "capture inventory mismatch"
    )
    source = CAPTURE / "capture_enabled"
    configuration = read_json(
        Path(
            "reward_validation/step18_lifecycle_20261113/guarded_seed42.json"
        ).read_bytes()
    )
    require(
        all(
            digest(Path(name).read_bytes()) == sha
            for name, sha in configuration["source_sha256"].items()
            if name not in APPROVED_CHANGES
        ),
        "unapproved source change",
    )
    summary = read_json((source / "run_result.json").read_bytes())
    identity = RunIdentity(
        "reward_validation_step18_guarded",
        "seed42_guarded_capture_attempt_02",
        "adaptive_v1",
        CalculationScope.SIMULATION,
        42,
    )
    require(
        summary["identity"] == document(identity)
        and summary["completed_rounds"] == 19
        and summary["best_round"] == 4,
        "wrong approved training outcome",
    )
    binding = load_budget_binding(
        root / "budget_approval_v1.json",
        expected_canonical_sha256=BUDGET_PIN,
        identity=identity,
        evidence_root=source,
    )
    envelope = read_json((root / "budget_approval_v1.json").read_bytes())
    require(
        digest(trusted_path.read_bytes())
        == envelope["payload"]["source_capture_inventory_sha256"],
        "capture inventory authorization reference mismatch",
    )
    require(
        binding.schedule == tuple((r, 10000) for r in range(1, 20))
        and binding.total_units == 190000,
        "wrong approved budget schedule",
    )
    bundle_root = Path("artifacts/v7_inputs/seed_42")
    bundle = _load_bundle(bundle_root, configuration["manifest_sha256"])
    matrix = bundle.validation()
    registry = _registry(read_json((source / "registry.json").read_bytes()))
    adapter = V7Adapter(source, bundle_root, registry)
    requests = []
    for round_id, entry in enumerate(summary["round_manifests"], 1):
        reference = ArtifactReference(**entry)
        evidence = validate_round_evidence(
            source,
            round_id,
            identity=identity,
            expected_run_manifest_sha256=binding.run_reference.sha256,
            expected_round_manifest_sha256=reference.sha256,
            validation_matrix=matrix,
            bundle_root=bundle_root,
        )
        require(evidence.completed, "round evidence incomplete")
        requests.append(
            RoundRequest(
                identity,
                round_id,
                participant_registry(identity, registry),
                FrameworkPolicy(),
                adapter.adapter_id,
                binding.run_reference,
                reference,
                "framework_budget_v2",
                binding,
            )
        )
    require(len(requests) == 19, "complete attribution plan required")
    terminal = read_json((CAPTURE / "guard_status.json").read_bytes())[
        "terminal_reference"
    ]
    require(
        digest((source / terminal["path"]).read_bytes()) == terminal["sha256"],
        "terminal pin mismatch",
    )
    return root, adapter, tuple(requests), ArtifactReference(**terminal), before


def analyze(analysis_root, *, approved=False):
    require(approved is True, "explicit approved-analysis flag required")
    root, adapter, requests, terminal, before = preflight(analysis_root)
    output = root / "results_v1"
    output.mkdir()

    def save(name, value):
        with (output / name).open("x", encoding="utf-8") as stream:
            json.dump(
                exact_document(value), stream, sort_keys=True, indent=2, allow_nan=False
            )
            stream.write("\n")

    binding = requests[0].budget_binding
    save(
        "analysis_configuration.json",
        dict(
            schema_version="budget_bound_analysis_v1",
            analysis_id=root.name,
            source_identity=requests[0].identity,
            budget_binding=binding,
            provenance=runtime_provenance(),
            orchestration_sha256=digest(Path(__file__).read_bytes()),
            training_executed=False,
            review="unapproved_nonpayable",
        ),
    )
    rows, allocations, signed_results = [], [], []
    identity = requests[0].identity
    try:
        # Stage A: no SQLite allocation is written until all 19 calculations pass.
        with (
            patch(
                "src.rewards.runner.run_offline",
                side_effect=AssertionError("training forbidden"),
            ),
            patch(
                "src.client.FlowerClient.fit",
                side_effect=AssertionError("training forbidden"),
            ),
            patch("xgboost.train", side_effect=AssertionError("training forbidden")),
            patch(
                "socket.socket.connect", side_effect=AssertionError("network forbidden")
            ),
        ):
            for request in requests:
                r = request.round_id
                budget = dict(binding.schedule)[r]
                utility = signed = None
                if r == 1:
                    allocation = allocate_initial_round(adapter, request, budget)
                else:
                    artifacts = adapter.reconstruct_round(request, ExactLimits())
                    require(len(artifacts) == 8, "incomplete coalition reconstruction")
                    folder = output / "coalition_models"
                    folder.mkdir(exist_ok=True)
                    for artifact in artifacts:
                        path = folder / (artifact.sha256 + ".json")
                        if path.exists():
                            require(
                                path.read_bytes() == artifact.payload,
                                "coalition model conflict",
                            )
                        else:
                            with path.open("xb") as stream:
                                stream.write(artifact.payload)
                    utility = evaluate_round(
                        adapter, request, EvaluationSpec("macro_f1", (0, 1, 2))
                    )
                    require(
                        tuple(s.model_reference.sha256 for s in utility.scores)
                        == tuple(a.sha256 for a in artifacts),
                        "coalition model/evaluation reference mismatch",
                    )
                    signed = calculate_shapley(
                        utility,
                        expected_request=request,
                        expected_utility_sha256=utility_set_sha256(utility),
                    )
                    require(
                        signed.efficiency_verified, "exact Shapley efficiency failed"
                    )
                    allocation = allocate_adaptive(
                        signed,
                        expected_request=request,
                        expected_attribution_sha256=shapley_result_sha256(signed),
                        budget_units=budget,
                    )
                    save(f"round_{r:04d}_utilities.json", utility)
                    save(f"round_{r:04d}_shapley.json", signed)
                    signed_results.append(signed)
                require(
                    allocation.status == "finalized_unpaid",
                    f"round {r} allocation held",
                )
                binding.validate_request(request, allocation.budget_units)
                with (output / f"round_{r:04d}_allocation.typed.json").open(
                    "x", encoding="utf-8"
                ) as stream:
                    stream.write(canonical_record(allocation))
                save(f"round_{r:04d}_allocation.json", allocation)
                allocations.append(allocation)
                row = dict(
                    round=r,
                    budget_units=budget,
                    starting_macro_f1=None
                    if utility is None
                    else str(utility.scores[0].metric),
                    full_macro_f1=None
                    if utility is None
                    else str(utility.scores[-1].metric),
                    full_utility=None
                    if utility is None
                    else str(utility.scores[-1].utility),
                    standard_contribution_gini=None
                    if r == 1
                    else str(allocation.gini.standard)
                    if allocation.gini.standard is not None
                    else None,
                    normalized_contribution_gini=None
                    if r == 1
                    else str(allocation.gini.normalized)
                    if allocation.gini.normalized is not None
                    else None,
                    basic_fraction="1" if r == 1 else str(allocation.basic_fraction),
                    basic_units=budget - allocation.retained_units
                    if r == 1
                    else allocation.basic_pool_units,
                    bonus_units=0 if r == 1 else allocation.bonus_pool_units,
                    retained_units=allocation.retained_units,
                    reconciled=True,
                )
                row.update(
                    {
                        p: None
                        if signed is None
                        else str(
                            next(
                                c.signed_value
                                for c in signed.contributions
                                if c.participant_id == p
                            )
                        )
                        for p in request.registry.ids
                    }
                )
                rows.append(row)
                print(
                    f"ROUND {r}: complete; exact attribution/allocation verified",
                    flush=True,
                )
            require(
                len(allocations) == 19 and len(signed_results) == 18,
                "incomplete Stage A",
            )
            require(capture_inventory() == before, "source changed during calculation")
            save(
                "stage_a_verified.json",
                dict(
                    rounds=tuple(rows), budget_binding=binding, status="all_19_verified"
                ),
            )
            # Stage B: the established transactional ledger is the only writer.
            ledger_path = output / "rewards.sqlite3"
            with RewardLedger(ledger_path) as ledger:
                for allocation in allocations:
                    first = ledger.save_allocation(allocation)
                    require(
                        first == ledger.save_allocation(allocation),
                        "idempotent retry mismatch",
                    )
            with RewardLedger(ledger_path, read_only=True) as ledger:
                snapshot = ledger.read_run_snapshot(identity)
                require(
                    len(snapshot.allocations) == 19
                    and snapshot.budget_binding == binding,
                    "ledger coverage mismatch",
                )
                accumulated = accumulate_unpaid(ledger, identity)
                require(
                    accumulated.total_budget_units == 190000
                    and accumulated.total_allocated_units
                    + accumulated.total_retained_units
                    == 190000,
                    "study budget reconciliation failed",
                )
                completion = verify_completion(
                    ledger, identity, adapter, terminal_reference=terminal
                )
                require(
                    completion.status == "verified_offline", str(completion.messages)
                )
                settlement = prepare_settlement(
                    ledger, identity, adapter, terminal_reference=terminal
                )
                require(settlement.draft is not None, str(settlement.messages))
                fairness = analyze_fairness(
                    ledger, identity, adapter, terminal_reference=terminal
                )
                require(fairness.report is not None, str(fairness))
                comparison = compare_policies(
                    ledger, identity, adapter, terminal_reference=terminal
                )
                require(comparison.report is not None, str(comparison.reasons))
                for name, value in (
                    ("accumulation", accumulated),
                    ("completion", completion),
                    ("settlement", settlement),
                    ("fairness", fairness),
                    ("comparison", comparison),
                ):
                    save(name + ".json", value)
                    report = make_report(
                        name,
                        value,
                        identity=identity,
                        snapshot=snapshot,
                        adapter=adapter,
                        evidence_kind="verified_offline_experiment_evidence",
                        status="verified_current_nonpayable",
                        included_rounds=completion.executed_round_ids,
                    )
                    for fmt, suffix in (
                        ("json", "json"),
                        ("markdown", "md"),
                        ("csv", "csv"),
                    ):
                        export_report(
                            report, output / f"{name}_report.{suffix}", format=fmt
                        )
                save(
                    "ledger_verification.json",
                    dict(
                        allocation_count=19,
                        source_hashes=accumulated.source_allocations,
                        budget_binding=binding,
                        identical_retries="19 controlled idempotency probes; not evidence of participant manipulation",
                    ),
                )
        require(capture_inventory() == before, "source changed during analysis")
        save(
            "source_verification.json",
            dict(
                capture_file_count=360,
                all_hashes_match=True,
                source_identity=identity,
                budget_manifest_canonical_sha256=binding.canonical_sha256,
                selected_round=4,
                preflight_and_postflight=True,
            ),
        )
        with (output / "round_results.csv").open(
            "x", newline="", encoding="utf-8"
        ) as stream:
            writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
        with (output / "participant_rounds.csv").open(
            "x", newline="", encoding="utf-8"
        ) as stream:
            writer = csv.writer(stream)
            writer.writerow(
                ("round", "participant", "basic_units", "bonus_units", "total_units")
            )
            for a in allocations:
                if a.request.round_id == 1:
                    for p, n in a.payments:
                        writer.writerow((1, p, n, 0, n))
                else:
                    for p in a.payments:
                        writer.writerow(
                            (
                                a.request.round_id,
                                p.participant_id,
                                p.basic_units,
                                p.bonus_units,
                                p.total_units,
                            )
                        )
        save(
            "analysis_status.json",
            dict(
                status="verified_seed42_nonpayable",
                executed_training=False,
                review="not_invoked_unapproved",
                allocated_units=accumulated.total_allocated_units,
                retained_units=accumulated.total_retained_units,
                budget_units=190000,
                participants=accumulated.participants,
                completion=completion.status,
                phase_c="not_started",
                source_unchanged=True,
            ),
        )
        save(
            "output_manifest.json",
            {
                p.relative_to(output).as_posix(): digest(p.read_bytes())
                for p in sorted(output.rglob("*"))
                if p.is_file()
            },
        )
        return output
    except BaseException as exc:
        save(
            "analysis_failure.json",
            dict(
                status="incomplete",
                exception_type=type(exc).__name__,
                reason=str(exc),
                traceback=traceback.format_exc(),
                last_verified_round=len(rows),
                dependent_results="not completed; no approval",
                source_unchanged=capture_inventory() == before,
            ),
        )
        raise


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--analysis-root", type=Path, required=True)
    parser.add_argument("--execute-approved-analysis", action="store_true")
    args = parser.parse_args()
    if args.execute_approved_analysis:
        print(analyze(args.analysis_root, approved=True))
    else:
        preflight(args.analysis_root)
        print("Preflight passed; no reward calculation executed")


if __name__ == "__main__":
    main()
