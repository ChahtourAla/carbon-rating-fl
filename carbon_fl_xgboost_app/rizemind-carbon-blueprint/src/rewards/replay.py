"""Explicit single-seed offline replay. Never starts a seed campaign or approval."""

import argparse
import json
from pathlib import Path

from .evidence import digest, document, read_json, runtime_provenance
from .reporting import local_path
from .runner import _load_bundle, run_offline
from .schema import CalculationScope, RunIdentity, require
from .validation import verify_training_parity


def preflight(bundle_root, expected_manifest_sha256, output, *, seed=42):
    """Require a pinned existing bundle and a fresh separate research directory."""
    root, target = local_path(bundle_root), local_path(output)
    require(".." not in target.parts, "output traversal is not allowed")
    for path in (root, target):
        require(
            not any(p.is_symlink() or p.is_junction() for p in (path, *path.parents)),
            "replay paths must not contain links",
        )
    root, target = root.resolve(), target.resolve()
    project = Path(__file__).resolve().parents[2]
    require(
        not target.exists() and target.parent.is_dir(), "fresh output parent required"
    )
    require(
        not target.is_relative_to(root) and not root.is_relative_to(target),
        "output overlaps frozen inputs",
    )
    require(
        not any(
            target.is_relative_to(project / name)
            for name in ("artifacts", "data", "src", "tests", ".venv", "reward_configs")
        ),
        "output overlaps protected project files",
    )
    require(seed == 42, "only the seed-42 real replay is currently approved")
    bundle = _load_bundle(root, expected_manifest_sha256)
    require(bundle.manifest["seed"] == seed == bundle.params["seed"], "wrong seed")
    require(
        bundle.manifest.get("prepared_versions", {}).get("xgboost") == "3.1.3",
        "missing approved runtime provenance",
    )
    require(runtime_provenance()["versions"]["xgboost"] == "3.1.3", "wrong runtime")
    # This opens the frozen human-only validation, never any final-test records.
    bundle.validation()
    return bundle, target


def replay_seed42(
    *,
    bundle_root,
    expected_manifest_sha256,
    output,
    budget_units,
    phase_a_verified=False,
):
    """Execute only after an explicitly completed synthetic validation gate.

    The caller's gate is an operational acknowledgement, not authentication.
    Budget is explicit: training configuration does not define reward budgets.
    """
    require(phase_a_verified is True, "Phase A must pass before real training")
    require(
        type(budget_units) is int and 0 <= budget_units <= 2**63 - 1,
        "declare a valid round budget in smallest units",
    )
    bundle, base = preflight(bundle_root, expected_manifest_sha256, output)
    from .adapters.v7 import V7Adapter, participant_registry
    from .allocation import allocate_adaptive, allocate_round1, shapley_result_sha256
    from .cli_scenarios import run_scenarios
    from .comparison import compare_policies
    from .completion import verify_completion
    from .framework import FrameworkPolicy, RoundRequest, evaluate_round
    from .metrics import EvaluationSpec
    from .registry import create_registry
    from .reporting import exact_document, export_report, make_report
    from .settlement import prepare_settlement
    from .shapley import calculate_shapley, utility_set_sha256
    from .storage import RewardLedger

    base.mkdir()

    def save(name, value, *, exact=True):
        with (base / name).open("x", encoding="utf-8") as stream:
            json.dump(
                exact_document(value) if exact else value,
                stream,
                sort_keys=True,
                indent=2,
                allow_nan=False,
            )
            stream.write("\n")

    save(
        "input_verification.json",
        {
            "manifest_sha256": expected_manifest_sha256,
            "validation_sha256": bundle.manifest["files"][
                "shared_human_validation.csv"
            ],
            "configuration": bundle.config,
            "stopping": bundle.manifest["stopping"],
            "round_budget_units": budget_units,
            "nonpayable": True,
            "provenance": runtime_provenance(),
            "initial_model": "absent_trained_model",
        },
        exact=False,
    )
    identity = RunIdentity(
        "reward_validation_step18",
        "seed42_replay_v1",
        "adaptive_v1",
        CalculationScope.SIMULATION,
        42,
    )
    registry = create_registry(
        "step18_replay_v1",
        participant_identities={
            name: "controller_replay:" + name for name in ("calyx", "bezero", "sylvera")
        },
    )
    options = dict(
        bundle_root=Path(bundle_root),
        expected_manifest_sha256=expected_manifest_sha256,
        identity=identity,
        registry=registry,
    )
    baseline = run_offline(
        **options, output=base / "capture_disabled", capture_evidence=False
    )
    trained = run_offline(**options, output=base / "capture_enabled")
    parity = verify_training_parity(baseline, trained)
    save(
        "training_parity.json",
        {
            "checks": parity,
            "executed_rounds": trained.completed_rounds,
            "best_round": trained.best_round,
            "round_model_sha256": trained.round_model_sha256,
        },
    )
    # Historical selection is a separate reference, not an assumed independent run.
    historical = read_json((Path(bundle_root) / "source_frozen.json").read_bytes())
    require(
        trained.best_round == historical["best_round"], "historical best-round mismatch"
    )
    require(
        read_json(trained.best_model)
        == read_json((Path(bundle_root) / "source_model.json").read_bytes()),
        "historical selected model structure mismatch",
    )
    adapter = V7Adapter(base / "capture_enabled", Path(bundle_root), registry)
    allocations = []
    with RewardLedger(base / "rewards.sqlite3") as ledger:
        for round_id, reference in enumerate(trained.round_manifests, 1):
            request = RoundRequest(
                identity,
                round_id,
                participant_registry(identity, registry),
                FrameworkPolicy(),
                adapter.adapter_id,
                trained.run_manifest,
                reference,
            )
            if round_id == 1:
                allocation = allocate_round1(
                    evidence_root=adapter.evidence_root,
                    identity=identity,
                    registry=registry,
                    budget_units=budget_units,
                    expected_run_manifest_sha256=trained.run_manifest.sha256,
                    expected_round_manifest_sha256=reference.sha256,
                )
            else:
                utility = evaluate_round(
                    adapter, request, EvaluationSpec("macro_f1", (0, 1, 2))
                )
                attribution = calculate_shapley(
                    utility,
                    expected_request=request,
                    expected_utility_sha256=utility_set_sha256(utility),
                )
                allocation = allocate_adaptive(
                    attribution,
                    expected_request=request,
                    expected_attribution_sha256=shapley_result_sha256(attribution),
                    budget_units=budget_units,
                )
                save(f"round_{round_id:04d}_utilities.json", utility)
                save(f"round_{round_id:04d}_shapley.json", attribution)
            first = ledger.save_allocation(allocation, request=request)
            require(
                first == ledger.save_allocation(allocation, request=request),
                "retry mismatch",
            )
            allocations.append(first)
    with RewardLedger(base / "rewards.sqlite3", read_only=True) as ledger:
        completion = verify_completion(
            ledger, identity, adapter, terminal_reference=trained.terminal_evidence
        )
        require(completion.status == "verified_offline", "completion held")
        settlement = prepare_settlement(
            ledger, identity, adapter, terminal_reference=trained.terminal_evidence
        )
        require(settlement.draft is not None, "settlement draft held")
        comparison = compare_policies(
            ledger, identity, adapter, terminal_reference=trained.terminal_evidence
        )
        require(comparison.report is not None, "comparison held")
        snapshot = ledger.read_run_snapshot(identity)
        report = make_report(
            "seed42_validation",
            dict(
                completion=completion,
                accumulation=completion.accumulation,
                settlement=settlement,
                fairness=comparison.report.source,
                comparison=comparison,
                manipulation=run_scenarios("all"),
                review="unapproved_nonpayable",
            ),
            identity=identity,
            snapshot=snapshot,
            adapter=adapter,
            evidence_kind="verified_offline_experiment_evidence",
            status="verified_current_nonpayable",
            included_rounds=completion.executed_round_ids,
        )
        reports = base / "reports"
        reports.mkdir()
        for fmt, suffix in (
            ("json", "json"),
            ("markdown", "md"),
            ("text", "txt"),
            ("csv", "csv"),
        ):
            export_report(report, reports / f"validation.{suffix}", format=fmt)
    save(
        "cli_config.json",
        {
            "schema_version": "reward_run_cli_v1",
            "ledger": "rewards.sqlite3",
            "identity": document(identity),
            "adapter": {
                "id": adapter.adapter_id,
                "evidence_root": "capture_enabled",
                "bundle_root": str(Path(bundle_root).resolve()),
            },
            "terminal_reference": document(trained.terminal_evidence),
            "evidence_label": "offline_unverified_origin",
        },
    )
    save(
        "output_manifest.json",
        {
            p.relative_to(base).as_posix(): digest(p.read_bytes())
            for p in sorted(base.rglob("*"))
            if p.is_file()
        },
    )
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bundle", type=Path, required=True)
    parser.add_argument("--manifest-sha256", required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--budget-units", type=int, required=True)
    parser.add_argument("--phase-a-verified", action="store_true", required=True)
    args = parser.parse_args()
    replay_seed42(
        bundle_root=args.bundle,
        expected_manifest_sha256=args.manifest_sha256,
        output=args.output,
        budget_units=args.budget_units,
        phase_a_verified=args.phase_a_verified,
    )


if __name__ == "__main__":
    main()
