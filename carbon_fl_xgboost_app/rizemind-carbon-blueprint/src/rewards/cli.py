"""Safe offline orchestration. Run: python -m src.rewards --help."""

import argparse
import io
import sqlite3
import sys
from contextlib import ExitStack, redirect_stdout
from decimal import Decimal
from pathlib import Path

from .accumulation import accumulate_unpaid
from .adapters.configuration import AdapterBinding, load_adapter
from .approval import (
    OfflineReviewer,
    ReviewAction,
    ReviewPolicy,
    ReviewStore,
    inspect_review,
    submit_review,
)
from .comparison import compare_policies
from .completion import verify_completion
from .fairness import analyze_fairness
from .reporting import (
    FORMATS,
    UnsafeExport,
    canonical,
    export_report,
    local_path,
    make_report,
    render,
    strict_json,
)
from .review_storage import ReviewConflict, ReviewStoreError
from .schema import (
    ArtifactReference,
    CalculationScope,
    RewardValidationError,
    RunIdentity,
    require,
)
from .settlement import prepare_settlement, validate_settlement_draft
from .storage import LedgerConflict, LedgerIntegrityError, RewardLedger, _facts

VERSION = "reward_cli_v1"
# Public, stable exit codes. Held sources are never reported as command success.
OK, ARGUMENT, SOURCE, HELD, INTEGRITY, CONFLICT, ADAPTER, RESOURCE, OUTPUT, INTERNAL = (
    0,
    2,
    3,
    4,
    5,
    6,
    7,
    8,
    9,
    10,
)
RUN_COMMANDS = (
    "inspect-run",
    "verify-run",
    "show-allocations",
    "accumulate",
    "contribution-history",
    "fairness",
    "compare-policies",
    "settlement-draft",
    "inspect-review",
    "submit-review",
    "export-report",
)


def parser():
    root = argparse.ArgumentParser(
        description="General offline, nonpayable FL reward research. No real payment authority.",
        allow_abbrev=False,
    )
    root.add_argument("--version", action="version", version=VERSION)
    commands = root.add_subparsers(dest="command", required=True)
    commands.add_parser("help", help="Show command help")
    for name in RUN_COMMANDS:
        p = commands.add_parser(name, allow_abbrev=False)
        p.add_argument(
            "--config",
            required=True,
            type=Path,
            help="Trusted local reward_run_cli_v1 configuration",
        )
        p.add_argument("--format", choices=FORMATS, default="text")
        p.add_argument("--output", type=Path, required=name == "export-report")
        p.add_argument(
            "--table", choices=("participants", "rounds"), default="participants"
        )
        if name in ("show-allocations", "contribution-history"):
            p.add_argument("--participant")
        if name == "show-allocations":
            p.add_argument("--round", type=int)
        if name == "compare-policies":
            p.add_argument(
                "--mode",
                choices=("require_complete", "common_finalized"),
                default="require_complete",
            )
        if name == "export-report":
            p.add_argument(
                "--report",
                choices=(
                    "inspect-run",
                    "verify-run",
                    "show-allocations",
                    "accumulate",
                    "contribution-history",
                    "fairness",
                    "compare-policies",
                    "settlement-draft",
                ),
                required=True,
            )
        if name == "settlement-draft":
            p.add_argument(
                "--candidate",
                type=Path,
                help="Revalidate an existing nonpayable draft JSON",
            )
        if name in ("inspect-review", "submit-review"):
            p.add_argument("--review-store", required=True, type=Path)
            p.add_argument("--request-id", required=True)
        if name == "submit-review":
            p.add_argument("--review-policy", required=True, type=Path)
            p.add_argument("--reviewer", required=True)
            p.add_argument(
                "--decision",
                choices=("accepted_nonpayable", "rejected_nonpayable"),
                required=True,
            )
            p.add_argument("--confirm-draft-sha256", required=True)
            p.add_argument("--confirm-total-units", type=int, required=True)
            p.add_argument("--note", required=True)
            p.add_argument("--confirm-nonpayable", action="store_true", required=True)
    p = commands.add_parser(
        "manipulation",
        help="Run isolated built-in synthetic experiments",
        allow_abbrev=False,
    )
    p.add_argument(
        "--scenario",
        default="all",
        choices=(
            "all",
            "economic",
            "workflow",
            "sybil",
            "nonproductive",
            "tiny-positive",
            "collusion",
            "validation",
            "rounding",
            "duplicate",
            "missing",
            "accumulation",
            "wallet-boundary",
        ),
    )
    p.add_argument("--participants", type=int, default=3)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--format", choices=FORMATS, default="text")
    p.add_argument(
        "--table", choices=("participants", "rounds"), default="participants"
    )
    p.add_argument("--output", type=Path)
    p = commands.add_parser(
        "demo",
        help="Small genuine V7 synthetic workflow, only in temporary resources",
        allow_abbrev=False,
    )
    p.add_argument("--early-stop", action="store_true")
    p.add_argument("--format", choices=FORMATS, default="text")
    p.add_argument("--output", type=Path)
    p.add_argument(
        "--table", choices=("participants", "rounds"), default="participants"
    )
    return root


def _configuration(path):
    value = strict_json(path)
    require(
        type(value) is dict
        and set(value)
        == {
            "schema_version",
            "ledger",
            "identity",
            "adapter",
            "terminal_reference",
            "evidence_label",
        },
        "invalid CLI configuration",
    )
    require(
        value["schema_version"] == "reward_run_cli_v1", "unsupported CLI configuration"
    )
    identity = dict(value["identity"])
    identity["scope"] = CalculationScope(identity["scope"])
    identity = RunIdentity(**identity)
    require(
        identity.scope is CalculationScope.SIMULATION,
        "only nonpayable simulation run inspection is enabled",
    )
    require(
        value["evidence_label"] in ("synthetic", "offline_unverified_origin"),
        "declare synthetic or unverified offline origin",
    )
    base = path.resolve().parent
    ledger = (base / local_path(value["ledger"])).resolve()
    require(ledger.is_file(), "missing ledger source")
    terminal = (
        ArtifactReference(**value["terminal_reference"])
        if value["terminal_reference"] is not None
        else None
    )
    return value, identity, ledger, terminal, base


def _review_policy(path):
    value = strict_json(path)
    require(
        set(value) == {"version", "reviewers"} and type(value["reviewers"]) is list,
        "invalid local review policy",
    )
    return ReviewPolicy(
        value["version"], tuple(OfflineReviewer(**x) for x in value["reviewers"])
    )


def _run_command(args, stack, adapter_loader):
    config, identity, ledger_path, terminal, base = _configuration(args.config)
    ledger = stack.enter_context(RewardLedger(ledger_path, read_only=True))
    snapshot = ledger.read_run_snapshot(identity)
    command = args.report if args.command == "export-report" else args.command
    # Unsupported adapters never trigger imports supplied by caller strings.
    binding = adapter_loader(config["adapter"], snapshot, base)
    require(
        type(binding) is AdapterBinding, "adapter loader must declare protected sources"
    )
    adapter = binding.adapter
    completion = verify_completion(
        ledger, identity, adapter, terminal_reference=terminal
    )
    status = completion.status
    code = OK if status == "verified_offline" else HELD
    participant = getattr(args, "participant", None)
    require(
        participant is None or participant in snapshot.registry.ids,
        "unknown participant ID",
    )
    sources = (
        args.config,
        ledger_path,
        *binding.protected_paths,
    )
    included = completion.executed_round_ids
    if command in ("inspect-run", "verify-run"):
        result = dict(
            completion=completion,
            registry=snapshot.registry,
            finalized_rounds=tuple(a.request.round_id for a in snapshot.allocations),
            held_rounds=snapshot.held_rounds,
            source_reference=snapshot.run_reference,
        )
    elif command in ("accumulate", "contribution-history"):
        horizon = max(
            (
                *completion.executed_round_ids,
                *(a.request.round_id for a in snapshot.allocations),
                *(r for r, _ in snapshot.held_rounds),
            ),
            default=0,
        )
        accumulated = accumulate_unpaid(ledger, identity, through_round=horizon)
        included = accumulated.included_round_ids
        result = (
            accumulated
            if command == "accumulate"
            else dict(
                histories=tuple(
                    p.history
                    for p in accumulated.participants
                    if participant is None or p.participant_id == participant
                ),
                accumulation_reference=accumulated.content_sha256,
                provisional=True,
                missing_rounds=accumulated.missing_round_ids,
                held_rounds=accumulated.held_rounds,
            )
        )
    elif command == "show-allocations":
        selected = getattr(args, "round", None)
        require(selected is None or selected >= 1, "invalid round")
        rows = []
        for stored in snapshot.allocations:
            if selected is not None and stored.request.round_id != selected:
                continue
            facts = _facts(stored.allocation, stored.request)
            rows.append(
                dict(
                    round_id=stored.request.round_id,
                    allocation_sha256=stored.content_hash,
                    method=facts[2],
                    budget_units=stored.allocation.budget_units,
                    retained_units=stored.allocation.retained_units,
                    lines=tuple(
                        p
                        for p in facts[3]
                        if participant is None or p.participant_id == participant
                    ),
                    evidence_reference=stored.request.evidence_reference,
                    contribution_gini=getattr(stored.allocation, "gini", None),
                    basic_fraction=getattr(stored.allocation, "basic_fraction", None),
                )
            )
        known_missing = (
            selected is not None
            and not rows
            and (
                selected in completion.executed_round_ids
                or any(r == selected for r, _ in snapshot.held_rounds)
            )
        )
        require(
            selected is None or bool(rows) or known_missing, "missing finalized round"
        )
        if known_missing:
            code = HELD
        result = dict(
            rounds=tuple(rows),
            completion=completion.status,
            missing_or_held_round=selected if known_missing else None,
            missing_executed_rounds=completion.missing_allocation_round_ids,
            held_rounds=snapshot.held_rounds,
        )
    elif command == "fairness":
        result = analyze_fairness(
            ledger, identity, adapter, terminal_reference=terminal
        )
        if result.report is None:
            code = HELD
    elif command == "compare-policies":
        result = compare_policies(
            ledger,
            identity,
            adapter,
            terminal_reference=terminal,
            mode=getattr(args, "mode", "require_complete"),
        )
        if result.report is None:
            code = HELD
    elif command == "settlement-draft":
        candidate = getattr(args, "candidate", None)
        result = (
            prepare_settlement(ledger, identity, adapter, terminal_reference=terminal)
            if candidate is None
            else validate_settlement_draft(
                strict_json(candidate),
                ledger,
                identity,
                adapter,
                terminal_reference=terminal,
            )
        )
        if result.draft is None:
            code = HELD
    elif command in ("inspect-review", "submit-review"):
        review_path = local_path(args.review_store).resolve()
        require(
            review_path.suffix.lower() in (".sqlite3", ".sqlite", ".db")
            and ":" not in review_path.name
            and review_path.parent.is_dir(),
            "explicit SQLite review store required",
        )
        require(
            review_path != ledger_path
            and not (review_path.exists() and review_path.samefile(ledger_path))
            and not any(
                p.is_dir() and (review_path == p or p in review_path.parents)
                for p in sources
                if isinstance(p, Path)
            ),
            "review store overlaps protected source",
        )
        project_artifacts = Path(__file__).resolve().parents[2] / "artifacts"
        require(
            project_artifacts not in review_path.parents,
            "review store inside historical artifacts",
        )
        if command == "inspect-review":
            require(review_path.is_file(), "missing review store")
            reviews = stack.enter_context(ReviewStore(review_path, read_only=True))
            result = inspect_review(
                reviews,
                args.request_id,
                ledger,
                identity,
                adapter,
                terminal_reference=terminal,
            )
        else:
            require(
                args.confirm_nonpayable and args.note.strip(),
                "explicit nonpayable confirmation and note required",
            )
            prepared = prepare_settlement(
                ledger, identity, adapter, terminal_reference=terminal
            )
            if prepared.draft is None:
                result, code = prepared, HELD
            else:
                action = ReviewAction(
                    args.request_id,
                    identity,
                    args.reviewer,
                    args.decision,
                    args.confirm_draft_sha256,
                    args.confirm_total_units,
                    "accept_exact_nonpayable_draft"
                    if args.decision == "accepted_nonpayable"
                    else "reject_exact_nonpayable_draft",
                    args.note,
                )
                policy = _review_policy(args.review_policy)
                require(
                    policy.permits(action.reviewer_id, action.decision),
                    "unknown or unauthorized local reviewer",
                )
                require(
                    action.confirmed_draft_sha256 == prepared.draft.content_sha256
                    and action.confirmed_total_units
                    == prepared.draft.total_allocated_units,
                    "exact draft hash/total confirmation mismatch",
                )
                reviews = stack.enter_context(ReviewStore(review_path))
                result = submit_review(
                    reviews,
                    ledger,
                    adapter,
                    action=action,
                    policy=policy,
                    candidate=prepared.draft,
                    terminal_reference=terminal,
                )
                if result.verification_status != "verified_current":
                    code = (
                        CONFLICT if result.verification_status == "conflict" else HELD
                    )
        if (
            hasattr(result, "verification_status")
            and result.verification_status != "verified_current"
        ):
            code = CONFLICT if result.verification_status == "conflict" else HELD
        sources += (review_path,)
    else:
        raise RewardValidationError("unsupported command")
    if canonical(ledger.read_run_snapshot(identity)) != canonical(snapshot):
        raise LedgerIntegrityError("ledger changed during CLI operation")
    current_completion = verify_completion(
        ledger, identity, adapter, terminal_reference=terminal
    )
    if current_completion.content_sha256 != completion.content_sha256:
        raise LedgerIntegrityError("source verification changed during CLI operation")
    kind = (
        "held_or_unverifiable_evidence"
        if code != OK
        else "verified_synthetic_test_data"
        if config["evidence_label"] == "synthetic"
        else "verified_offline_experiment_evidence"
    )
    if command == "compare-policies" and code == OK:
        kind = "hypothetical_counterfactual_allocations"
    report = make_report(
        command,
        result,
        identity=identity,
        snapshot=snapshot,
        adapter=adapter,
        evidence_kind=kind,
        status="verified_current_nonpayable"
        if code == OK
        else status
        if status != "verified_offline"
        else "held",
        included_rounds=included,
    )
    return report, code, sources


def main(argv=None, *, stdout=None, stderr=None, adapter_loader=load_adapter):
    if stdout is None and hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    stdout, stderr = stdout or sys.stdout, stderr or sys.stderr
    root = parser()
    try:
        args = root.parse_args(argv)
        if args.command == "help":
            stdout.write(root.format_help())
            return OK
        with ExitStack() as stack:
            if args.command == "manipulation":
                from .cli_scenarios import run_scenarios

                result = run_scenarios(args.scenario, args.participants, args.seed)
                report = make_report(
                    "manipulation",
                    result,
                    evidence_kind="synthetic_adversarial_scenarios",
                    status="synthetic_nonpayable",
                    precision=Decimal("0.01"),
                    participant_count=args.participants,
                )
                code, sources = OK, ()
            elif args.command == "demo":
                from .demo import run_demo

                # Training's existing diagnostic prints must not corrupt JSON/CSV.
                with redirect_stdout(io.StringIO()):
                    report = run_demo(early_stop=args.early_stop)
                code, sources = OK, ()
            else:
                report, code, sources = _run_command(args, stack, adapter_loader)
            if args.output is not None:
                path = export_report(
                    report,
                    args.output,
                    format=args.format,
                    table=args.table,
                    protected_paths=sources,
                )
                stdout.write(
                    f"Nonpayable report exported: {path}\nSemantic SHA-256: {report.content_sha256}\n"
                )
            else:
                stdout.write(render(report, args.format, table=args.table))
            return code
    except SystemExit as exc:
        return int(exc.code)
    except UnsafeExport:
        stderr.write(
            "Unsafe output destination: choose a new report file outside protected sources.\n"
        )
        return OUTPUT
    except (LedgerConflict, ReviewConflict):
        stderr.write("Storage conflict: existing records were not overwritten.\n")
        return CONFLICT
    except LedgerIntegrityError:
        stderr.write("Ledger integrity or schema mismatch. No report was finalized.\n")
        return INTEGRITY
    except (FileNotFoundError, NotADirectoryError, sqlite3.OperationalError):
        stderr.write("Missing, inaccessible or unsupported source.\n")
        return SOURCE
    except (
        RewardValidationError,
        ReviewStoreError,
        ValueError,
        KeyError,
        TypeError,
    ) as exc:
        message = str(exc).lower()
        if "resource limit" in message:
            code, explanation = (
                RESOURCE,
                "Exact resource limit exceeded; approximation is disabled.",
            )
        elif any(word in message for word in ("schema", "integrity", "corrupt")):
            code, explanation = (
                INTEGRITY,
                "Source or storage integrity mismatch; no successful verification is claimed.",
            )
        elif "adapter" in message:
            code, explanation = (
                ADAPTER,
                "Unsupported or incompatible adapter configuration.",
            )
        else:
            code, explanation = (
                ARGUMENT,
                "Invalid configuration, source binding, participant or explicit confirmation.",
            )
        stderr.write(explanation + "\n")
        return code
    except Exception:
        stderr.write(
            "Unexpected internal error. No successful verification is claimed.\n"
        )
        return INTERNAL


if __name__ == "__main__":
    raise SystemExit(main())
