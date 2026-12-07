"""Source-bound descriptive research aggregation; never training or attribution."""

import argparse
import csv
from decimal import ROUND_HALF_EVEN, Context, Decimal, localcontext
from fractions import Fraction

from scripts import reward_workflow_v1 as wf
from scripts.reward_analysis_v1 import verify as verify_analysis
from src.rewards.accumulation import accumulate_unpaid
from src.rewards.budget import canonical_hash
from src.rewards.comparison_policies import POLICIES
from src.rewards.completion import verify_completion
from src.rewards.evidence import read_json
from src.rewards.fairness_metrics import reward_gini
from src.rewards.reporting import exact_document
from src.rewards.schema import require
from src.rewards.settlement import validate_settlement_draft

VERSION = "completed_research_result_v1"


def fraction(value):
    return None if value is None else Fraction(value["numerator"], value["denominator"])


def verify_result(ref):
    """Fresh source/ledger/draft checks. Saved descriptive reports are not rerun."""
    descriptor = read_json(wf.pinned(ref))
    require(
        set(descriptor)
        == {
            "schema_version",
            "analysis_configuration",
            "result_root",
            "result_inventory",
            "ledger_reference",
            "reports",
            "evidence_kind",
        }
        and descriptor["schema_version"] == VERSION,
        "completed result descriptor version/fields",
    )
    require(
        descriptor["evidence_kind"] in ("real_observation", "synthetic_fixture"),
        "declare evidence kind",
    )
    config_ref = descriptor["analysis_configuration"]
    config, adapter, snapshot, termination, before = verify_analysis(
        config_ref["path"], config_ref["sha256"], require_new_output=False
    )
    require(
        (descriptor["evidence_kind"] == "synthetic_fixture")
        == (config["evidence_kind"] == "verified_synthetic_test_data"),
        "real/synthetic evidence classification mismatch",
    )
    expected_files = wf.verify_inventory(
        descriptor["result_root"], descriptor["result_inventory"]
    )
    wf.pinned(descriptor["ledger_reference"])
    require(
        set(descriptor["reports"])
        == {"accumulation", "completion", "settlement", "fairness", "comparison"},
        "required reports missing",
    )
    reports = {
        name: read_json(wf.pinned(source))
        for name, source in descriptor["reports"].items()
    }
    with (
        wf.analysis_safety(),
        wf.readonly_ledger(descriptor["ledger_reference"]["path"]) as ledger,
    ):
        current = ledger.read_run_snapshot(snapshot.identity)
        accumulated = accumulate_unpaid(ledger, snapshot.identity)
        require(
            accumulated.to_dict() == reports["accumulation"], "stale accumulated result"
        )
        completion = verify_completion(
            ledger,
            snapshot.identity,
            adapter,
            terminal_reference=termination.terminal_reference,
        )
        require(
            completion.status == "verified_offline"
            and exact_document(completion) == reports["completion"],
            "incomplete/stale completion",
        )
        saved = reports["settlement"]
        require(
            saved["status"] == "draft_nonpayable" and saved["draft"] is not None,
            "missing nonpayable draft",
        )
        draft = saved["draft"]
        require(
            draft["payable"] is False
            and draft["payment_authorized"] is False
            and draft["entitlement_created"] is False,
            "payment authority forbidden",
        )
        check = validate_settlement_draft(
            draft,
            ledger,
            snapshot.identity,
            adapter,
            terminal_reference=termination.terminal_reference,
        )
        require(
            check.draft is not None and check.draft.to_dict() == draft,
            "invalid/stale settlement draft",
        )
        fairness = reports["fairness"]
        comparison = reports["comparison"]
        require(
            fairness["status"] == "verified_descriptive"
            and comparison["status"] == "verified_nonpayable_comparison",
            "incomplete research reports",
        )
        fair = fairness["report"]
        compare = comparison["report"]
        require(
            fair["nonpayable"] is True
            and fair["accumulation"] == accumulated.to_dict(),
            "fairness source mismatch",
        )
        require(
            fair["completion_verified"] is True
            and fair["completion_assessment_sha256"] == completion.content_sha256
            and fair["ledger_snapshot_sha256"] == accumulated.content_sha256
            and fair["provisional"] is False,
            "fairness completion/source binding differs",
        )
        require(
            fair["cumulative_all_registered"]
            == exact_document(
                reward_gini(
                    tuple(
                        (p.participant_id, p.total_units)
                        for p in accumulated.participants
                    )
                )
            ),
            "saved cumulative Gini differs from ledger",
        )
        require(
            compare["nonpayable"] is True and compare["source"] == fair,
            "comparison/fairness source mismatch",
        )
        require(
            compare["definitions"] == exact_document(POLICIES),
            "comparison definitions changed",
        )
        require(
            compare["primary"]["included_round_ids"]
            == list(accumulated.included_round_ids[1:])
            and compare["secondary"]["included_round_ids"]
            == list(accumulated.included_round_ids),
            "comparison round coverage differs",
        )
        policies = compare["secondary"]["policies"]
        require(
            {p["policy_id"] for p in policies}
            == {"equal", "contribution_only", "fixed_20_80", "adaptive"},
            "incompatible comparison policies",
        )
        require(
            compare["schema_version"] == "four_policy_report_v1",
            "incompatible comparison method",
        )
        adaptive = next(p for p in policies if p["policy_id"] == "adaptive")
        require(
            {p["participant_id"]: p["total_units"] for p in adaptive["participants"]}
            == {p.participant_id: p.total_units for p in accumulated.participants},
            "adaptive comparison parity failed",
        )
        for policy in policies:
            require(
                policy["total_budget_units"] == accumulated.total_budget_units
                and policy["total_allocated_units"] + policy["total_retained_units"]
                == accumulated.total_budget_units,
                "counterfactual budget mismatch",
            )
            require(
                sum(p["total_units"] for p in policy["participants"])
                == policy["total_allocated_units"]
                and sum(r["allocated_units"] for r in policy["rounds"])
                == policy["total_allocated_units"],
                "counterfactual summary mismatch",
            )
            for participant in policy["participants"]:
                require(
                    participant["basic_units"] + participant["bonus_units"]
                    == participant["total_units"]
                    and min(participant["basic_units"], participant["bonus_units"])
                    >= 0,
                    "invalid counterfactual amounts",
                )
            require(
                [r["source_allocation_sha256"] for r in policy["rounds"]]
                == [a.content_hash for a in current.allocations],
                "counterfactual allocation sources differ",
            )
        budget, allocated = (
            accumulated.total_budget_units,
            accumulated.total_allocated_units,
        )
        n = len(termination.rounds)
        require(
            budget == n * 10000 and str(accumulated.precision) == "0.01",
            "study rate/precision mismatch",
        )
        signs = {"positive": 0, "negative": 0, "zero": 0}
        for participant in accumulated.participants:
            history = participant.history
            signs["positive"] += history.positive_count
            signs["negative"] += history.negative_count
            signs["zero"] += history.zero_count
        participants = [
            dict(
                participant_id=p.participant_id,
                basic_units=p.basic_units,
                bonus_units=p.bonus_units,
                total_units=p.total_units,
                approved_share=Fraction(p.total_units, budget) if budget else None,
                allocated_share=Fraction(p.total_units, allocated)
                if allocated
                else None,
                average_units_per_round=Fraction(p.total_units, n),
            )
            for p in accumulated.participants
        ]
        history = read_json((adapter.evidence_root / "history.json").read_bytes())
        selected = history[termination.selected_round - 1]
        fallback = sum(
            a.request.round_id > 1 and a.allocation.method == "no_positive_fallback"
            for a in current.allocations
        )
        row = dict(
            seed=snapshot.identity.seed,
            identity=exact_document(snapshot.identity),
            evidence_kind=descriptor["evidence_kind"],
            descriptor_reference=ref,
            executed_rounds=n,
            selected_round=termination.selected_round,
            validation_accuracy=repr(selected["val_accuracy"]),
            validation_macro_f1=repr(selected["val_f1_macro"]),
            adaptive_rounds=n - 1,
            contribution_signs=signs,
            no_positive_fallback_count=fallback,
            no_positive_fallback_frequency=Fraction(fallback, n - 1) if n > 1 else None,
            total_budget_units=budget,
            total_allocated_units=allocated,
            total_retained_units=accumulated.total_retained_units,
            total_basic_units=accumulated.total_basic_units,
            total_bonus_units=accumulated.total_bonus_units,
            allocation_fraction=Fraction(allocated, budget) if budget else None,
            allocation_percentage=100 * Fraction(allocated, budget) if budget else None,
            retention_percentage=100
            * Fraction(accumulated.total_retained_units, budget)
            if budget
            else None,
            percentage_unit="percent",
            retention_fraction=Fraction(accumulated.total_retained_units, budget)
            if budget
            else None,
            participants=participants,
            reward_gini=fair["cumulative_all_registered"],
            reward_gini_eligible=fair["cumulative_eligible_only"],
            alignment=adaptive["cumulative_signed_vs_total"],
            equal_treatment=[r["equal_treatment"] for r in fair["rounds"]],
            stability=fair["adaptive_stability"],
            full_run_stability=fair["full_run_stability"],
            manipulation_indicators=fair["manipulation_indicators"],
            primary_comparison=compare["primary"],
            secondary_comparison=compare["secondary"],
            comparison_method=compare["schema_version"],
            policy_sha256=accumulated.policy_sha256,
            budget_binding_sha256=current.budget_binding.canonical_sha256,
            completion_sha256=completion.content_sha256,
            draft_sha256=check.draft.content_sha256,
        )
    require(
        wf.inventory(adapter.evidence_root) == before
        and wf.verify_inventory(
            descriptor["result_root"], descriptor["result_inventory"]
        )
        == expected_files,
        "sources changed during aggregation verification",
    )
    wf.pinned(descriptor["ledger_reference"])
    wf.read_config(
        config_ref["path"], config_ref["sha256"], "reward_analysis_orchestration_v1"
    )
    return row


def statistics(values):
    values = tuple(v for v in values if v is not None)
    if not values:
        return dict(
            n=0,
            mean=None,
            population_variance=None,
            population_standard_deviation=None,
            minimum=None,
            maximum=None,
        )
    mean = sum(values, Fraction()) / len(values)
    variance = sum(((v - mean) ** 2 for v in values), Fraction()) / len(values)
    with localcontext(Context(prec=40, rounding=ROUND_HALF_EVEN)):
        deviation = str(
            (Decimal(variance.numerator) / Decimal(variance.denominator)).sqrt()
        )
    return dict(
        n=len(values),
        mean=mean,
        population_variance=variance,
        population_standard_deviation=deviation,
        minimum=min(values),
        maximum=max(values),
    )


def aggregate(references, *, expected_seeds=(42, 123, 2026, 777, 1001)):
    require(
        type(expected_seeds) is tuple
        and len(expected_seeds) == len(set(expected_seeds))
        and all(type(s) is int for s in expected_seeds),
        "invalid expected seed set",
    )
    with wf.analysis_safety():
        rows = tuple(verify_result(ref) for ref in references)
    ids = tuple(r["seed"] for r in rows)
    require(
        bool(rows) and len(ids) == len(set(ids)) and set(ids).issubset(expected_seeds),
        "duplicate or unexpected seed",
    )
    require(
        len(
            {
                (
                    r["identity"]["experiment_id"],
                    r["identity"]["policy_version"],
                    r["policy_sha256"],
                    r["comparison_method"],
                    r["evidence_kind"],
                )
                for r in rows
            }
        )
        == 1,
        "incompatible research results",
    )
    require(
        len({tuple(p["participant_id"] for p in r["participants"]) for r in rows}) == 1,
        "incompatible participant identities",
    )
    ordered = tuple(sorted(rows, key=lambda r: expected_seeds.index(r["seed"])))
    summary = dict(
        executed_rounds=statistics(Fraction(r["executed_rounds"]) for r in rows),
        validation_accuracy=statistics(
            Fraction(r["validation_accuracy"]) for r in rows
        ),
        validation_macro_f1=statistics(
            Fraction(r["validation_macro_f1"]) for r in rows
        ),
        reward_gini=statistics(fraction(r["reward_gini"]["standard"]) for r in rows),
        normalized_reward_gini=statistics(
            fraction(r["reward_gini"]["normalized"]) for r in rows
        ),
        allocation_fraction=statistics(r["allocation_fraction"] for r in rows),
        retention_fraction=statistics(r["retention_fraction"] for r in rows),
        no_positive_fallback_frequency=statistics(
            r["no_positive_fallback_frequency"] for r in rows
        ),
        participant_approved_share={
            pid: statistics(
                next(
                    p["approved_share"]
                    for p in r["participants"]
                    if p["participant_id"] == pid
                )
                for r in rows
            )
            for pid in (p["participant_id"] for p in rows[0]["participants"])
        },
        participant_allocated_share={
            pid: statistics(
                next(
                    p["allocated_share"]
                    for p in r["participants"]
                    if p["participant_id"] == pid
                )
                for r in rows
            )
            for pid in (p["participant_id"] for p in rows[0]["participants"])
        },
        counterfactual_policy_gini={
            policy: statistics(
                fraction(
                    next(
                        p
                        for p in r["secondary_comparison"]["policies"]
                        if p["policy_id"] == policy
                    )["all_registered_gini"]["standard"]
                )
                for r in rows
            )
            for policy in ("equal", "contribution_only", "fixed_20_80", "adaptive")
        },
    )
    return dict(
        schema_version="cross_seed_research_aggregate_v1",
        nonpayable=True,
        sample_size=len(rows),
        complete_study=set(ids) == set(expected_seeds),
        expected_seeds=expected_seeds,
        missing_seeds=tuple(s for s in expected_seeds if s not in ids),
        seeds=ordered,
        statistics=summary,
        statistics_definition="Descriptive unweighted completed-seed means and population variance; rounds are not independent seeds; undefined values excluded with explicit n.",
        limitations=(
            "No significance, universal fairness or policy superiority is inferred.",
            "Different seed trajectories/durations require budget normalization; raw totals remain duration dependent.",
            "Counterfactual policies do not demonstrate changed participant behavior. Synthetic attack findings are not agency accusations.",
            "Source hashes establish consistency with trusted pins, not privileged-controller honesty.",
        ),
    )


def export(report, output):
    root = wf.new_output(output)
    root.mkdir(exist_ok=False)
    wf.save(
        root,
        "aggregate.json",
        dict(payload=report, canonical_sha256=canonical_hash(exact_document(report))),
    )
    with (root / "participants.csv").open("x", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream)
        writer.writerow(
            (
                "seed",
                "rounds",
                "participant",
                "basic_units",
                "bonus_units",
                "total_units",
                "approved_share",
                "allocated_share",
                "average_units_per_round",
                "allocation_percentage",
                "retention_percentage",
            )
        )
        for row in report["seeds"]:
            for p in row["participants"]:
                writer.writerow(
                    (
                        row["seed"],
                        row["executed_rounds"],
                        p["participant_id"],
                        p["basic_units"],
                        p["bonus_units"],
                        p["total_units"],
                        p["approved_share"],
                        p["allocated_share"],
                        p["average_units_per_round"],
                        row["allocation_percentage"],
                        row["retention_percentage"],
                    )
                )
    text = (
        "# Source-bound research aggregate\n\nCompleted seeds: "
        + str(report["sample_size"])
        + "; missing: "
        + str(report["missing_seeds"])
        + ". All results are nonpayable and drafts remain unapproved.\n\n| Seed | Rounds | Best | Budget | Allocated | Retained | Allocation fraction | Standard Reward Gini |\n|---|---:|---:|---:|---:|---:|---|---|\n"
    )
    for r in report["seeds"]:
        text += f"| {r['seed']} | {r['executed_rounds']} | {r['selected_round']} | {r['total_budget_units']} | {r['total_allocated_units']} | {r['total_retained_units']} | {r['allocation_fraction']} | {fraction(r['reward_gini']['standard'])} |\n"
    text += "\n" + "\n\n".join(report["limitations"]) + "\n"
    (root / "aggregate.md").write_text(text, encoding="utf-8")
    return wf.seal(root)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--sources",
        required=True,
        help="JSON list of externally pinned completed-result descriptors",
    )
    parser.add_argument("--sources-sha256", required=True)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    references = read_json(
        wf.pinned(dict(path=args.sources, sha256=args.sources_sha256))
    )
    print(export(aggregate(references), args.output))


if __name__ == "__main__":
    main()
