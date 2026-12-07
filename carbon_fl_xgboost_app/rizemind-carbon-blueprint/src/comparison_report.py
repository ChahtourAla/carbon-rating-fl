"""Reporting from measured transactions only; null means unavailable."""

from __future__ import annotations

import csv
import statistics
from decimal import Decimal

from src.v7_bundle import read, write


def union_seconds(intervals):
    total, end = 0.0, float("-inf")
    for start, stop in sorted(intervals):
        if stop < start:
            raise ValueError("Invalid timing interval")
        total += max(0.0, stop - max(start, end))
        end = max(end, stop)
    return total


def csv_file(path, rows):
    keys = sorted({key for row in rows for key in row})
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=keys, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def report(runs, output, config_path):
    output.mkdir(parents=True, exist_ok=False)
    config = read(config_path)
    transactions, summaries, rounds, rpc_failures = [], [], [], []
    # Accept one run root or a parent containing multiple run/deployment roots.
    directories = sorted({p.parent for p in runs.rglob("started.json")})
    for directory in directories:
        started = read(directory / "started.json")
        completed = (
            read(directory / "completed.json")
            if (directory / "completed.json").exists()
            else {}
        )
        entries = [read(p) for p in (directory / "transactions").glob("0x*.json")]
        spans = [read(p) for p in (directory / "transactions").glob("span_*.json")]
        rpc_failures.extend(
            read(p) for p in (directory / "transactions").glob("rpc_error_*.json")
        )
        for tx in entries:
            flat = {key: value for key, value in tx.items() if key != "receipt"}
            for key in (
                "round",
                "gas_used",
                "effective_gas_price",
                "execution_fee_base_units",
                "l1_fee_base_units",
                "operator_fee_base_units",
                "total_fee_base_units",
                "submission_seconds",
                "submission_to_receipt_seconds",
                "submission_to_confirmation_seconds",
                "submission_to_finality_upper_bound_seconds",
                "finality_observation",
                "rpc_error_code",
            ):
                flat.setdefault(key, None)
            transactions.append(flat)
        model = directory / "model"
        train = (
            read(model / "training_complete.json")
            if (model / "training_complete.json").exists()
            else {}
        )
        validation = (
            read(model / "validation_metrics.json")
            if (model / "validation_metrics.json").exists()
            else {}
        )
        frozen = (
            read(model / "frozen_configuration.json")
            if (model / "frozen_configuration.json").exists()
            else {}
        )
        test = (
            read(directory / "final_evaluation/metrics.json")
            if (directory / "final_evaluation/metrics.json").exists()
            else {}
        )
        fees = [
            int(tx["total_fee_base_units"])
            for tx in entries
            if tx.get("total_fee_base_units") is not None
        ]
        complete_fees = len(fees) == len(entries) and bool(entries)
        network = config["networks"][started["network"]]
        waits = [(span["start_epoch"], span["end_epoch"]) for span in spans]
        wall_end = completed.get("training_end_epoch")
        wall_start = completed.get("training_start_epoch")
        wait_union = (
            union_seconds(
                [
                    (max(a, wall_start), min(b, wall_end))
                    for a, b in waits
                    if wall_start is not None and b >= wall_start and a <= wall_end
                ]
            )
            if wall_start
            else None
        )
        elapsed = completed.get("training_wall_seconds")
        row = {
            key: started[key]
            for key in ("run_id", "network", "seed", "repeat")
            if key in started
        }
        row["batch_id"] = started.get("batch_id", directory.parent.name)
        row.update(
            phase=started.get("phase", "training"),
            completed=bool(completed),
            smoke=completed.get("smoke", False),
            currency=network["currency"],
            transactions=len(entries),
            successful_transactions=sum(tx["status"] == "success" for tx in entries),
            failed_transactions=sum(
                tx["status"] in {"reverted", "rejected", "superseded"} for tx in entries
            ),
            unresolved_transactions=sum(
                tx["status"] in {"intent", "accepted", "uncertain"} for tx in entries
            ),
            duplicate_send_requests=sum(
                tx.get("duplicate_send_requests", 0) for tx in entries
            ),
            fee_complete=complete_fees,
            observed_fee_subtotal_base_units=str(sum(fees)) if fees else None,
            total_fee_base_units=str(sum(fees)) if complete_fees else None,
            total_fee_tokens=str(
                Decimal(sum(fees)) / Decimal(10) ** network["decimals"]
            )
            if complete_fees
            else None,
            total_wall_seconds=completed.get("total_wall_seconds"),
            training_wall_seconds=elapsed,
            blockchain_wait_union_seconds=wait_union,
            non_receipt_wait_wall_seconds=max(0.0, elapsed - wait_union)
            if elapsed is not None and wait_union is not None
            else None,
            best_round=train.get("best_round"),
            completed_rounds=train.get("completed_rounds"),
            model_sha256=frozen.get("model_sha256"),
            input_manifest_sha256=frozen.get("input_manifest_sha256"),
            **{f"validation_{k}": v for k, v in validation.items()},
            **{f"test_{k}": v for k, v in test.items()},
        )
        latencies = [
            tx["submission_to_confirmation_seconds"]
            for tx in entries
            if tx.get("submission_to_confirmation_seconds") is not None
        ]
        row["confirmation_seconds_mean"] = (
            statistics.mean(latencies) if latencies else None
        )
        row["confirmation_seconds_median"] = (
            statistics.median(latencies) if latencies else None
        )
        row["confirmation_seconds_p95"] = (
            sorted(latencies)[min(len(latencies) - 1, int(0.95 * len(latencies)))]
            if latencies
            else None
        )
        row["transaction_success_rate"] = (
            row["successful_transactions"] / len(entries) if entries else None
        )
        row["fee_base_units_per_round"] = (
            str(Decimal(sum(fees)) / Decimal(train["completed_rounds"]))
            if complete_fees and train.get("completed_rounds")
            else None
        )
        if (model / "round_times.json").exists():
            for r in read(model / "round_times.json"):
                rounds.append(dict(row, **r))
        summaries.append(row)
    csv_file(output / "transactions.csv", transactions)
    csv_file(output / "rpc_failures.csv", rpc_failures)
    csv_file(output / "runs.csv", summaries)
    csv_file(output / "rounds.csv", rounds)
    operation_rows = []
    for network in sorted({tx["network"] for tx in transactions}):
        for operation in sorted(
            {tx["operation"] for tx in transactions if tx["network"] == network}
        ):
            values = [
                tx
                for tx in transactions
                if tx["network"] == network and tx["operation"] == operation
            ]
            fees = [
                int(tx["total_fee_base_units"])
                for tx in values
                if tx.get("total_fee_base_units") is not None
            ]
            operation_rows.append(
                {
                    "network": network,
                    "operation": operation,
                    "count": len(values),
                    "fee_sample_count": len(fees),
                    "mean_fee_base_units": str(Decimal(sum(fees)) / len(fees))
                    if fees
                    else None,
                }
            )
    csv_file(output / "operations.csv", operation_rows)
    seed_rows = []
    for network, seed in sorted(
        {(r["network"], r.get("seed")) for r in summaries if r.get("seed") is not None}
    ):
        values = [
            r
            for r in summaries
            if r["network"] == network
            and r.get("seed") == seed
            and r["phase"] == "training"
            and not r["smoke"]
        ]
        successful = [r for r in values if r["completed"]]
        hashes = {r["model_sha256"] for r in successful}
        seed_rows.append(
            {
                "network": network,
                "seed": seed,
                "attempted_runs": len(values),
                "completed_runs": len(successful),
                "distinct_model_hashes": len(hashes),
                "minimum_repeats_met": len(successful)
                >= config["recommendation"]["minimum_completed_repeats_per_seed"],
            }
        )
    csv_file(output / "per_seed_coverage.csv", seed_rows)
    aggregates = []
    for network in sorted({r["network"] for r in summaries}):
        values = [
            r
            for r in summaries
            if r["network"] == network and r["phase"] == "training" and not r["smoke"]
        ]
        for metric in (
            "total_fee_tokens",
            "training_wall_seconds",
            "confirmation_seconds_mean",
            "transaction_success_rate",
            "validation_f1_macro",
            "test_macro_f1",
        ):
            numbers = [
                (
                    Decimal(r[metric])
                    if metric == "total_fee_tokens"
                    else float(r[metric])
                )
                for r in values
                if r.get(metric) is not None and r["completed"]
            ]
            aggregates.append(
                {
                    "network": network,
                    "metric": metric,
                    "sample_count": len(numbers),
                    "currency": config["networks"][network]["currency"]
                    if metric == "total_fee_tokens"
                    else None,
                    "mean": statistics.mean(numbers) if numbers else None,
                    "std": statistics.stdev(numbers) if len(numbers) > 1 else None,
                }
            )
    csv_file(output / "aggregate.csv", aggregates)
    write(output / "recommendation_criteria.json", config["recommendation"])
    lines = [
        "# V7 blockchain comparison",
        "",
        "Only observed data is reported. Fees are test-token costs, not production expenditure.",
        "Different currencies are not ranked by raw token amounts. No fiat price assumptions are applied.",
        "Inclusion/depth confirmation is distinct from consensus or L1 finality. Post-run finalized-tag observations are upper bounds.",
        "Hedera totals use matched Mirror Node consensus charged_tx_fee records (tinybars converted to weibars), including node/network/service charges. Gas alone is not a complete Hedera fee. Relay-provider charges outside consensus records remain unavailable; saved transfers identify observed payer flows. Mirror-observed consensus timing is an upper bound, not Ethereum block finality.",
        "Receipt-wait intervals are unioned across processes. The remaining wall time includes compute, RPC, communication and orchestration; it is not pure training compute.",
        "Client compute sums are CPU-work durations and overlap across clients; do not add them to wall time.",
        "Smoke runs and incomplete runs are excluded from aggregate performance averages; runs.csv preserves their status.",
        "Unresolved/rejected transactions can make fee totals unavailable. Subtotals are explicitly labeled.",
        "Seeds measure model variation; repeat runs measure network variation. Repeats of the same seed are not independent model samples.",
        "Deployment records must be supplied under the report root to include one-time deployment costs.",
        "",
        f"Observed runs: {len(summaries)}. Transaction records: {len(transactions)}.",
        "",
        "No automatic universal winner is claimed. Compare reliability first, then latency/runtime using the saved criteria; inspect balanced seed/repeat coverage before drawing conclusions.",
    ]
    table = [
        "| Network | Metric | Mean | SD | Samples | Currency |",
        "|---|---|---:|---:|---:|---|",
    ]
    for value in aggregates:
        table.append(
            "| "
            + " | ".join(
                str(value.get(key)) if value.get(key) is not None else "unavailable"
                for key in (
                    "network",
                    "metric",
                    "mean",
                    "std",
                    "sample_count",
                    "currency",
                )
            )
            + " |"
        )
    lines.append("\n".join(table))
    ranking = []
    for network in sorted({r["network"] for r in summaries}):
        coverage = [r for r in seed_rows if r["network"] == network]
        full = [
            r
            for r in summaries
            if r["network"] == network and r["phase"] == "training" and not r["smoke"]
        ]
        tx_count = sum(r["transactions"] for r in full)
        success = (
            sum(r["successful_transactions"] for r in full) / tx_count
            if tx_count
            else None
        )
        eligible = (
            len(coverage) == 5
            and all(r["minimum_repeats_met"] for r in coverage)
            and success is not None
            and success >= config["recommendation"]["minimum_success_rate"]
            and all(r["completed"] for r in full)
        )
        metrics = {
            v["metric"]: v["mean"] for v in aggregates if v["network"] == network
        }
        ranking.append(
            {
                "network": network,
                "eligible": eligible,
                "reliability": success,
                "confirmation_latency": metrics.get("confirmation_seconds_mean"),
                "runtime": metrics.get("training_wall_seconds"),
            }
        )
    priorities = config["recommendation"]["priorities"]
    if any(
        key not in {"reliability", "confirmation_latency", "runtime"}
        for key in priorities
    ):
        raise ValueError("Unsupported non-cost recommendation priority")
    candidates = [
        r
        for r in ranking
        if r["eligible"] and all(r[key] is not None for key in priorities)
    ]
    candidates.sort(
        key=lambda r: tuple(
            -r[key] if key == "reliability" else r[key] for key in priorities
        )
    )
    write(
        output / "recommendation.json",
        {
            "coverage": ranking,
            "non_cost_order": [r["network"] for r in candidates],
            "cost_comparison": "unavailable without dated conversion inputs",
            "universal_winner": None,
        },
    )
    lines.append(
        "Non-cost ordering under the saved criteria: "
        + (
            ", ".join(r["network"] for r in candidates)
            if candidates
            else "insufficient complete seed/repeat coverage"
        )
    )
    (output / "report.md").write_text("\n\n".join(lines) + "\n", encoding="utf-8")
    if summaries:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        for metric in (
            "training_wall_seconds",
            "confirmation_seconds_mean",
            "transaction_success_rate",
            "total_fee_tokens",
        ):
            values = [
                r
                for r in summaries
                if r.get(metric) is not None
                and r["phase"] == "training"
                and not r["smoke"]
                and r["completed"]
            ]
            if not values:
                continue
            if metric == "total_fee_tokens":
                # Different currencies require separate panels, not a raw-token ranking.
                currencies = sorted({r["currency"] for r in values})
                fig, axes = plt.subplots(
                    len(currencies), 1, figsize=(10, 4 * len(currencies)), squeeze=False
                )
                for axis, currency in zip(axes[:, 0], currencies):
                    group = [r for r in values if r["currency"] == currency]
                    axis.bar(range(len(group)), [float(r[metric]) for r in group])
                    axis.set_xticks(
                        range(len(group)),
                        [r["run_id"] for r in group],
                        rotation=75,
                        ha="right",
                    )
                    axis.set_ylabel("Test " + currency + " per run")
                fig.tight_layout()
                fig.savefig(output / "total_fee_tokens.png", dpi=160)
                plt.close(fig)
                continue
            fig, axis = plt.subplots(figsize=(10, 4))
            axis.bar(range(len(values)), [float(r[metric]) for r in values])
            axis.set_xticks(
                range(len(values)),
                [r["run_id"] for r in values],
                rotation=75,
                ha="right",
            )
            axis.set_ylabel(
                metric
                + (
                    " (different currencies; see runs.csv)"
                    if metric == "total_fee_tokens"
                    else ""
                )
            )
            fig.tight_layout()
            fig.savefig(output / (metric + ".png"), dpi=160)
            plt.close(fig)
