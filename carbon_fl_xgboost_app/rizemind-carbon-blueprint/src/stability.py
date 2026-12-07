"""Within-seed statistics and artifact-only reports. Never loads wallet secrets or test data."""

import csv
import itertools
import json
import math
from collections import Counter, defaultdict
from decimal import Decimal, localcontext
from pathlib import Path

import numpy as np
from scipy.stats import skew, t

from src.comparison_report import union_seconds
from src.v7_bundle import read, write


def describe(values):
    with localcontext() as context:
        context.prec = 200
        return _describe(values)


def _describe(values):
    values = [Decimal(str(v)) for v in values if v is not None]
    if not values:
        return {
            "n": 0,
            "mean": None,
            "median": None,
            "sample_variance": None,
            "sample_sd": None,
            "cv": None,
            "ci_low": None,
            "ci_high": None,
            "relative_ci_halfwidth": None,
            "minimum": None,
            "maximum": None,
            "iqr": None,
            "ci_method": "unavailable",
        }
    values.sort()
    n = len(values)
    mean = sum(values) / n

    def quantile(p):
        index = Decimal(str(p)) * (n - 1)
        low = int(index)
        weight = index - low
        return values[low] * (1 - weight) + values[min(low + 1, n - 1)] * weight

    var = sum((x - mean) ** 2 for x in values) / (n - 1) if n > 1 else None
    sd = var.sqrt() if var is not None else None
    cv = sd / abs(mean) if sd is not None and abs(mean) > Decimal("1e-12") else None
    lo = hi = None
    method = "unavailable"
    if n > 1:
        if n >= 10 and var and abs(float(skew([float(x - mean) for x in values]))) > 1:
            rng = np.random.default_rng(2026)
            offsets = [float(x - mean) for x in values]
            samples = np.mean(rng.choice(offsets, size=(4000, n), replace=True), axis=1)
            a, b = np.quantile(samples, [0.025, 0.975])
            lo = mean + Decimal(str(a))
            hi = mean + Decimal(str(b))
            method = "percentile_bootstrap_mean_4000_exploratory_small_sample"
        else:
            half = Decimal(str(float(t.ppf(0.975, n - 1)))) * sd / Decimal(n).sqrt()
            lo, hi = mean - half, mean + half
            method = "student_t_mean_assumes_approximately_normal; exploratory_if_small_or_skewed"
    result = {
        "n": n,
        "mean": mean,
        "median": quantile(0.5),
        "sample_variance": var,
        "sample_sd": sd,
        "cv": cv,
        "ci_low": lo,
        "ci_high": hi,
        "relative_ci_halfwidth": (hi - lo) / (2 * abs(mean))
        if lo is not None and abs(mean) > Decimal("1e-12")
        else None,
        "minimum": values[0],
        "maximum": values[-1],
        "iqr": quantile(0.75) - quantile(0.25),
        "ci_method": method,
    }
    return {k: str(v) if isinstance(v, Decimal) else v for k, v in result.items()}


def wilson(successes, n):
    if n == 0:
        return None, None
    z = 1.959963984540054
    p = successes / n
    den = 1 + z * z / n
    mid = (p + z * z / (2 * n)) / den
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return max(0, mid - half), min(1, mid + half)


def jsonlines(path):
    if not path.exists():
        return []
    result = []
    with path.open(encoding="utf-8") as handle:
        for line in handle:
            try:
                result.append(json.loads(line))
            except json.JSONDecodeError:
                # Interrupted last records are missing observations, never zero.
                result.append({"incomplete_record": True})
    return result


def csv_export(path, rows):
    columns = (
        sorted(set().union(*(r.keys() for r in rows))) if rows else ["no_observations"]
    )
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=columns)
        writer.writeheader()
        for row in rows:
            writer.writerow(
                {
                    k: json.dumps(v, sort_keys=True)
                    if isinstance(v, (dict, list))
                    else v
                    for k, v in row.items()
                }
            )


def lineage(root):
    from src.campaign import load_plan
    from src.v7_bundle import sha

    if isinstance(root, (list, tuple)):
        combined = {}
        names = {}
        for item in root:
            for folder, plan in lineage(item):
                name = plan["campaign_id"]
                if name in names and names[name] != folder:
                    raise ValueError("Duplicate campaign ID in different directories")
                names[name] = folder
                combined[folder] = (folder, plan)
        return list(combined.values())
    seen = set()
    parts = []
    while root:
        root, p = load_plan(root)
        if root in seen:
            raise ValueError("Campaign lineage cycle")
        seen.add(root)
        parts.append((root, p))
        if not p.get("parent"):
            break
        parent = Path(p["parent"])
        if sha(parent / "campaign.json") != p["parent_sha256"]:
            raise ValueError("Parent campaign hash mismatch")
        root = parent
    return list(reversed(parts))


def observations(root, request_sink=None):
    from src.campaign import attempt_status

    attempts = []
    requests = []
    transactions = []
    phases = []
    rounds = []
    hosts = []
    for folder, p in lineage(root):
        for job in p["jobs"]:
            d = folder / job["attempt_id"] / "j"
            state = folder / "states" / (job["attempt_id"] + ".json")
            state = read(state) if state.exists() else {}
            completed = (
                read(d / "completed.json") if (d / "completed.json").exists() else {}
            )
            timing = (
                read(d / "execution_timing.json")
                if (d / "execution_timing.json").exists()
                else {}
            )
            partial = (
                read(d / "model/partial_progress.json")
                if (d / "model/partial_progress.json").exists()
                else {}
            )
            txs = [read(f) for f in (d / "transactions").glob("0x*.json")]
            spans = [read(f) for f in (d / "transactions").glob("span_*.json")]
            rpcs = jsonlines(d / "transactions/rpc_requests.jsonl")
            context = {
                **job,
                "campaign_id": p["campaign_id"],
                "study_id": p["study_id"],
                "stage": p["stage"],
                "protocol_hash": p["protocol_hash"],
            }
            valid_rpc = [r for r in rpcs if not r.get("incomplete_record")]
            method_groups = defaultdict(list)
            for request in valid_rpc:
                method_groups[request["method"]].append(request)
            method_metrics = {
                method: {
                    "requests": len(items),
                    "errors": sum(not r["success"] for r in items),
                    "mean_seconds": sum(r["elapsed_seconds"] for r in items)
                    / len(items),
                    "backoff_seconds": sum(
                        r.get("retry_delay_seconds") or 0 for r in items
                    ),
                }
                for method, items in method_groups.items()
            }
            fees = [
                int(tx["total_fee_base_units"])
                for tx in txs
                if tx.get("total_fee_base_units") is not None
            ]
            host = jsonlines(folder / (job["attempt_id"] + "_host.jsonl"))
            times = [
                (s["start_epoch"], s["end_epoch"])
                for s in spans
                if s["kind"] == "receipt_wait"
            ]
            proof = (
                read(d / "model/reproduction.json")
                if (d / "model/reproduction.json").exists()
                else {}
            )
            train = (
                read(d / "model/training_complete.json")
                if (d / "model/training_complete.json").exists()
                else {}
            )
            metrics = (
                read(d / "model/validation_metrics.json")
                if (d / "model/validation_metrics.json").exists()
                else {}
            )
            frozen_model = (
                read(d / "model/frozen_configuration.json")
                if (d / "model/frozen_configuration.json").exists()
                else {}
            )
            elapsed = completed.get("training_wall_seconds")
            if completed:
                start, end = (
                    completed["training_start_epoch"],
                    completed["training_end_epoch"],
                )
                times = [
                    (max(a, start), min(b, end))
                    for a, b in times
                    if a <= end and b >= start
                ]
            elif (
                timing.get("training_start_epoch") is not None
                and timing.get("training_end_epoch") is not None
            ):
                start, end = (
                    timing["training_start_epoch"],
                    timing["training_end_epoch"],
                )
                times = [
                    (max(a, start), min(b, end))
                    for a, b in times
                    if a <= end and b >= start
                ]
            wait = union_seconds(times) if times else None
            started = state.get("started_epoch")
            end = state.get("end_epoch")
            row = {
                **context,
                "status": attempt_status(folder, job),
                "started_epoch": started,
                "end_epoch": end,
                "total_runtime_seconds": (end - started)
                if completed and end and started
                else completed.get("total_wall_seconds"),
                "training_execution_wall_seconds": elapsed,
                "observed_attempt_seconds": end - started if end and started else None,
                "runtime_censored": not bool(completed),
                "recorded_failure_type": state.get("error_type"),
                "partial_training_wall_seconds": timing.get(
                    "training_wall_seconds_observed"
                )
                if not completed
                else None,
                "fully_closed_rounds_before_failure": partial.get("fully_closed_rounds")
                if not completed
                else None,
                "last_observed_round": partial.get("round"),
                "last_observed_phase": partial.get("phase"),
                "partial_round_records_available": (
                    d / "model/partial_rounds.json"
                ).exists(),
                "finality_observed_transactions": sum(
                    t.get("finality_observed_epoch") is not None for t in txs
                ),
                "finality_unavailable_transactions": sum(
                    t.get("finality_observed_epoch") is None for t in txs
                ),
                "finality_unavailable_reasons": dict(
                    Counter(
                        t.get("finality_unavailable_reason", "not_recorded")
                        for t in txs
                        if t.get("finality_observed_epoch") is None
                    )
                ),
                "receipt_wait_union_seconds": wait,
                "non_receipt_wait_seconds": max(0, elapsed - wait)
                if elapsed is not None and wait is not None
                else None,
                "rpc_telemetry_available": (
                    d / "transactions/rpc_requests.jsonl"
                ).exists(),
                "rpc_methods": method_metrics,
                "rpc_requests": len(valid_rpc) if rpcs else None,
                "rpc_errors": sum(not r.get("success", False) for r in valid_rpc)
                if rpcs
                else None,
                "rpc_backoff_seconds": sum(
                    r.get("retry_delay_seconds") or 0 for r in valid_rpc
                )
                if rpcs
                else None,
                "rpc_request_mean_seconds": sum(r["elapsed_seconds"] for r in valid_rpc)
                / len(valid_rpc)
                if valid_rpc
                else None,
                "transactions": len(txs),
                "fee_complete": bool(txs)
                and len(fees) == len(txs)
                and all(t.get("fee_complete") is True for t in txs),
                "fee_base_units": str(sum(fees))
                if txs and len(fees) == len(txs)
                else None,
                "observed_fee_subtotal_base_units": str(sum(fees)) if fees else None,
                "model_exact": bool(proof) and all(proof.values()),
                "model_sha256": frozen_model.get("model_sha256"),
                "reproduction": proof,
                "best_round": train.get("best_round"),
                "completed_rounds": train.get("completed_rounds"),
                "validation_metrics": metrics,
                "host_samples": len(host),
                "host_memory_peak_percent": max(
                    (
                        h["memory_percent"]
                        for h in host
                        if h.get("memory_percent") is not None
                    ),
                    default=None,
                ),
                "host_gap_observed": any(
                    h.get("suspension_or_clock_gap") for h in host
                ),
            }
            attempts.append(row)
            if state.get("status") in {"failed", "interrupted"} or state.get(
                "error_type"
            ):
                from src.failures import explain

                row.update(explain(d, state, valid_rpc, txs))
                row["initial_failure_explanation"] = state.get("failure_explanation")
                row["initial_failure_category"] = state.get("failure_category")
                if row.get("failure_category") == "unknown" and state.get(
                    "failure_category"
                ) not in {None, "unknown"}:
                    row.update(
                        {k: v for k, v in state.items() if k.startswith("failure_")}
                    )
            for metric_key in ("accuracy", "f1_macro", "f1_weighted"):
                row["validation_" + metric_key] = metrics.get(metric_key)
            if request_sink:
                for r in rpcs:
                    request_sink({**context, **r})
            else:
                requests.extend({**context, **r} for r in rpcs)
            transactions.extend({**context, **tx} for tx in txs)
            phases.extend(
                {
                    **context,
                    **s,
                    "timing_definition": "inclusive; nested/parallel spans must not be added",
                }
                for s in spans
            )
            hosts.extend({**context, **h} for h in host)
            roundfile = d / "model/round_times.json"
            if roundfile.exists():
                rounds.extend({**context, **r} for r in read(roundfile))
    return attempts, requests, transactions, phases, rounds, hosts


def summarize(rows, policy):
    grouped = defaultdict(list)
    keys = ("study_id", "network", "rpc_profile", "seed", "protocol_hash", "stage")
    for row in rows:
        grouped[tuple(row[k] for k in keys)].append(row)
    summaries = []
    for group, items in grouped.items():
        attempted = [r for r in items if r["status"] != "scheduled"]
        good = [r for r in items if r["status"] == "completed"]
        failed = [
            r
            for r in items
            if r["status"] == "failed_reconciled"
            or (r["status"] != "completed" and r.get("recorded_failure_type"))
        ]
        terminal = len(good) + len(failed)
        coverage_complete = terminal == len(items)
        low, high = wilson(len(good), terminal)
        counts = {
            "success_definition": "End-to-end observed workflow completion, including local/host failures; not isolated provider uptime",
            "distinct_model_hashes": len(
                {r.get("model_sha256") for r in good if r.get("model_sha256")}
            ),
            "distinct_selected_rounds": len(
                {r.get("best_round") for r in good if r.get("best_round") is not None}
            ),
            "scheduled": len(items),
            "started": len(attempted),
            "completed": len(good),
            "failed": len(failed),
            "terminal_outcomes": terminal,
            "coverage_complete": coverage_complete,
            "unresolved": sum(r["status"] == "unresolved" for r in items),
            "success_rate": len(good) / terminal if terminal else None,
            "observed_completed_fraction_started": len(good) / len(attempted)
            if attempted
            else None,
            "success_ci_low": low,
            "success_ci_high": high,
            "reliability_evidence": "meets_configured_lower_bound"
            if coverage_complete
            and low is not None
            and low >= policy["minimum_success_lower_bound"]
            else "insufficient_evidence",
        }
        for metric in (
            "total_runtime_seconds",
            "receipt_wait_union_seconds",
            "non_receipt_wait_seconds",
            "fee_base_units",
            "rpc_request_mean_seconds",
            "best_round",
            "completed_rounds",
            "validation_accuracy",
            "validation_f1_macro",
            "validation_f1_weighted",
        ):
            stats = describe([r.get(metric) for r in good])
            cv = stats.get("cv")
            width = stats.get("relative_ci_halfwidth")
            stable = (
                coverage_complete
                and stats["n"] >= policy["minimum_n"]
                and cv is not None
                and Decimal(cv) <= Decimal(str(policy["maximum_cv"]))
                and width is not None
                and Decimal(width)
                <= Decimal(str(policy["maximum_relative_ci_halfwidth"]))
            )
            summaries.append(
                {
                    **dict(zip(keys, group)),
                    **counts,
                    "metric": metric,
                    "missing_completed_measurements": len(good) - stats["n"],
                    **stats,
                    "variation_assessment": "within_configured_thresholds"
                    if stable
                    else "insufficient_evidence_or_threshold_exceeded",
                    "population": "completed attempts only; reliability/coverage above include failures",
                    "extension_recommendation": "none"
                    if stable
                    else "consider predeclared manual extension; never automatic",
                }
            )
    return summaries


def paired(rows, max_start_gap_seconds=21600):
    grouped = defaultdict(list)
    for r in rows:
        grouped[
            (r["study_id"], r["network"], r["seed"], r["protocol_hash"], r["stage"])
        ].append(r)
    results = []
    for group, items in grouped.items():
        providers = sorted({r["rpc_profile"] for r in items})
        for a, b in itertools.combinations(providers, 2):
            ar = {r["block_id"]: r for r in items if r["rpc_profile"] == a}
            br = {r["block_id"]: r for r in items if r["rpc_profile"] == b}
            common = sorted(ar.keys() & br.keys())
            complete = [
                k
                for k in common
                if ar[k]["status"] == "completed" and br[k]["status"] == "completed"
            ]
            eligible = [
                k
                for k in complete
                if ar[k].get("started_epoch") is not None
                and br[k].get("started_epoch") is not None
                and abs(ar[k]["started_epoch"] - br[k]["started_epoch"])
                <= max_start_gap_seconds
            ]
            for metric in (
                "total_runtime_seconds",
                "receipt_wait_union_seconds",
                "fee_base_units",
            ):
                with localcontext() as context:
                    context.prec = 200
                    differences = [
                        Decimal(str(ar[k][metric])) - Decimal(str(br[k][metric]))
                        for k in eligible
                        if ar[k].get(metric) is not None
                        and br[k].get(metric) is not None
                    ]
                results.append(
                    {
                        "study_id": group[0],
                        "network": group[1],
                        "seed": group[2],
                        "protocol_hash": group[3],
                        "stage": group[4],
                        "provider_a": a,
                        "provider_b": b,
                        "metric": metric,
                        "difference": "A minus B, matched seed/repeat/time block; not simultaneous",
                        "excluded_complete_blocks_due_to_time_or_missing_timestamp": len(
                            complete
                        )
                        - len(eligible),
                        "excluded_blocks_due_to_incomplete_outcomes": len(common)
                        - len(complete),
                        "maximum_start_gap_seconds": max_start_gap_seconds,
                        **describe(differences),
                    }
                )
    return results


def report(root, output):
    output = Path(output)
    parts = lineage(root)
    policy = parts[-1][1]["analysis_policy"]
    if any(p[1]["analysis_policy"] != policy for p in parts):
        raise ValueError("Combined reports require identical frozen analysis policies")
    output.mkdir(parents=True, exist_ok=False)
    request_columns = "campaign_id study_id protocol_hash stage attempt_id network rpc_profile provider endpoint_id access_tier endpoint_version seed repeat block_id session round workflow_phase request_id method observed_utc end_epoch elapsed_seconds attempt request_bytes response_bytes http_status rpc_error_code success retried error_type retry_delay_seconds incomplete_record response_size_definition chain_context".split()
    with (output / "requests.csv").open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(
            handle, fieldnames=request_columns, extrasaction="ignore"
        )
        writer.writeheader()
        rows, rpcs, txs, phases, rounds, hosts = observations(root, writer.writerow)
    summaries = summarize(rows, policy)
    pairs = paired(rows, policy.get("maximum_pair_start_gap_seconds", 21600))
    fragment_summaries = []
    fragment_pairs = []
    for campaign_id in sorted({r["campaign_id"] for r in rows}):
        fragment = [r for r in rows if r["campaign_id"] == campaign_id]
        fragment_summaries.extend(
            {**r, "campaign_id": campaign_id} for r in summarize(fragment, policy)
        )
        fragment_pairs.extend(
            {**r, "campaign_id": campaign_id}
            for r in paired(
                fragment, policy.get("maximum_pair_start_gap_seconds", 21600)
            )
        )
    reference = defaultdict(list)
    for row in rows:
        if row["status"] == "completed":
            reference[
                (
                    row["study_id"],
                    row["network"],
                    row["rpc_profile"],
                    row["seed"],
                    row["protocol_hash"],
                )
            ].append(row)
    diagnostics = []
    for row in rows:
        group = reference[
            (
                row["study_id"],
                row["network"],
                row["rpc_profile"],
                row["seed"],
                row["protocol_hash"],
            )
        ]
        baseline = describe([r["total_runtime_seconds"] for r in group])["median"]
        wait_baseline = describe([r["receipt_wait_union_seconds"] for r in group])[
            "median"
        ]
        delta = (
            float(row["total_runtime_seconds"]) - float(baseline)
            if row["total_runtime_seconds"] is not None and baseline is not None
            else None
        )
        wait_delta = (
            float(row["receipt_wait_union_seconds"]) - float(wait_baseline)
            if row["receipt_wait_union_seconds"] is not None
            and wait_baseline is not None
            else None
        )
        association = "Insufficient measured evidence to assign a cause. Inspect method, phase, host and chain records."
        if (
            delta is not None
            and delta > 0
            and wait_delta is not None
            and wait_delta > 0
        ):
            association = "Longer runtime coincided with additional receipt waiting relative to this same-seed/provider median; this is a timing association, not proof of provider or consensus causation."
        if row.get("rpc_backoff_seconds"):
            association += " Provider request failures triggered measured retry backoff; overlapping backoff cannot be added directly to wall time."
        diagnostics.append(
            {
                **{
                    k: row[k]
                    for k in (
                        "campaign_id",
                        "attempt_id",
                        "rpc_profile",
                        "seed",
                        "repeat",
                        "status",
                    )
                },
                "observed": f"RPC errors={row['rpc_errors']}; backoff seconds={row['rpc_backoff_seconds']}; receipt-wait union={row['receipt_wait_union_seconds']}; host gap={row['host_gap_observed']}",
                "runtime_delta_from_same_seed_provider_median_seconds": delta,
                "receipt_wait_delta_from_same_seed_provider_median_seconds": wait_delta,
                "supported_association": association,
                **{k: v for k, v in row.items() if k.startswith("failure_")},
                "unknown": "Remote queueing, routing/backends, one-way latency, precise inclusion-to-observation lag and provider internal load are not directly observable",
            }
        )
    operations = defaultdict(list)
    op_keys = (
        "campaign_id",
        "attempt_id",
        "network",
        "rpc_profile",
        "seed",
        "repeat",
        "round",
        "operation",
    )
    for tx in txs:
        operations[tuple(tx.get(k) for k in op_keys)].append(tx)
    operation_rows = []
    for key, items in operations.items():
        fees = [
            int(i["total_fee_base_units"])
            for i in items
            if i.get("total_fee_base_units") is not None
        ]
        operation_rows.append(
            {
                **dict(zip(op_keys, key)),
                "transactions": len(items),
                "successes": sum(i["status"] == "success" for i in items),
                "fee_base_units": str(sum(fees)) if len(fees) == len(items) else None,
                "observed_fee_subtotal_base_units": str(sum(fees)) if fees else None,
            }
        )
    recovery_transactions = []
    method_rows = []
    for row in rows:
        for method, metrics in row["rpc_methods"].items():
            method_rows.append(
                {
                    **{
                        k: row[k]
                        for k in (
                            "campaign_id",
                            "study_id",
                            "network",
                            "rpc_profile",
                            "seed",
                            "repeat",
                            "attempt_id",
                            "protocol_hash",
                            "stage",
                            "status",
                        )
                    },
                    "method": method,
                    **metrics,
                }
            )
    method_groups = defaultdict(list)
    for row in method_rows:
        if row["status"] == "completed":
            method_groups[
                (
                    row["study_id"],
                    row["network"],
                    row["rpc_profile"],
                    row["seed"],
                    row["protocol_hash"],
                    row["method"],
                )
            ].append(row)
    method_stability = [
        {
            **dict(
                zip(
                    (
                        "study_id",
                        "network",
                        "rpc_profile",
                        "seed",
                        "protocol_hash",
                        "method",
                    ),
                    key,
                )
            ),
            "unit": "one attempt mean per observation, not individual requests",
            **describe([r["mean_seconds"] for r in items]),
        }
        for key, items in method_groups.items()
    ]
    for folder, _ in parts:
        for marker in folder.glob("n*/started.json"):
            info = read(marker)
            if info.get("phase") != "recovery":
                continue
            recovery_transactions.extend(
                {**info, **read(f)}
                for f in (marker.parent / "transactions").glob("0x*.json")
            )
    phase_groups = defaultdict(list)
    for span in phases:
        phase_groups[(span["campaign_id"], span["attempt_id"], span["kind"])].append(
            span
        )
    phase_summary = [
        {
            "campaign_id": key[0],
            "attempt_id": key[1],
            "kind": key[2],
            "calls": len(items),
            "inclusive_elapsed_sum_seconds": sum(
                s["end_epoch"] - s["start_epoch"] for s in items
            ),
            "union_seconds": union_seconds(
                [(s["start_epoch"], s["end_epoch"]) for s in items]
            ),
            "definition": "Union within one kind; different kinds remain overlapping and must not be added",
        }
        for key, items in phase_groups.items()
    ]
    partial_rows = []
    for folder, plan in parts:
        for job in plan["jobs"]:
            path = folder / job["attempt_id"] / "j/model/partial_rounds.json"
            if path.exists():
                partial_rows.extend(
                    {
                        "campaign_id": plan["campaign_id"],
                        "attempt_id": job["attempt_id"],
                        "network": job["network"],
                        "rpc_profile": job["rpc_profile"],
                        "seed": job["seed"],
                        "repeat": job["repeat"],
                        **record,
                    }
                    for record in read(path)
                )
    for name, items in (
        ("attempts", rows),
        ("operations", operation_rows),
        ("transactions", txs),
        (
            "finality",
            [
                {
                    k: tx.get(k)
                    for k in (
                        "campaign_id",
                        "attempt_id",
                        "network",
                        "rpc_profile",
                        "seed",
                        "repeat",
                        "transaction_hash",
                        "status",
                        "finality_policy",
                        "finality_status",
                        "finality_unavailable_reason",
                        "finality_window_seconds",
                        "finality_check_started_epoch",
                        "finality_check_ended_epoch",
                        "receipt_observed_epoch",
                        "confirmation_observed_epoch",
                        "finality_observed_epoch",
                        "submission_to_finality_upper_bound_seconds",
                    )
                }
                for tx in txs
            ],
        ),
        ("partial_rounds", partial_rows),
        (
            "failure_followups",
            [
                dict(
                    campaign_id=plan["campaign_id"],
                    attempt_id=job["attempt_id"],
                    **record,
                )
                for folder, plan in parts
                for job in plan["jobs"]
                for record in jsonlines(
                    folder / job["attempt_id"] / "j/failure_followups.jsonl"
                )
            ],
        ),
        ("phases", phases),
        ("rounds", rounds),
        ("host", hosts),
        ("same_seed", summaries),
        ("paired_rpc", pairs),
        ("diagnostics", diagnostics),
        (
            "failures",
            [
                r
                for r in rows
                if r.get("recorded_failure_type") or r["status"] == "failed_reconciled"
            ],
        ),
        ("recovery_transactions", recovery_transactions),
        ("rpc_methods", method_rows),
        ("rpc_method_stability", method_stability),
        ("phase_summary", phase_summary),
    ):
        csv_export(output / (name + ".csv"), items)
    write(
        output / "dashboard_data.json",
        {
            "attempts": rows,
            "summaries": summaries,
            "fragment_summaries": fragment_summaries,
            "paired": pairs,
            "fragment_pairs": fragment_pairs,
            "recovery": recovery_transactions,
            "rpc_methods": method_rows,
            "phase_summary": phase_summary,
            "timeline": [
                {
                    k: r.get(k)
                    for k in (
                        "campaign_id",
                        "attempt_id",
                        "round",
                        "total_round_seconds",
                        "fit_and_central_validation_seconds",
                        "coalition_evaluation_and_chain_close_seconds",
                    )
                }
                for r in rounds
            ],
            "diagnostics": diagnostics,
            "partial_rounds": partial_rows,
            "policy": policy,
            "campaigns": [p[1]["campaign_id"] for p in parts],
        },
    )
    from src.dashboard import build

    build(output)
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    for network in sorted({r["network"] for r in rows}):
        selected = [r for r in rows if r["network"] == network]
        fig, axes = plt.subplots(1, 3, figsize=(15, 5))
        for ax, metric in zip(
            axes,
            ("total_runtime_seconds", "receipt_wait_union_seconds", "fee_base_units"),
        ):
            for index, provider in enumerate(
                sorted({r["rpc_profile"] for r in selected})
            ):
                values = [
                    float(r[metric])
                    for r in selected
                    if r["rpc_profile"] == provider and r.get(metric) is not None
                ]
                ax.scatter(
                    [index + (i % 5 - 2) * 0.025 for i in range(len(values))],
                    values,
                    alpha=0.6,
                    label=provider,
                )
            ax.set_title(metric)
            ax.set_xticks([])
            ax.legend(fontsize=7)
        fig.suptitle(
            network + ": individual observations; seeds separated in CSV/dashboard"
        )
        fig.tight_layout()
        fig.savefig(output / (network + ".png"))
        plt.close(fig)
        for seed in sorted({r["seed"] for r in selected}):
            cells = [
                r for r in summaries if r["network"] == network and r["seed"] == seed
            ]
            if not any(r["n"] for r in cells):
                continue
            fig, axes = plt.subplots(1, 3, figsize=(15, 5))
            for ax, metric in zip(
                axes,
                (
                    "total_runtime_seconds",
                    "receipt_wait_union_seconds",
                    "fee_base_units",
                ),
            ):
                measured = [
                    r for r in cells if r["metric"] == metric and r["mean"] is not None
                ]
                for index, cell in enumerate(measured):
                    mean = float(cell["mean"])
                    ax.scatter(
                        [index] * cell["n"],
                        [
                            float(r[metric])
                            for r in selected
                            if r["seed"] == seed
                            and r["rpc_profile"] == cell["rpc_profile"]
                            and r["study_id"] == cell["study_id"]
                            and r["protocol_hash"] == cell["protocol_hash"]
                            and r["stage"] == cell["stage"]
                            and r["status"] == "completed"
                            and r.get(metric) is not None
                        ],
                        alpha=0.35,
                    )
                    if cell["ci_low"] is not None:
                        ax.errorbar(
                            index,
                            mean,
                            yerr=[
                                [max(0, mean - float(cell["ci_low"]))],
                                [max(0, float(cell["ci_high"]) - mean)],
                            ],
                            fmt="k_",
                            capsize=5,
                        )
                ax.set_xticks(
                    range(len(measured)),
                    [r["rpc_profile"] + " / " + r["study_id"] for r in measured],
                    rotation=25,
                    ha="right",
                )
                ax.set_title(metric + "; mean 95% interval")
            fig.suptitle(
                f"{network}, seed {seed}: completed observations only; failures separate"
            )
            fig.tight_layout()
            fig.savefig(output / f"{network}_seed{seed}.png")
            plt.close(fig)
        reliability = [
            r
            for r in summaries
            if r["network"] == network
            and r["metric"] == "total_runtime_seconds"
            and r["terminal_outcomes"]
        ]
        if reliability:
            fig, ax = plt.subplots(figsize=(max(9, len(reliability) * 0.8), 5))
            for i, cell in enumerate(reliability):
                value = cell["success_rate"]
                ax.errorbar(
                    i,
                    value,
                    yerr=[
                        [value - cell["success_ci_low"]],
                        [cell["success_ci_high"] - value],
                    ],
                    fmt="o",
                    capsize=4,
                )
            ax.set_xticks(
                range(len(reliability)),
                [
                    f"{r['rpc_profile']}\nseed {r['seed']}\nn={r['terminal_outcomes']}"
                    for r in reliability
                ],
                rotation=35,
                ha="right",
            )
            ax.set_ylim(0, 1.05)
            ax.set_title(
                network + ": terminal workflow completion and Wilson 95% intervals"
            )
            fig.tight_layout()
            fig.savefig(output / (network + "_reliability.png"))
            plt.close(fig)
    text = f"""# Repetition and RPC comparison

Scheduled observations: {len(rows)}. Completed: {sum(r["status"] == "completed" for r in rows)}.
This report includes only the explicitly selected campaigns and their lineages, never historical experiments.
Separate campaigns/protocol versions remain separate statistical groups. Unstarted jobs
from older partial plans remain visible and are not additional completed repetitions.
Smoke and pilot campaigns remain separate from main campaigns. No final-test data is read.

Use dashboard.html (self-contained, offline) and same_seed.csv for within-seed comparisons.
paired_rpc.csv reports matched completed pairs, A minus B, within seed/network/protocol.
Pairs require actual start times within the frozen maximum gap; excluded pairs are counted.
Wilson success intervals use terminal workflow outcomes, including known failures whose
chain reconciliation is unresolved. Unknown outcomes remain unknown; completed/started
is a separate conservative snapshot fraction. Unstarted attempts are not failures.
Failed runtimes are censored:
observed_attempt_seconds is a partial duration, not an imputed completion time.

Fees are integer base units, not comparable across currencies. Missing fees stay unavailable.
Observed fee subtotals exclude unknown fees. Recovery/deployment costs must be inspected in
the legacy full-tree comparison export as well; they are not successful repetition samples.
Provider subscriptions are not allocated or converted to fiat. Mirror index delay is not consensus time.
Finality coverage/reasons are exported in finality.csv and the dashboard. Finality timestamps
are post-run observation upper bounds, not exact consensus latency. Unsupported finalized
queries are cached within the attempt and not repeatedly polled. Receipt/confirmation and
finality statuses are separate. A missing observation is unavailable, never zero.
partial_rounds.csv preserves checkpoints from incomplete runs; round_status/phase distinguish
fully closed rounds from partial phases. Missing durations stay absent. Partial training
wall time is exported separately and is censored, not a successful run duration.
Failure explanations link saved phase/round evidence with sanitized errors. Initial state
explanations and append-only reconciliation followups remain available separately.

Total runtime covers controller preflight, training and post-run collection. Training wall
time is exported separately. Spans are inclusive, nested and possibly parallel. Receipt waits are unioned
and clipped to launcher training wall time. Non-receipt time includes RPC, communication,
orchestration and instrumentation overhead, not pure compute. CPU/memory samples are host
context, not proof of causation. RPC elapsed measurements exclude retry backoff; attempt
wall time includes it. Response sizes are reencoded JSON sizes, not network wire bytes.
Per-method RPC summaries avoid treating a different method mix as provider latency.
Request samples are not independent full-run repetitions. Transport timings include client
connection setup and are not pure server processing measurements.

Means/variance/fees use Decimal; charts and statistical quantiles use floating point.
Student-t mean intervals assume approximately normal observations. A deterministic percentile
bootstrap is used for observed skew with n>=10; intervals remain exploratory at small n.
No p95/p99 estimate is produced for these small run samples. Transactions/rounds are not
independent run repetitions. CV is unavailable near zero. Wilson 95% intervals describe
observed run reliability; ten zero-failure attempts cannot establish high reliability.

Practical criteria are frozen in campaign.json. “Within thresholds” is descriptive, not
a universal stability claim or a causal provider ranking. Reliability evidence is separate.
Recommended extensions require a new manual plan; sampling is never automatically stopped.
Time blocks are planned neighbouring runs, not simultaneous measurements. Endpoints may share
upstreams; tier, date, power, host state and chain conditions can confound comparisons.
The dashboard exposes per-seed observations; PNGs are descriptive overview plots only.

Detailed measured evidence is in requests.csv, transactions.csv, phases.csv, rounds.csv,
host.csv and diagnostics.csv. Unknown causes must remain unknown.
"""
    (output / "report.md").write_text(text, encoding="utf-8")
    print(f"Saved artifact-only report: {output}")
