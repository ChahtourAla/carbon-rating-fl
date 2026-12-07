"""Offline pilot audit. Reads saved artifacts and human validation, never final test."""

import argparse
import json
import sys
from collections import Counter
from datetime import datetime, timezone
from decimal import Decimal
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import xgboost as xgb

from src.campaign import load_plan
from src.stability import csv_export, observations
from src.v7_bundle import Bundle, read, sha


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--campaign", required=True)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    root, plan = load_plan(args.campaign)
    output = Path(args.output)
    output.mkdir(parents=True, exist_ok=False)
    rows, requests, txs, phases, rounds, hosts = observations(root)
    app = Path(__file__).resolve().parents[1]
    lock = read(app / "artifacts/v7_inputs/input_lock.json")
    checks = []
    results = []
    methods = []
    for row in rows:
        job_id = row["attempt_id"]
        directory = root / job_id / "j"
        transactions = [t for t in txs if t["attempt_id"] == job_id]
        rpcs = [r for r in requests if r["attempt_id"] == job_id]
        spans = [s for s in phases if s["attempt_id"] == job_id]
        event_types = Counter(s["kind"] for s in spans)
        fees = [
            t
            for t in transactions
            if t.get("fee_complete") and t.get("total_fee_base_units") is not None
        ]
        component_matches = []
        for tx in fees:
            if tx.get("fee_source") == "hedera_mirror_charged_tx_fee":
                expected = int(tx["hedera_charged_fee_tinybars"]) * 10**10
            else:
                expected = int(tx["gas_used"]) * int(tx["effective_gas_price"]) + sum(
                    int(tx[k]) if tx.get(k) is not None else 0
                    for k in ("l1_fee_base_units", "operator_fee_base_units")
                )
            component_matches.append(expected == int(tx["total_fee_base_units"]))
        bad = [r for r in rpcs if not r.get("success")]
        record = {
            "rpc_profile": row["rpc_profile"],
            "network": row["network"],
            "attempt_id": job_id,
            "status": row["status"],
            "controller_minutes": (row["observed_attempt_seconds"] / 60)
            if row["observed_attempt_seconds"] is not None
            else None,
            "duration_censored": row["runtime_censored"],
            "training_minutes": row["training_execution_wall_seconds"] / 60
            if row["training_execution_wall_seconds"] is not None
            else None,
            "receipt_wait_union_seconds": row["receipt_wait_union_seconds"],
            "best_round": row["best_round"],
            "completed_rounds": row["completed_rounds"],
            "transactions": len(transactions),
            "receipts": sum(bool(t.get("receipt")) for t in transactions),
            "confirmed": sum(
                t.get("confirmation_observed_epoch") is not None for t in transactions
            ),
            "finality_observations": sum(
                t.get("finality_observed_epoch") is not None for t in transactions
            ),
            "fee_records": len(fees),
            "fee_components_match": all(component_matches) if fees else None,
            "known_fee_subtotal_base_units": str(
                sum(int(t["total_fee_base_units"]) for t in fees)
            )
            if fees
            else None,
            "currency": transactions[0].get("currency") if transactions else None,
            "known_fee_subtotal_tokens": str(
                Decimal(sum(int(t["total_fee_base_units"]) for t in fees))
                / Decimal(10 ** transactions[0]["decimals"])
            )
            if fees
            else None,
            "rpc_requests": len(rpcs),
            "rpc_errors": len(bad),
            "rpc_http_errors": dict(Counter(str(r.get("http_status")) for r in bad)),
            "rpc_retry_requests": sum(r.get("attempt", 1) > 1 for r in rpcs),
            "rpc_backoff_seconds": sum(r.get("retry_delay_seconds") or 0 for r in rpcs),
            "phase_counts": dict(event_types),
            "round_records": sum(r["attempt_id"] == job_id for r in rounds),
            "host_samples": row["host_samples"],
            "host_peak_memory_percent": row["host_memory_peak_percent"],
            "host_gap_observed": row["host_gap_observed"],
            "transaction_statuses": dict(Counter(t["status"] for t in transactions)),
            "transaction_operations": dict(
                Counter(t["operation"] for t in transactions)
            ),
            "transactions_without_operator_fee_field": sum(
                t.get("operator_fee_base_units") is None for t in transactions
            ),
        }
        for method in sorted({r["method"] for r in rpcs}):
            sample = [r for r in rpcs if r["method"] == method]
            methods.append(
                {
                    "rpc_profile": row["rpc_profile"],
                    "method": method,
                    "requests": len(sample),
                    "errors": sum(not r.get("success") for r in sample),
                    "mean_seconds": sum(r["elapsed_seconds"] for r in sample)
                    / len(sample),
                }
            )
        if row["status"] == "completed":
            bundle = Bundle(
                app / "artifacts/v7_inputs" / f"seed_{row['seed']}",
                lock[str(row["seed"])],
            )
            frozen = read(directory / "model/frozen_configuration.json")
            candidate = xgb.Booster()
            candidate.load_model(directory / "model/candidate_model.json")
            source = xgb.Booster()
            source.load_model(bundle.root / "source_model.json")
            validation = bundle.validation()
            selected = read(bundle.root / "source_selected.json")
            proof = {
                "rpc_profile": row["rpc_profile"],
                "probabilities_exact_recomputed": bool(
                    np.array_equal(
                        candidate.predict(validation), source.predict(validation)
                    )
                ),
                "candidate_hash_matches_frozen": sha(
                    directory / "model/candidate_model.json"
                )
                == frozen["model_sha256"],
                "model_hash_matches_v7": sha(directory / "model/candidate_model.json")
                == sha(bundle.root / "source_model.json"),
                "best_round_matches_v7": frozen["best_round"] == selected["best_round"],
                "input_manifest_matches_frozen": frozen["input_manifest_sha256"]
                == lock[str(row["seed"])],
                "final_test_evaluated": frozen["final_test_evaluated"],
                "validation_metrics": read(directory / "model/validation_metrics.json"),
                "model_sha256": frozen["model_sha256"],
            }
            checks.append(proof)
        results.append(record)
    summary = {
        "inspected_utc": datetime.now(timezone.utc).isoformat(),
        "campaign": plan["campaign_id"],
        "plan_sha256": sha(root / "campaign.json"),
        "outcomes": dict(Counter(r["status"] for r in rows)),
        "model_checks": checks,
        "attempts": results,
        "receipt_total": sum(r["receipts"] for r in results),
        "transaction_total": len(txs),
        "rpc_request_total": len(requests),
        "fee_records": sum(r["fee_records"] for r in results),
        "final_test_accessed_by_inspection": False,
    }
    (output / "audit.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    csv_export(output / "attempt_audit.csv", results)
    csv_export(output / "model_checks.csv", checks)
    csv_export(output / "rpc_methods.csv", methods)
    for r in results:
        print(
            r["rpc_profile"],
            r["status"],
            f"minutes={r['controller_minutes']:.2f}",
            f"fees={r['fee_records']}/{r['transactions']}",
            f"finality={r['finality_observations']}/{r['transactions']}",
            f"requests={r['rpc_requests']} errors={r['rpc_errors']}",
            r["known_fee_subtotal_tokens"],
            r["currency"],
        )
    print("Outcomes:", summary["outcomes"], "Model checks:", len(checks))
    print("Saved:", output)


if __name__ == "__main__":
    main()
