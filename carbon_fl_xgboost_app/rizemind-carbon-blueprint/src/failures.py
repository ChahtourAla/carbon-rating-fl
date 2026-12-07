"""Short evidence-based failure descriptions, without remote exception text."""

import json
import re
from collections import deque
from pathlib import Path


def explain(directory, state, requests=None, transactions=None):
    directory = Path(directory)
    all_errors = deque(maxlen=200)
    if requests is None:
        requests = deque(maxlen=20)
        path = directory / "transactions/rpc_requests.jsonl"
        if path.exists():
            with path.open(encoding="utf-8") as handle:
                for line in handle:
                    try:
                        item = json.loads(line)
                        requests.append(item)
                        if item.get("success") is False:
                            all_errors.append(item)
                    except ValueError:
                        pass
    else:
        all_errors.extend(r for r in requests if r.get("success") is False)
    if transactions is None:
        transactions = []
        for path in (directory / "transactions").glob("0x*.json"):
            try:
                transactions.append(json.loads(path.read_text(encoding="utf-8")))
            except (ValueError, OSError):
                pass
    errors = [r for r in list(requests)[-20:] if r.get("success") is False]
    partial_path = directory / "model/partial_progress.json"
    partial = (
        json.loads(partial_path.read_text(encoding="utf-8"))
        if partial_path.exists()
        else {}
    )
    missing_updates = False
    receipt_timeout = False
    log_timeout_hashes = set()
    log_path = directory / "flower.log"
    if log_path.exists():
        with log_path.open(encoding="utf-8", errors="replace") as handle:
            for line in handle:
                missing_updates |= (
                    "V7 requires exactly one successful update from each agency" in line
                )
                receipt_timeout |= "web3.exceptions.TimeExhausted:" in line
                if "web3.exceptions.TimeExhausted:" in line:
                    match = re.search(r"0x[0-9a-fA-F]{64}", line)
                    if match:
                        log_timeout_hashes.add(match[0].lower())
    if missing_updates and not errors and all_errors:
        errors = list(all_errors)
    if partial.get("status") == "failed":
        relevant = [r for r in all_errors if r.get("round") == partial.get("round")]
        if relevant:
            errors = relevant
    waits = []
    for path in (directory / "transactions").glob("span_*.json"):
        try:
            span = json.loads(path.read_text(encoding="utf-8"))
            if span.get("kind") == "receipt_wait" and span.get("error_type") in {
                "TimeExhausted",
                "TimeoutError",
            }:
                waits.append(span)
        except (ValueError, OSError):
            pass
    result = {
        "failure_category": "unknown",
        "failure_explanation": "The attempt stopped, but the saved evidence does not establish why.",
        "failure_evidence_level": "unknown or unmeasured",
        "failure_root_cause": "Not established; observed errors may be symptoms rather than the initiating cause.",
    }

    def observed(category, explanation):
        return {
            **result,
            "failure_category": category,
            "failure_explanation": explanation,
            "failure_evidence_level": "directly observed",
        }

    if (
        state.get("status") == "interrupted"
        or state.get("error_type") == "KeyboardInterrupt"
    ):
        return observed(
            "operator_interruption",
            "The controller recorded a keyboard interruption; the attempt did not finish.",
        )
    if any(t.get("status") == "reverted" for t in transactions):
        return observed(
            "transaction_reverted",
            "A transaction receipt records a revert. The contract-level reason is not established by this summary.",
        )
    if waits or receipt_timeout or partial.get("error_type") == "TimeExhausted":
        hashes = {
            w.get("transaction_hash") for w in waits if w.get("transaction_hash")
        } | log_timeout_hashes
        confirmed = any(
            t.get("transaction_hash") in hashes and t.get("receipt")
            for t in transactions
        )
        message = "Receipt waiting exceeded its configured timeout; the training workflow stopped."
        message += (
            " A receipt was subsequently observed; this does not convert the failed training into a success."
            if confirmed
            else " Transaction inclusion may still need reconciliation."
        )
        return observed("receipt_wait_timeout", message)
    if errors:
        latest = errors[-1]
        status = latest.get("http_status")
        if status in {401, 403}:
            return observed(
                "access_rejected",
                f"The RPC endpoint returned HTTP {status}: access was rejected. Required credentials or access policy need checking.",
            )
        if status == 429:
            return observed(
                "rate_limited",
                "The RPC endpoint returned HTTP 429: requests were rate limited. The exact quota or shared-load cause is unknown.",
            )
        if isinstance(status, int) and status >= 500:
            return observed(
                "rpc_service_error",
                f"The RPC request returned HTTP {status}: a server or gateway error was observed.",
            )
        if latest.get("error_type") == "TimeoutError":
            return observed(
                "rpc_timeout",
                "A recorded RPC request timed out. The provider, routing or local connection responsible cannot be distinguished.",
            )
        if latest.get("rpc_error_code") is not None:
            return observed(
                "rpc_error",
                "The endpoint returned a JSON-RPC error; inspect the sanitized request records for its code and operation.",
            )
        return observed(
            "rpc_transport_or_response_error",
            "An RPC connection or response-processing error was recorded. Its underlying cause is not established.",
        )
    if state.get("error_type") == "TimeoutError":
        return observed(
            "workflow_timeout",
            "The workflow raised a timeout. Saved evidence does not identify whether receipt, confirmation or another wait expired.",
        )
    if missing_updates or partial.get("phase") == "missing_agency_updates":
        return observed(
            "missing_agency_updates",
            "The round did not receive one successful update from each of the three agencies. The underlying client failure is not established by this summary.",
        )
    if state.get("status") == "started":
        return {
            **result,
            "failure_explanation": "The attempt has no recorded end. It may still be running or may have been interrupted; verify services before reconciliation.",
        }
    return result
