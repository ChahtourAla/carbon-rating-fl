"""Post-run finality observation with explicit unavailable reasons; no inferred latency."""

import time
from datetime import datetime, timezone

from src.networks import integer
from src.v7_bundle import read


def observe(gateway):
    paths = list(gateway.directory.glob("0x*.json"))
    window = gateway.config["finality_observation_timeout_seconds"]
    start = time.time()
    deadline = time.monotonic() + window
    pending = []
    for path in paths:
        event = read(path)
        event.update(
            finality_policy="post_run_finalized_tag_upper_bound",
            finality_window_seconds=window,
            finality_check_started_epoch=start,
        )
        if event.get("finality_observed_epoch"):
            event["finality_status"] = "observed_upper_bound"
        elif not event.get("receipt"):
            event.update(
                finality_status="unavailable",
                finality_unavailable_reason="receipt_unavailable",
            )
        else:
            pending.append(path)
        gateway.save(path, event)
    capability_path = gateway.directory / "finality_capability.json"
    cached = read(capability_path) if capability_path.exists() else {}
    reason = "observation_window_elapsed"
    if cached.get("status") == "unsupported":
        reason = "finalized_query_unsupported"
    else:
        while pending and time.monotonic() < deadline:
            try:
                result = gateway.upstream("eth_getBlockByNumber", ["finalized", False])
                if result.get("error"):
                    code = result["error"].get("code")
                    reason = (
                        "finalized_query_unsupported"
                        if code in {-32601, -32602}
                        else "finalized_query_error"
                    )
                    gateway.save(
                        capability_path,
                        {
                            "status": "unsupported"
                            if code in {-32601, -32602}
                            else "error",
                            "rpc_error_code": code,
                            "observed_epoch": time.time(),
                            "method": "eth_getBlockByNumber",
                            "block_tag": "finalized",
                        },
                    )
                    break
                block = result.get("result")
                if not isinstance(block, dict) or block.get("number") is None:
                    reason = "finalized_block_unavailable"
                    break
                gateway.save(
                    capability_path,
                    {
                        "status": "responding",
                        "observed_epoch": time.time(),
                        "block_tag": "finalized",
                    },
                )
                for path in list(pending):
                    event = read(path)
                    receipt = event["receipt"]
                    event["last_finalized_height_observed"] = integer(block["number"])
                    event["last_finalized_query_epoch"] = time.time()
                    if integer(block["number"]) >= integer(receipt["blockNumber"]):
                        canonical = gateway.upstream(
                            "eth_getBlockByNumber", [receipt["blockNumber"], False]
                        ).get("result")
                        if canonical and canonical.get("hash") == receipt["blockHash"]:
                            observed = time.time()
                            event.update(
                                finality_status="observed_upper_bound",
                                finality_observed_epoch=observed,
                                finality_observed_utc=datetime.fromtimestamp(
                                    observed, timezone.utc
                                ).isoformat(),
                                finality_observation="post_run_finalized_tag_upper_bound",
                                submission_to_finality_upper_bound_seconds=observed
                                - event["submit_epoch"],
                            )
                            event.pop("finality_unavailable_reason", None)
                            pending.remove(path)
                        else:
                            event["finality_unavailable_reason"] = (
                                "canonical_block_not_verified"
                            )
                    gateway.save(path, event)
                if pending:
                    time.sleep(min(1, max(0, deadline - time.monotonic())))
            except (OSError, ValueError, RuntimeError) as exc:
                reason = "finality_query_transport_or_decode_error"
                gateway.save(
                    capability_path,
                    {
                        "status": "error",
                        "error_type": type(exc).__name__,
                        "observed_epoch": time.time(),
                    },
                )
                break
    for path in pending:
        event = read(path)
        event.update(
            finality_status="unavailable",
            finality_unavailable_reason=event.get(
                "finality_unavailable_reason", reason
            ),
            finality_check_ended_epoch=time.time(),
        )
        gateway.save(path, event)
    gateway.save(
        gateway.directory / "finality_summary.json",
        {
            "policy": "post_run_finalized_tag_upper_bound",
            "window_seconds": window,
            "started_epoch": start,
            "ended_epoch": time.time(),
            "transactions": len(paths),
            "observed": sum(
                read(p).get("finality_observed_epoch") is not None for p in paths
            ),
            "limitations": "Post-run observation is an upper bound, not exact consensus time. Missing observations are unavailable, never zero.",
        },
    )
