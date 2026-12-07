"""Bounded, read-only checks of the supplied public candidate catalog. No wallet."""

import argparse
import json
import sys
import time
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.rpc_audit import decode_rpc_body


class NoRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        return None


def probe(item):
    results = []
    opener = urllib.request.build_opener(NoRedirect())
    calls = [
        ("eth_chainId", []),
        ("eth_blockNumber", []),
        ("eth_gasPrice", []),
        ("eth_getCode", ["0x0000000000000000000000000000000000000000", "latest"]),
        ("eth_getTransactionReceipt", ["0x" + "00" * 32]),
    ]
    for method, params in calls:
        start = time.perf_counter()
        row = {"method": method, "http_status": None}
        req = urllib.request.Request(
            item["url"],
            json.dumps(
                {"jsonrpc": "2.0", "id": 1, "method": method, "params": params}
            ).encode(),
            {
                "Content-Type": "application/json",
                "User-Agent": "carbon-v7-readonly-probe/1.0",
            },
        )
        try:
            with opener.open(req, timeout=8) as response:
                row["http_status"] = response.status
                body = response.read(1_000_000)
                body = decode_rpc_body(body, response.headers.get("Content-Encoding"))
                data = json.loads(body)
            if "error" in data:
                row.update(status="rpc_error", rpc_error_code=data["error"].get("code"))
            elif "result" not in data or data.get("id") != 1:
                row["status"] = "invalid_response"
            else:
                value = data["result"]
                if method in {"eth_chainId", "eth_blockNumber", "eth_gasPrice"}:
                    row["value"] = int(value, 16)
                row["status"] = "ok"
        except urllib.error.HTTPError as exc:
            row.update(status="http_error", http_status=exc.code)
        except Exception as exc:
            # Exception text can contain transport details. Only save its type.
            row.update(
                status="transport_or_decode_error", error_type=type(exc).__name__
            )
        row["duration_seconds"] = time.perf_counter() - start
        results.append(row)
        if method == "eth_chainId" and (
            row["status"] != "ok" or row.get("value") != item["chain_id"]
        ):
            break
        time.sleep(0.25)
    return {
        **item,
        "chain_id_matches": results[0].get("value") == item["chain_id"],
        "basic_reads_pass": len(results) == len(calls)
        and all(r["status"] == "ok" for r in results),
        "checks": results,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--catalog", default="public_rpc_candidates.json")
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    output = Path(args.output)
    if output.exists():
        raise SystemExit("Choose a fresh output path; previous evidence is preserved")
    candidates = json.loads(Path(args.catalog).read_text(encoding="utf-8"))[
        "candidates"
    ]
    with ThreadPoolExecutor(max_workers=4) as pool:
        rows = list(pool.map(probe, candidates))
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("x", encoding="utf-8") as handle:
        json.dump(
            {
                "checked_utc": datetime.now(timezone.utc).isoformat(),
                "scope": "Read-only HTTP probes, no wallet, no transactions, no retries. Not a speed ranking or full compatibility test.",
                "results": rows,
            },
            handle,
            indent=2,
        )
    for row in rows:
        print(
            row["id"],
            "PASS basic reads" if row["basic_reads_pass"] else "NOT PASSED",
            row["checks"][0]["status"],
        )
    print("Evidence:", output)


if __name__ == "__main__":
    main()
