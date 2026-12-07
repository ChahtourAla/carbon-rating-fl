"""Isolated Anvil contract/transport smoke. No public RPCs, project wallets, or Flower services."""

import argparse
import json
import os
import socket
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from eth_account import Account

from src.providers import resolve
from src.rpc_audit import Gateway
from src.v7_bundle import read, write


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--anvil", required=True)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    output = Path(args.output).resolve()
    output.mkdir(parents=True, exist_ok=False)
    with socket.socket() as probe:
        probe.bind(("127.0.0.1", 0))
        port = probe.getsockname()[1]
    process = subprocess.Popen(
        [args.anvil, "--host", "127.0.0.1", "--port", str(port), "--silent"],
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
        creationflags=subprocess.CREATE_NO_WINDOW if os.name == "nt" else 0,
    )
    try:
        url = f"http://127.0.0.1:{port}"
        for _ in range(100):
            try:
                request = urllib.request.Request(
                    url,
                    b'{"jsonrpc":"2.0","id":1,"method":"eth_chainId","params":[]}',
                    {"Content-Type": "application/json"},
                )
                with urllib.request.urlopen(request, timeout=1) as response:
                    if json.load(response).get("result") == "0x7a69":
                        break
            except OSError:
                time.sleep(0.1)
        else:
            raise RuntimeError("Isolated Anvil failed to start")
        config = resolve("local")
        config["rpc_url"] = url
        gateway = Gateway(
            config,
            output / "transactions",
            {"phase": "local_validation", "rpc_profile": "local"},
        )
        Account.enable_unaudited_hdwallet_features()
        account = Account.from_mnemonic(
            "test test test test test test test test test test test junk"
        )

        def call(method, params):
            result = gateway.request(method, params)
            if "result" not in result:
                raise RuntimeError("Local RPC failed")
            return result["result"]

        gateway.checked_chain()
        price = int(call("eth_gasPrice", []), 16)
        hashes = []
        for nonce in (0, 1):
            tx = {
                "chainId": 31337,
                "nonce": nonce,
                "gas": 100000 if nonce == 0 else 21000,
                "gasPrice": price,
                "value": 0,
            }
            if nonce == 0:
                tx["data"] = "0x6001600c60003960016000f300"
            else:
                tx["to"] = account.address
            signed = account.sign_transaction(tx)
            txhash = gateway.send(signed.raw_transaction)["result"]
            # Duplicate request must return the same hash without another submission.
            assert gateway.send(signed.raw_transaction)["result"] == txhash
            receipt = call("eth_getTransactionReceipt", [txhash])
            assert receipt and int(receipt["status"], 16) == 1
            if nonce == 0:
                assert (
                    call("eth_getCode", [receipt["contractAddress"], "latest"])
                    == "0x00"
                )
            hashes.append(txhash)
        assert (
            int(call("eth_getTransactionCount", [account.address, "latest"]), 16) == 2
        )
        events = [read(p) for p in (output / "transactions").glob("0x*.json")]
        assert len(events) == 2 and all(
            e["status"] == "success" and e["total_fee_base_units"] is not None
            for e in events
        )
        result = {
            "validation": "isolated local Anvil contract deployment and self-transfer via audited provider",
            "transactions": 2,
            "duplicate_broadcasts": 0,
            "chain_id": 31337,
            "passed": True,
            "limitations": "Not a distributed Flower/Rizemind training end-to-end or public RPC validation",
        }
        write(output / "result.json", result)
        print(json.dumps(result, indent=2))
    finally:
        process.terminate()
        process.wait(timeout=10)


if __name__ == "__main__":
    main()
