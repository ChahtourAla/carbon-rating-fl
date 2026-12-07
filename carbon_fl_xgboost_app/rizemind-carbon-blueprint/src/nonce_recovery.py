"""Explicit audited Hedera/Base Sepolia nonce retirement. Preview by default."""

import argparse
import json
import time
from pathlib import Path

from hexbytes import HexBytes
from web3 import Web3

from src.networks import DEFAULT, integer, profile
from src.rpc_audit import Gateway, utc
from src.v7_bundle import read


def rpc(gateway, method, params):
    response = gateway.upstream(method, params)
    if "result" not in response:
        raise RuntimeError(f"Recovery read failed: {method}; inspect RPC telemetry")
    return response["result"]


def prove_consumed(gateway, original, recovery_hash):
    """Require a canonical mined transaction from the same sender/nonce to itself."""
    response = gateway.request("eth_getTransactionReceipt", [recovery_hash])
    receipt = response.get("result")
    if not receipt:
        raise RuntimeError("Recovery receipt unavailable; do not submit again")
    tx = rpc(gateway, "eth_getTransactionByHash", [recovery_hash])
    sender = original["sender"].lower()
    if not tx or (
        tx["hash"].lower() != recovery_hash.lower()
        or tx["from"].lower() != sender
        or (tx.get("to") or "").lower() != sender
        or integer(tx["nonce"]) != original["nonce"]
        or integer(tx["value"]) != 0
        or tx.get("input", "0x") not in ("0x", "")
        or recovery_hash.lower() == original["transaction_hash"].lower()
    ):
        raise ValueError(
            "Recovery transaction does not prove the expected self-transfer"
        )
    if (
        integer(rpc(gateway, "eth_getTransactionCount", [original["sender"], "latest"]))
        <= original["nonce"]
    ):
        raise RuntimeError(
            "Confirmed nonce consumption not yet visible; rerun recovery without rebroadcast"
        )
    if rpc(gateway, "eth_getTransactionReceipt", [original["transaction_hash"]]):
        raise RuntimeError(
            "Original transaction has a receipt; use normal reconciliation"
        )
    return {
        "recovery_hash": recovery_hash,
        "sender": original["sender"],
        "nonce": original["nonce"],
        "receipt": receipt,
        "observed_utc": utc(),
        "reason": "same_sender_nonce_consumed_by_canonical_self_transfer",
    }


def recover(
    directory,
    network,
    txhash,
    network_config=DEFAULT,
    submit=False,
    retry_local_serialization=False,
    rpc_profile=None,
    profile_config=None,
    recovery_rpc_profile=None,
):
    directory = Path(directory).resolve()
    if len(txhash) != 66 or not txhash.startswith("0x"):
        raise ValueError("Expected a full transaction hash")
    int(txhash[2:], 16)
    txhash = txhash.lower()
    started = read(directory / "started.json")
    config = profile(network, network_config)
    if started.get("rpc_profile") and rpc_profile != started["rpc_profile"]:
        raise ValueError(
            "Campaign recovery requires the original --rpc-profile; no provider failover"
        )
    if rpc_profile:
        from src.providers import DEFAULT as PROVIDERS
        from src.providers import endpoint_fingerprint, resolve

        config = resolve(rpc_profile, profile_config or PROVIDERS, network_config)
        if config["name"] != network:
            raise ValueError("Recovery provider/network mismatch")
        bound = directory.parent.parent / ("bound_" + rpc_profile + ".json")
        if started.get("campaign_id") and (
            not bound.exists()
            or read(bound)["endpoint_fingerprint"] != endpoint_fingerprint(config)
        ):
            raise ValueError("Recovery endpoint differs from campaign binding")
    if (
        network not in {"hedera-testnet", "base-sepolia"}
        or config["chain_id"]
        != {"hedera-testnet": 296, "base-sepolia": 84532}.get(network)
        or started["network"] != network
    ):
        raise ValueError(
            "Recovery network/chain mismatch; only Hedera Testnet and Base Sepolia are supported"
        )
    original_path = directory / "transactions" / (txhash + ".json")
    original = read(original_path)
    if original["chain_id"] != config["chain_id"] or original["network"] != network:
        raise ValueError("Original journal network/chain mismatch")
    if original["status"] not in {"intent", "accepted", "uncertain", "superseded"}:
        raise ValueError(
            "Original submission is already resolved; use normal reconciliation"
        )
    # A sibling keeps receipt filenames below Windows MAX_PATH for long run IDs.
    recovery_dir = (
        (directory.parent.parent / ("n" + txhash[2:14]))
        if started.get("campaign_id")
        else directory.parent / ("nonce_" + txhash[2:18])
    )
    context = {
        **started,
        "phase": "recovery",
        "run_id": started["run_id"] + "_nonce_recovery",
        "recovers_transaction_hash": txhash,
    }
    if (recovery_dir / "started.json").exists() and read(
        recovery_dir / "started.json"
    ).get("recovers_transaction_hash") != txhash:
        raise ValueError("Recovery directory identity mismatch")
    if recovery_rpc_profile:
        if not rpc_profile:
            raise ValueError(
                "Explicit recovery routing requires the original --rpc-profile"
            )
        if retry_local_serialization:
            raise ValueError(
                "Alternate recovery routing cannot use local serialization retry"
            )
        from src.providers import DEFAULT as PROVIDERS
        from src.providers import endpoint_fingerprint, resolve

        if list((recovery_dir / "transactions").glob("0x*.json")):
            from src.recovery_route import route_recovery

            return route_recovery(
                original_path,
                recovery_dir,
                config,
                context,
                recovery_rpc_profile,
                profile_config or PROVIDERS,
                network_config,
                submit,
            )
        # No earlier retirement was submitted. Route the first one explicitly,
        # rather than requiring a predictably rejected send on the failed service.
        if (
            network != "base-sepolia"
            or original.get("rpc_error_diagnostics", {}).get("http_status") != 429
        ):
            raise ValueError(
                "Direct alternate recovery requires a saved Base HTTP 429 submission"
            )
        alternate = resolve(
            recovery_rpc_profile, profile_config or PROVIDERS, network_config
        )
        if alternate["chain_id"] != config["chain_id"] or alternate["name"] != network:
            raise ValueError("Alternate recovery chain differs from the original")
        if (
            alternate["provider_identity"]["profile_id"]
            == config["provider_identity"]["profile_id"]
        ):
            raise ValueError("Choose an explicitly different recovery provider")
        binding = {
            "original_profile": config["provider_identity"],
            "recovery_profile": alternate["provider_identity"],
            "endpoint_fingerprint": endpoint_fingerprint(alternate),
            "recovers_transaction_hash": txhash,
            "training_provider_unchanged": True,
        }
        recovery_dir = recovery_dir.with_name("nr" + txhash[2:14])
        route_path = recovery_dir / "route.json"
        if route_path.exists() and read(route_path) != binding:
            raise ValueError("Recovery route binding changed; refusing submission")
        context.update(
            experiment_rpc_profile=context.get("rpc_profile"),
            rpc_profile=recovery_rpc_profile,
            provider=alternate["provider_identity"]["provider"],
            endpoint_id=alternate["provider_identity"]["endpoint_id"],
            explicit_recovery_route=True,
        )
        config = alternate
        route_gateway = Gateway(config, recovery_dir / "transactions", context)
        route_gateway.save(route_path, binding)
    gateway = Gateway(config, recovery_dir / "transactions", context)
    gateway.checked_chain()
    if rpc(gateway, "eth_getTransactionReceipt", [txhash]):
        raise RuntimeError(
            "Original transaction was mined; run normal reconciliation instead"
        )
    latest = integer(
        rpc(gateway, "eth_getTransactionCount", [original["sender"], "latest"])
    )
    pending = integer(
        rpc(gateway, "eth_getTransactionCount", [original["sender"], "pending"])
    )
    existing = list(gateway.directory.glob("0x*.json"))
    if len(existing) > 1:
        raise ValueError("Unexpected multiple recovery submissions; inspect evidence")
    if retry_local_serialization and not existing:
        raise ValueError(
            "No saved recovery intent exists for an identical-payload retry"
        )
    plan = {
        "network": network,
        "sender": original["sender"],
        "nonce": original["nonce"],
        "original_hash": txhash,
        "latest_nonce": latest,
        "pending_nonce": pending,
        "operation": "zero_value_self_transfer",
        "existing_recovery": bool(existing),
        "submit": submit,
        "original_rpc_profile": rpc_profile,
        "recovery_rpc_profile": recovery_rpc_profile or rpc_profile,
    }
    if not existing:
        if latest != original["nonce"] or pending != original["nonce"]:
            raise RuntimeError(
                "Account nonce changed; refusing to sign a different nonce"
            )
        if rpc(gateway, "eth_getTransactionByHash", [txhash]):
            raise RuntimeError(
                "Original transaction is known/pending; do not replace automatically"
            )
        sender = original["sender"]
        if rpc(gateway, "eth_getCode", [sender, "latest"]) not in ("0x", "0x0"):
            raise ValueError(
                "Sender must be an ordinary account without executable code"
            )
        price = integer(rpc(gateway, "eth_gasPrice", []))
        if network == "base-sepolia":
            # A legacy replacement must beat BOTH original EIP-1559 fee caps.
            # Integer ceil at 125% avoids underpriced replacement if an unseen
            # original reaches a mempool. The preview exposes the proposed cap.
            prior = original.get("signed_fee_parameters", {})
            price = max(
                [
                    price,
                    *(
                        (integer(prior[k]) * 125 + 99) // 100
                        for k in ("gasPrice", "maxFeePerGas", "maxPriorityFeePerGas")
                        if prior.get(k) is not None
                    ),
                ]
            )
        gas = integer(
            rpc(
                gateway,
                "eth_estimateGas",
                [{"from": sender, "to": sender, "value": "0x0", "data": "0x"}],
            )
        )
        if gas <= 0 or price <= 0:
            raise ValueError("Invalid gas estimate or price")
        plan.update(
            gas_limit=gas,
            gas_price_base_units=str(price),
            gas_component_cap_base_units=str(gas * price),
            fee_note="Test HBAR; estimate excludes additional Hedera ledger fees"
            if network == "hedera-testnet"
            else "Test ETH; gas component cap excludes Base L1 data fees and other additional components",
        )
    if not submit:
        return plan
    if not existing:
        from src.runtime_config import (
            build_server_account_bundle,
            load_runtime_toml_config,
        )

        _, account, _ = build_server_account_bundle(
            load_runtime_toml_config(), num_supernodes=3
        )
        if account.address.lower() != original["sender"].lower():
            raise ValueError(
                "Configured aggregator is not the original transaction sender"
            )
        # Store provenance before signing/sending; Gateway fsyncs intent before RPC.
        gateway.save(recovery_dir / "started.json", context)
        signed = account.sign_transaction(
            {
                "chainId": config["chain_id"],
                "nonce": original["nonce"],
                "to": Web3.to_checksum_address(account.address),
                "value": 0,
                "gas": gas,
                "gasPrice": price,
            }
        )
        result = gateway.send(signed.raw_transaction)
        if not result.get("result"):
            raise RuntimeError(
                "Recovery send uncertain; inspect telemetry, never resubmit"
            )
        recovery_hash = result["result"]
    else:
        record = read(existing[0])
        if record.get("recovers_transaction_hash") != txhash:
            raise ValueError(
                "Recovery directory belongs to a different original transaction"
            )
        recovery_hash = record["transaction_hash"]
        if retry_local_serialization:
            if latest != original["nonce"] or pending != original["nonce"]:
                raise RuntimeError(
                    "Nonce changed; check existing receipts without the retry flag"
                )
            if (
                record.get("submission_error_type") != "TypeError"
                or record.get("status") != "uncertain"
            ):
                raise ValueError(
                    "Serialization retry requires the recorded local TypeError"
                )
            if rpc(gateway, "eth_getTransactionByHash", [recovery_hash]):
                raise RuntimeError("Recovery already known; rerun without retry flag")
            from src.runtime_config import (
                build_server_account_bundle,
                load_runtime_toml_config,
            )

            _, account, _ = build_server_account_bundle(
                load_runtime_toml_config(), num_supernodes=3
            )
            signed = account.sign_transaction(
                {
                    "chainId": config["chain_id"],
                    "nonce": original["nonce"],
                    "to": Web3.to_checksum_address(original["sender"]),
                    "value": 0,
                    "gas": int(record["gas_limit"]),
                    "gasPrice": int(record["signed_fee_parameters"]["gasPrice"]),
                }
            )
            if (
                "0x" + Web3.keccak(HexBytes(signed.raw_transaction)).hex()
                != recovery_hash
            ):
                raise ValueError(
                    "Reconstructed payload hash differs; refusing replacement"
                )
            result = gateway.send(
                signed.raw_transaction, retry_local_serialization=True
            )
            if not result.get("result"):
                raise RuntimeError(
                    "Identical recovery send unresolved; do not repeat retry"
                )
    # Repeated --submit calls after any journaled attempt only read the same hash.
    deadline = time.monotonic() + config["receipt_timeout_seconds"]
    while not gateway.request("eth_getTransactionReceipt", [recovery_hash]).get(
        "result"
    ):
        if time.monotonic() >= deadline:
            raise TimeoutError(
                "Recovery not yet mined; rerun this command to check, never sign again"
            )
        time.sleep(1)
    proof = prove_consumed(gateway, original, recovery_hash)
    gateway.reconcile()  # Capture network-specific fees and mirror evidence if available.
    gateway.save(recovery_dir / "nonce_consumed.json", proof)
    original.setdefault("original_submission_status", original["status"])
    original.update(
        status="superseded",
        nonce_consumption_evidence=proof,
        fee_note="Original inclusion not observed; its fee remains unavailable, not zero",
    )
    gateway.save(original_path, original)
    gateway.save(
        recovery_dir / "completed.json",
        {**context, "recovery_hash": recovery_hash, "completed_utc": utc()},
    )
    return {
        **plan,
        "resolved": True,
        "recovery_hash": recovery_hash,
        "next_step": "Run normal reconciliation; preserve the failed attempt and use a fresh campaign if software changed",
    }


def main():
    from src.runtime_config import load_runtime_env

    load_runtime_env()
    from dotenv import load_dotenv

    load_dotenv(Path(__file__).resolve().parents[1] / ".env.rpc", override=False)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", required=True)
    parser.add_argument(
        "--network", required=True, choices=["hedera-testnet", "base-sepolia"]
    )
    parser.add_argument("--transaction", required=True)
    parser.add_argument("--network-config", default=str(DEFAULT))
    parser.add_argument("--rpc-profile")
    parser.add_argument("--profile-config")
    parser.add_argument(
        "--recovery-rpc-profile",
        help="Explicit separate Base recovery route for a saved rate-rejected self-transfer; never training failover",
    )
    parser.add_argument(
        "--submit",
        action="store_true",
        help="Explicitly sign one zero-value self-transfer; costs the selected network's test token",
    )
    parser.add_argument(
        "--retry-local-serialization",
        action="store_true",
        help="Explicitly retry the identical signed recovery hash after the known pre-HTTP HexBytes TypeError",
    )
    args = parser.parse_args()
    if args.retry_local_serialization and not args.submit:
        parser.error("--retry-local-serialization requires --submit")
    print(
        json.dumps(
            recover(
                args.run,
                args.network,
                args.transaction,
                args.network_config,
                args.submit,
                args.retry_local_serialization,
                args.rpc_profile,
                args.profile_config,
                args.recovery_rpc_profile,
            ),
            indent=2,
        )
    )


if __name__ == "__main__":
    import sys

    from src.execution_lock import execution_lock

    try:
        with execution_lock():
            main()
    except Exception as exc:
        if "--rpc-profile" in sys.argv:
            print(
                "Pinned-provider recovery stopped: "
                + type(exc).__name__
                + "; inspect sanitized telemetry. No automatic resend."
            )
            raise SystemExit(1) from None
        raise
