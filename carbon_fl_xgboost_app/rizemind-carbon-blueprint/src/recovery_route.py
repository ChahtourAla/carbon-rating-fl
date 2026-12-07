"""Explicit routing of one previously rate-rejected self-transfer. Never training failover."""

import time

from hexbytes import HexBytes
from web3 import Web3

from src.networks import integer
from src.providers import endpoint_fingerprint, resolve
from src.rpc_audit import Gateway, utc
from src.v7_bundle import read


def route_recovery(
    original_path,
    old_directory,
    original_config,
    context,
    alternate_profile,
    profile_config,
    network_config,
    submit=False,
):
    from src.nonce_recovery import prove_consumed, rpc

    original = read(original_path)
    if original_config["chain_id"] != 84532:
        raise ValueError(
            "Explicit alternate recovery routing is supported on Base Sepolia only"
        )
    records = list((old_directory / "transactions").glob("0x*.json"))
    if len(records) != 1:
        raise ValueError("Exactly one saved recovery self-transfer is required")
    previous_path = records[0]
    previous = read(previous_path)
    if (
        previous.get("chain_id") != 84532
        or previous.get("sender", "").lower() != original["sender"].lower()
        or previous.get("contract", "").lower() != original["sender"].lower()
        or previous.get("nonce") != original["nonce"]
        or integer(previous.get("value_base_units", "-1")) != 0
        or previous.get("calldata_bytes") != 0
        or previous.get("recovers_transaction_hash") != original["transaction_hash"]
        or previous.get("rpc_error_diagnostics", {}).get("http_status") != 429
        or previous.get("status")
        not in {"uncertain", "resolved_via_explicit_recovery_rpc"}
    ):
        raise ValueError(
            "Saved record is not the expected rate-rejected recovery self-transfer"
        )
    config = resolve(alternate_profile, profile_config, network_config)
    if config["chain_id"] != original_config["chain_id"]:
        raise ValueError("Alternate recovery chain differs from the original")
    if (
        config["provider_identity"]["profile_id"]
        == original_config["provider_identity"]["profile_id"]
    ):
        raise ValueError("Choose an explicitly different recovery provider")
    # Short sibling folder, one route binding per original hash. No provider change
    # can occur silently on a later invocation.
    directory = old_directory.with_name("nr" + original["transaction_hash"][2:14])
    route = {
        "original_profile": original_config["provider_identity"],
        "recovery_profile": config["provider_identity"],
        "endpoint_fingerprint": endpoint_fingerprint(config),
        "recovery_hash": previous["transaction_hash"],
        "training_provider_unchanged": True,
    }
    ctx = {
        **context,
        "rpc_profile": alternate_profile,
        "provider": config["provider_identity"]["provider"],
        "endpoint_id": config["provider_identity"]["endpoint_id"],
        "experiment_rpc_profile": context.get("rpc_profile"),
        "explicit_recovery_route": True,
    }
    gateway = Gateway(config, directory / "transactions", ctx)
    binding = directory / "route.json"
    if binding.exists() and read(binding) != route:
        raise ValueError(
            "Recovery route binding changed; refusing alternate submission"
        )
    gateway.save(binding, route)
    gateway.checked_chain()
    old_hash = original["transaction_hash"]
    recovery_hash = previous["transaction_hash"]
    if rpc(gateway, "eth_getTransactionReceipt", [old_hash]):
        raise RuntimeError("Original is mined; use normal reconciliation instead")
    receipt = rpc(gateway, "eth_getTransactionReceipt", [recovery_hash])
    known = rpc(gateway, "eth_getTransactionByHash", [recovery_hash])
    existing = list(gateway.directory.glob("0x*.json"))
    if len(existing) > 1 or (
        existing and existing[0].stem.lower() != recovery_hash.lower()
    ):
        raise ValueError("Unexpected recovery submission evidence")
    plan = {
        "network": "base-sepolia",
        "nonce": original["nonce"],
        "original_hash": old_hash,
        "recovery_hash": recovery_hash,
        "original_rpc_profile": context.get("rpc_profile"),
        "recovery_rpc_profile": alternate_profile,
        "submit": submit,
        "existing_route_submission": bool(existing),
        "operation": "identical_saved_zero_value_self_transfer",
        "fee_note": "Test ETH; actual L1 and gas fees collected after inclusion",
    }
    if not receipt and not known and not existing:
        if rpc(gateway, "eth_getTransactionByHash", [old_hash]):
            raise RuntimeError(
                "Original transaction is known; no automatic replacement"
            )
        counts = [
            integer(rpc(gateway, "eth_getTransactionCount", [original["sender"], tag]))
            for tag in ("latest", "pending")
        ]
        if any(n != original["nonce"] for n in counts):
            raise RuntimeError("Nonce changed; do not sign or replay")
        if rpc(gateway, "eth_getCode", [original["sender"], "latest"]) not in (
            "0x",
            "0x0",
        ):
            raise ValueError("Recovery requires an EOA sender without code")
        plan.update(
            gas_limit=previous["gas_limit"],
            gas_price_base_units=previous["signed_fee_parameters"]["gasPrice"],
        )
        if submit:
            from src.runtime_config import (
                build_server_account_bundle,
                load_runtime_toml_config,
            )

            _, account, _ = build_server_account_bundle(
                load_runtime_toml_config(), num_supernodes=3
            )
            if account.address.lower() != original["sender"].lower():
                raise ValueError("Configured signer is not original sender")
            signed = account.sign_transaction(
                {
                    "chainId": 84532,
                    "nonce": original["nonce"],
                    "to": Web3.to_checksum_address(original["sender"]),
                    "value": 0,
                    "gas": int(previous["gas_limit"]),
                    "gasPrice": int(previous["signed_fee_parameters"]["gasPrice"]),
                }
            )
            if (
                "0x" + Web3.keccak(HexBytes(signed.raw_transaction)).hex()
                != recovery_hash
            ):
                raise ValueError(
                    "Reconstructed self-transfer hash differs; refusing submission"
                )
            gateway.save(directory / "started.json", ctx)
            response = gateway.send(signed.raw_transaction)
            if response.get("result", "").lower() != recovery_hash.lower():
                raise RuntimeError(
                    "Recovery send uncertain; subsequent calls only observe this hash"
                )
    if not submit:
        return {
            **plan,
            "receipt_observed": bool(receipt),
            "transaction_known": bool(known),
        }
    # An existing journal is never resent, even if the new route also rejects it.
    deadline = time.monotonic() + config["receipt_timeout_seconds"]
    while not gateway.request("eth_getTransactionReceipt", [recovery_hash]).get(
        "result"
    ):
        if time.monotonic() >= deadline:
            raise TimeoutError(
                "Recovery unresolved; observe existing hash, never sign a different one"
            )
        time.sleep(1)
    proof = prove_consumed(gateway, original, recovery_hash)
    gateway.reconcile()
    gateway.save(directory / "nonce_consumed.json", proof)
    original.setdefault("original_submission_status", original["status"])
    original.update(
        status="superseded",
        nonce_consumption_evidence=proof,
        fee_note="Original inclusion unobserved; original fees unavailable, not zero",
    )
    gateway.save(original_path, original)
    previous.update(
        status="resolved_via_explicit_recovery_rpc",
        nonce_consumption_evidence=proof,
        charged_fee_accounting_reference=str(
            directory / "transactions" / (recovery_hash + ".json")
        ),
        fee_note="Same transaction hash submitted via another service; not an additional on-chain charge",
    )
    gateway.save(previous_path, previous)
    gateway.save(
        directory / "completed.json",
        {**ctx, "recovery_hash": recovery_hash, "completed_utc": utc()},
    )
    return {
        **plan,
        "resolved": True,
        "next_step": "Reconcile original attempt; preserve failures and use a fresh campaign",
    }
