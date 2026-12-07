"""Hedera consensus fee records, distinct from gas estimates and relay fees."""

import json
import re
import time
import urllib.request

WEIBARS_PER_TINYBAR = 10**10


def mirror_get(base, suffix):
    with urllib.request.urlopen(base.rstrip("/") + suffix, timeout=5) as response:
        return json.load(response)


def consensus_measurements(txhash, contract_result, transactions, observed_epoch):
    """Bind an Ethereum hash to exactly one parent consensus fee record."""
    timestamp = contract_result.get("timestamp", "")
    if (
        not re.fullmatch(r"0x[0-9a-fA-F]{64}", txhash)
        or contract_result.get("hash", "").lower() != txhash.lower()
        or not re.fullmatch(r"[0-9]+\.[0-9]{9}", timestamp)
    ):
        raise ValueError("Hedera contract result hash/timestamp mismatch")
    records = [
        record
        for record in transactions.get("transactions", [])
        if record.get("consensus_timestamp") == timestamp
        and record.get("name") == "ETHEREUMTRANSACTION"
        and record.get("nonce") == 0
        and record.get("parent_consensus_timestamp") is None
    ]
    if len(records) != 1 or transactions.get("links", {}).get("next"):
        raise ValueError(
            "Hedera parent transaction fee record is ambiguous or incomplete"
        )
    record = records[0]
    fee = record.get("charged_tx_fee")
    if type(fee) is not int or fee < 0:
        raise ValueError("Invalid Hedera charged fee")
    return {
        "hedera_transaction_id": record.get("transaction_id"),
        "hedera_consensus_timestamp": timestamp,
        "hedera_charged_fee_tinybars": str(fee),
        "total_fee_base_units": str(fee * WEIBARS_PER_TINYBAR),
        "fee_complete": True,
        "fee_source": "hedera_mirror_charged_tx_fee",
        "fee_scope": "consensus_parent_transaction_node_network_service_charges",
        "relay_provider_fee_base_units": None,
        "hedera_transfers": record.get("transfers"),
        "finality_observed_epoch": observed_epoch,
        "finality_observation": "hedera_mirror_consensus_upper_bound",
    }


def collect(config, txhash):
    result = mirror_get(config["mirror_url"], "/contracts/results/" + txhash)
    timestamp = result.get("timestamp", "")
    if not re.fullmatch(r"[0-9]+\.[0-9]{9}", timestamp):
        raise ValueError("Invalid mirror consensus timestamp")
    records = mirror_get(config["mirror_url"], "/transactions?timestamp=" + timestamp)
    measurements = consensus_measurements(txhash, result, records, time.time())
    return measurements, {"contract_result": result, "transactions": records}
