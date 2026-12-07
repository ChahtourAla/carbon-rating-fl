"""Network profiles shared by deployment, runtime, reconciliation and reports."""

import os
from pathlib import Path

from src.v7_bundle import read

DEFAULT = (
    Path(os.environ.get("V7_RESOURCE_ROOT", Path(__file__).resolve().parents[1]))
    / "networks.json"
)


def profile(name, path=DEFAULT):
    config = read(path)
    result = dict(config["networks"][name])
    if result["fee_adapter"] not in {"evm", "op_stack", "hedera"}:
        raise ValueError("Unsupported fee adapter")
    result.update(
        name=name,
        receipt_timeout_seconds=config["receipt_timeout_seconds"],
        confirmation_depth=config["confirmation_depth"],
        finality_observation_timeout_seconds=config[
            "finality_observation_timeout_seconds"
        ],
    )
    result["rpc_url"] = os.environ.get(result["rpc_env"], result["rpc_url"])
    if result.get("mirror_env"):
        result["mirror_url"] = os.environ.get(
            result["mirror_env"], result["mirror_url"]
        )
    return result


def connect(config):
    from web3 import Web3

    w3 = Web3(
        Web3.HTTPProvider(
            config["rpc_url"],
            request_kwargs={
                "allow_redirects": False,
                "timeout": 30,
                "headers": {
                    "User-Agent": "carbon-v7-comparison/1.0",
                    **config.get("rpc_headers", {}),
                },
            },
            exception_retry_configuration=None,
        )
    )
    if int(w3.eth.chain_id) != config["chain_id"]:
        raise ValueError("Connected RPC chain ID differs from selected network")
    return w3


def integer(value):
    return (
        int(value, 16)
        if isinstance(value, str) and value.startswith("0x")
        else int(value)
    )


def receipt_fees(receipt, config):
    gas = integer(receipt["gasUsed"])
    price = receipt.get("effectiveGasPrice")
    execution = gas * integer(price) if price is not None else None
    extra = integer(receipt["l1Fee"]) if receipt.get("l1Fee") is not None else None
    operator = (
        integer(receipt["operatorFee"])
        if receipt.get("operatorFee") is not None
        else None
    )
    unknown_operator = operator is None and any(
        integer(receipt.get(key, 0)) != 0
        for key in ("operatorFeeScalar", "operatorFeeConstant")
    )
    complete = execution is not None and (
        config["fee_adapter"] != "op_stack" or extra is not None
    )
    complete = complete and not unknown_operator
    # HAPI node/network/service charges are not fully represented by EVM gas.
    # Only a matched consensus Mirror Node record can establish Hedera totals.
    if config["fee_adapter"] == "hedera":
        complete = False
    total = execution + (extra or 0) + (operator or 0) if complete else None
    return {
        "gas_used": gas,
        "effective_gas_price": integer(price) if price is not None else None,
        "execution_fee_base_units": str(execution) if execution is not None else None,
        "l1_fee_base_units": str(extra) if extra is not None else None,
        "operator_fee_base_units": str(operator) if operator is not None else None,
        "total_fee_base_units": str(total) if total is not None else None,
        "fee_complete": complete,
        "currency": config["currency"],
        "decimals": config["decimals"],
    }
