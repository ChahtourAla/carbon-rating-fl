"""Bounded recovery for connection failures on explicitly read-only RPCs."""

from __future__ import annotations

import logging
import time

from requests.exceptions import ConnectionError, Timeout
from web3 import HTTPProvider, Web3

READ_METHODS = frozenset(
    {
        "eth_chainId",
        "eth_call",
        "eth_getBalance",
        "eth_getCode",
        "eth_getTransactionCount",
        "eth_getTransactionReceipt",
        "eth_getTransactionByHash",
        "eth_blockNumber",
        "eth_getBlockByNumber",
        "eth_getBlockByHash",
        "eth_estimateGas",
        "eth_gasPrice",
        "eth_maxPriorityFeePerGas",
        "eth_feeHistory",
        "net_version",
        "web3_clientVersion",
    }
)


class RecoveringReadProvider(HTTPProvider):
    def __init__(self, endpoint_uri=None, **kwargs):
        # Disable the library's implicit retry policy. Only the list above retries.
        kwargs["exception_retry_configuration"] = None
        request_kwargs = dict(kwargs.pop("request_kwargs", None) or {})
        request_kwargs.setdefault("timeout", 45)
        super().__init__(endpoint_uri, request_kwargs=request_kwargs, **kwargs)

    def make_request(self, method, params):
        attempts = 4 if method in READ_METHODS else 1
        for attempt in range(attempts):
            try:
                return super().make_request(method, params)
            except (ConnectionError, Timeout):
                if attempt + 1 == attempts:
                    raise
                logging.getLogger(__name__).warning(
                    "V7 read-only RPC connection interrupted (%s); recovery %s/%s",
                    method,
                    attempt + 1,
                    attempts - 1,
                )
                time.sleep(2**attempt)


def install_gateway_transport():
    # Rizemind Web3Config constructs Web3.HTTPProvider for both server and hooks.
    Web3.HTTPProvider = RecoveringReadProvider
