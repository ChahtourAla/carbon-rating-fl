import unittest
from unittest.mock import patch

from requests.exceptions import ConnectionError
from web3 import HTTPProvider

from src.rpc_transport import RecoveringReadProvider


class ReadRecoveryTests(unittest.TestCase):
    def test_read_recovers_after_connection_interruption(self):
        provider = RecoveringReadProvider("http://127.0.0.1:8765")
        with (
            patch.object(
                HTTPProvider,
                "make_request",
                side_effect=[ConnectionError(), {"result": "0x7a69"}],
            ) as request,
            patch("src.rpc_transport.time.sleep"),
        ):
            self.assertEqual(
                provider.make_request("eth_chainId", []), {"result": "0x7a69"}
            )
        self.assertEqual(request.call_count, 2)

    def test_transaction_is_never_replayed_on_connection_error(self):
        provider = RecoveringReadProvider("http://127.0.0.1:8765")
        with patch.object(
            HTTPProvider, "make_request", side_effect=ConnectionError()
        ) as request:
            with self.assertRaises(ConnectionError):
                provider.make_request("eth_sendRawTransaction", ["0x00"])
        self.assertEqual(request.call_count, 1)

    def test_recovery_is_bounded(self):
        provider = RecoveringReadProvider("http://127.0.0.1:8765")
        with (
            patch.object(
                HTTPProvider, "make_request", side_effect=ConnectionError()
            ) as request,
            patch("src.rpc_transport.time.sleep"),
        ):
            with self.assertRaises(ConnectionError):
                provider.make_request("eth_call", [])
        self.assertEqual(request.call_count, 4)

    def test_rpc_error_response_is_not_retried(self):
        provider = RecoveringReadProvider("http://127.0.0.1:8765")
        response = {"error": {"code": -32000, "message": "reverted"}}
        with patch.object(
            HTTPProvider, "make_request", return_value=response
        ) as request:
            self.assertEqual(provider.make_request("eth_call", []), response)
        self.assertEqual(request.call_count, 1)
