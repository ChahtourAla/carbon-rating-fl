import io
import json
import tempfile
import unittest
import urllib.error
from unittest.mock import MagicMock, patch

from src.networks import profile
from src.rpc_audit import Gateway
from src.v7_bundle import read


def http_error(code):
    return urllib.error.HTTPError(
        "https://example.invalid/secret", code, "error", {"Retry-After": "1"}, None
    )


class GatewayHTTPRecoveryTests(unittest.TestCase):
    def test_http_400_rpc_error_preserves_code_without_provider_secrets(self):
        body = json.dumps(
            {
                "error": {
                    "code": -32000,
                    "message": "insufficient funds: private-secret",
                    "data": "sensitive raw transaction",
                }
            }
        ).encode()
        error = urllib.error.HTTPError(
            "https://example.invalid/secret", 400, "bad request", {}, io.BytesIO(body)
        )
        with patch(
            "src.rpc_audit.urllib.request.urlopen", side_effect=error
        ) as request:
            result = self.gateway.upstream("eth_sendRawTransaction", ["raw secret"])
        self.assertEqual(request.call_count, 1)
        self.assertEqual(result["error"]["code"], -32000)
        self.assertEqual(result["error"]["data"]["http_status"], 400)
        event = read(next(self.gateway.directory.glob("rpc_error_*.json")))
        self.assertEqual(event["rpc_error_category"], "insufficient_funds")
        self.assertEqual(len(event["response_sha256"]), 64)
        for value in (json.dumps(result), json.dumps(event)):
            self.assertNotIn("secret", value)
            self.assertNotIn("sensitive", value)

    def test_html_400_is_still_uncertain_transport_failure(self):
        error = urllib.error.HTTPError(
            "https://example.invalid",
            400,
            "bad request",
            {},
            io.BytesIO(b"<html>secret</html>"),
        )
        with patch("src.rpc_audit.urllib.request.urlopen", side_effect=error):
            with self.assertRaises(urllib.error.HTTPError):
                self.gateway.upstream("eth_sendRawTransaction", [])
        event = read(next(self.gateway.directory.glob("rpc_error_*.json")))
        self.assertNotIn("rpc_error_code", event)
        self.assertNotIn("secret", json.dumps(event))

    def test_json_rpc_error_is_recorded_without_message_and_not_transport_retried(self):
        response = MagicMock()
        response.__enter__.return_value.read.return_value = (
            b'{"error":{"code":-32005,"message":"private details"}}'
        )
        with patch(
            "src.rpc_audit.urllib.request.urlopen", return_value=response
        ) as request:
            result = self.gateway.upstream("eth_call", [])
        self.assertEqual(result["error"]["code"], -32005)
        self.assertEqual(request.call_count, 1)
        path = next(self.gateway.directory.glob("rpc_error_*.json"))
        self.assertEqual(read(path)["rpc_error_code"], -32005)
        self.assertNotIn("private details", path.read_text())

    def setUp(self):
        self.directory = tempfile.TemporaryDirectory()
        self.addCleanup(self.directory.cleanup)
        self.gateway = Gateway(
            profile("base-sepolia"), self.directory.name, {"network": "base-sepolia"}
        )

    def test_transient_read_retries_and_preserves_status_without_secrets(self):
        response = MagicMock()
        response.__enter__.return_value.read.return_value = b'{"result":"0x14a34"}'
        with (
            patch(
                "src.rpc_audit.urllib.request.urlopen",
                side_effect=[http_error(429), response],
            ) as request,
            patch("src.rpc_audit.time.sleep") as sleep,
        ):
            result = self.gateway.upstream("eth_chainId", [])
        self.assertEqual(result["result"], "0x14a34")
        self.assertEqual(request.call_count, 2)
        sleep.assert_called_once_with(1.0)
        files = list(self.gateway.directory.glob("rpc_error_*.json"))
        event = read(files[0])
        self.assertEqual(event["http_status"], 429)
        self.assertTrue(event["retried"])
        self.assertNotIn("secret", files[0].read_text())

    def test_send_and_unknown_methods_are_never_retried(self):
        for method in ("eth_sendRawTransaction", "unknown_method"):
            with (
                patch(
                    "src.rpc_audit.urllib.request.urlopen", side_effect=http_error(503)
                ) as request,
                patch("src.rpc_audit.time.sleep") as sleep,
            ):
                with self.assertRaises(urllib.error.HTTPError):
                    self.gateway.upstream(method, ["sensitive raw bytes"])
                self.assertEqual(request.call_count, 1)
                sleep.assert_not_called()
        for path in self.gateway.directory.glob("rpc_error_*.json"):
            self.assertNotIn("sensitive", path.read_text())
            self.assertFalse(read(path)["retried"])

    def test_permanent_http_error_fails_immediately(self):
        with patch(
            "src.rpc_audit.urllib.request.urlopen", side_effect=http_error(403)
        ) as request:
            with self.assertRaises(urllib.error.HTTPError):
                self.gateway.upstream("eth_call", [])
            self.assertEqual(request.call_count, 1)

    def test_read_failure_is_bounded_and_all_attempts_are_recorded(self):
        with (
            patch(
                "src.rpc_audit.urllib.request.urlopen", side_effect=http_error(502)
            ) as request,
            patch("src.rpc_audit.time.sleep") as sleep,
        ):
            with self.assertRaises(urllib.error.HTTPError):
                self.gateway.upstream("eth_call", [])
            self.assertEqual(request.call_count, 3)
            self.assertEqual(sleep.call_count, 2)
        events = [read(p) for p in self.gateway.directory.glob("rpc_error_*.json")]
        self.assertEqual(len(events), 3)
        self.assertEqual(sum(e["retried"] for e in events), 2)
