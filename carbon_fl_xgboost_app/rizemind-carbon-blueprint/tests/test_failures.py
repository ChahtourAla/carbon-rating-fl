import json
import tempfile
import unittest
from pathlib import Path

from src.failures import explain


class FailureTests(unittest.TestCase):
    def test_http_categories_and_secrets_are_not_copied(self):
        for status, category in [
            (401, "access_rejected"),
            (403, "access_rejected"),
            (429, "rate_limited"),
            (503, "rpc_service_error"),
        ]:
            with self.subTest(status=status):
                result = explain(
                    "unused",
                    {"status": "failed"},
                    [
                        {
                            "success": False,
                            "http_status": status,
                            "message": "SECRET_URL_TOKEN",
                        }
                    ],
                    [],
                )
                self.assertEqual(result["failure_category"], category)
                self.assertNotIn("SECRET_URL_TOKEN", json.dumps(result))
                self.assertIn("Not established", result["failure_root_cause"])

    def test_recent_success_does_not_imply_failure_from_old_error(self):
        requests = [{"success": False, "http_status": 401}] + [{"success": True}] * 20
        result = explain("unused", {"status": "failed"}, requests, [])
        self.assertEqual(result["failure_category"], "unknown")

    def test_interruption_revert_and_timeout(self):
        cases = [
            ({"status": "interrupted"}, [], "operator_interruption"),
            ({"status": "failed"}, [{"status": "reverted"}], "transaction_reverted"),
            ({"error_type": "TimeoutError"}, [], "workflow_timeout"),
        ]
        for state, txs, expected in cases:
            self.assertEqual(
                explain("unused", state, [], txs)["failure_category"], expected
            )

    def test_saved_jsonl_and_partial_line(self):
        with tempfile.TemporaryDirectory() as root:
            directory = Path(root) / "transactions"
            directory.mkdir()
            (directory / "rpc_requests.jsonl").write_text(
                '{"success":false,"http_status":429}\n{"partial":', encoding="utf-8"
            )
            self.assertEqual(
                explain(root, {"status": "failed"})["failure_category"], "rate_limited"
            )

    def test_running_is_not_assumed_failed(self):
        result = explain("unused", {"status": "started"}, [], [])
        self.assertIn("may still be running", result["failure_explanation"])
