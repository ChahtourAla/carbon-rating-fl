import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

from src.failures import explain
from src.finality import observe
from src.partial_results import atomic_write, checkpoint
from src.providers import resolve
from src.rpc_audit import Gateway
from src.v7_bundle import read


class MainMeasurementTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)

    def gateway(self, window=1):
        config = resolve("local")
        config["finality_observation_timeout_seconds"] = window
        gateway = Gateway(config, self.root / "transactions", {})
        self.path = gateway.directory / ("0x" + "ab" * 32 + ".json")
        gateway.save(
            self.path,
            {
                "transaction_hash": "0x" + "ab" * 32,
                "status": "success",
                "submit_epoch": 1,
                "receipt": {"blockNumber": "0x1", "blockHash": "0x123"},
            },
        )
        return gateway

    def test_finality_unsupported_cached_without_inventing_zero_latency(self):
        g = self.gateway()
        g.upstream = MagicMock(
            return_value={"error": {"code": -32601, "message": "SECRET_URL"}}
        )
        observe(g)
        observe(g)
        g.upstream.assert_called_once()
        event = read(self.path)
        self.assertEqual(event["finality_status"], "unavailable")
        self.assertEqual(
            event["finality_unavailable_reason"], "finalized_query_unsupported"
        )
        self.assertNotIn("finality_observed_epoch", event)
        self.assertEqual(event["status"], "success")
        self.assertNotIn(
            "SECRET_URL", "".join(p.read_text() for p in g.directory.glob("*.json"))
        )

    def test_finality_window_expiry_explicit(self):
        g = self.gateway(window=0)
        g.upstream = MagicMock()
        observe(g)
        g.upstream.assert_not_called()
        self.assertEqual(
            read(self.path)["finality_unavailable_reason"], "observation_window_elapsed"
        )

    def test_finality_verified_upper_bound(self):
        g = self.gateway()
        g.upstream = MagicMock(
            side_effect=[{"result": {"number": "0x2"}}, {"result": {"hash": "0x123"}}]
        )
        observe(g)
        e = read(self.path)
        self.assertEqual(e["finality_status"], "observed_upper_bound")
        self.assertGreater(e["finality_observed_epoch"], 1)
        self.assertEqual(read(g.directory / "finality_summary.json")["observed"], 1)

    def test_partial_results_preserve_prior_complete_round_and_incomplete_round(self):
        strategy = SimpleNamespace(
            output_dir=self.root / "model", round_times=[], history=[], best_round=1
        )
        checkpoint(strategy, 1, "fit_dispatch")
        strategy.round_times.append({"round": 1, "total_round_seconds": 4})
        checkpoint(strategy, 1, "round_closed", "complete")
        checkpoint(strategy, 2, "fit_dispatch")
        checkpoint(strategy, 2, "missing_agency_updates", "failed", "ValueError")
        records = read(strategy.output_dir / "partial_rounds.json")
        self.assertEqual([r["status"] for r in records], ["complete", "failed"])
        self.assertEqual(
            read(strategy.output_dir / "partial_progress.json")["fully_closed_rounds"],
            1,
        )
        self.assertNotIn("total_round_seconds", records[1])
        self.assertFalse((strategy.output_dir / "training_complete.json").exists())

    def test_atomic_partial_retries_local_permission_failure(self):
        import os

        real = os.replace
        with patch(
            "src.partial_results.os.replace", side_effect=[PermissionError(), None]
        ) as replace:
            atomic_write(self.root / "progress.json", {"round": 1})
        self.assertEqual(replace.call_count, 2)
        # The mocked successful replace intentionally did not move the file.
        temp = next(self.root.glob(".p_*.tmp"))
        real(temp, self.root / "progress.json")
        self.assertEqual(read(self.root / "progress.json")["round"], 1)

    def test_failed_round_links_earlier_rate_limits_after_many_successful_reads(self):
        atomic_write(
            self.root / "model/partial_progress.json",
            {"round": 1, "status": "failed", "phase": "missing_agency_updates"},
        )
        requests = [{"round": 1, "success": False, "http_status": 429}] + [
            {"round": 1, "success": True}
        ] * 50
        result = explain(self.root, {"status": "failed"}, requests, [])
        self.assertEqual(result["failure_category"], "rate_limited")

    def test_timeout_and_later_receipt_explained_without_rewriting_failure(self):
        atomic_write(
            self.root / "transactions/span_a.json",
            {
                "kind": "receipt_wait",
                "error_type": "TimeExhausted",
                "transaction_hash": "0xabc",
            },
        )
        before = explain(self.root, {"status": "failed"}, [], [])
        after = explain(
            self.root,
            {"status": "failed"},
            [],
            [{"transaction_hash": "0xabc", "receipt": {"status": 1}}],
        )
        self.assertEqual(before["failure_category"], "receipt_wait_timeout")
        self.assertIn("subsequently observed", after["failure_explanation"])
        self.assertIn("does not convert", after["failure_explanation"])

    def test_saved_worker_timeout_hash_links_reconciliation_receipt(self):
        txhash = "0x" + "ab" * 32
        (self.root / "flower.log").write_text(
            "web3.exceptions.TimeExhausted: Transaction HexBytes('"
            + txhash
            + "') is not in the chain after 120 seconds",
            encoding="utf-8",
        )
        finding = explain(
            self.root,
            {"status": "failed"},
            [],
            [{"transaction_hash": txhash, "receipt": {"status": 1}}],
        )
        self.assertEqual(finding["failure_category"], "receipt_wait_timeout")
        self.assertIn("subsequently observed", finding["failure_explanation"])

    def test_gateway_retains_sanitized_failed_wait_evidence(self):
        g = self.gateway()
        g.request(
            "audit_span",
            [
                {
                    "kind": "receipt_wait",
                    "start_epoch": 1,
                    "end_epoch": 121,
                    "outcome": "failed",
                    "error_type": "TimeExhausted",
                    "timeout_seconds": 120,
                    "transaction_hash": "0x" + "ab" * 32,
                    "raw_transaction": "DO_NOT_SAVE",
                }
            ],
        )
        path = next(g.directory.glob("span_*.json"))
        e = read(path)
        self.assertEqual(e["error_type"], "TimeExhausted")
        self.assertEqual(e["timeout_seconds"], 120)
        self.assertNotIn("DO_NOT_SAVE", path.read_text())

    def test_main_selection_is_exactly_twelve_and_600_attempts(self):
        from src.campaign import schedule
        from src.providers import catalog, public_identity

        file = Path(__file__).resolve().parents[1] / "rpc_profiles.main12.json"
        profiles = {n: public_identity(n, file) for n in catalog(file)}
        self.assertEqual(len(profiles), 12)
        self.assertEqual(len(schedule(profiles)), 600)
        self.assertNotIn("base-sepolia-tatum", profiles)
        self.assertIn("base-sepolia-tenderly", profiles)
        self.assertIn("hedera-testnet-thirdweb", profiles)

    def test_real_wait_wrapper_serializes_failed_receipt_details(self):
        from hexbytes import HexBytes
        from web3.eth import Eth
        from web3.exceptions import TimeExhausted

        from src.rpc_audit import serve
        from src.runtime_config import install_wait_telemetry

        g = self.gateway()
        server = serve(g, 0, host="127.0.0.1")

        def original(self, transaction_hash, timeout=120):
            raise TimeExhausted("REMOTE_SECRET_MUST_NOT_BE_SAVED")

        try:
            with patch.object(Eth, "wait_for_transaction_receipt", original):
                install_wait_telemetry(f"http://127.0.0.1:{server.server_address[1]}")
                with self.assertRaises(TimeExhausted):
                    Eth.wait_for_transaction_receipt(
                        None, HexBytes("0x" + "ab" * 32), timeout=120
                    )
            path = next(g.directory.glob("span_*.json"))
            span = read(path)
            self.assertEqual(span["outcome"], "failed")
            self.assertEqual(span["error_type"], "TimeExhausted")
            self.assertEqual(span["transaction_hash"], "0x" + "ab" * 32)
            self.assertNotIn("REMOTE_SECRET", path.read_text())
        finally:
            server.shutdown()
            server.server_close()
