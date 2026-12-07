import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

from flwr.common.typing import Run
from flwr.proto.message_pb2 import PullObjectRequest
from flwr.server.superlink.fleet.message_handler.message_handler import pull_object
from flwr.server.superlink.linkstate.in_memory_linkstate import (
    InMemoryLinkState,
    RunRecord,
)
from flwr.server.superlink.linkstate.sqlite_linkstate import SqliteLinkState

from src.comparison import continuation_jobs
from src.flower_superlink import install_zero_traffic_fix
from src.v7_bundle import sha, write


class ZeroTrafficTests(unittest.TestCase):
    def setUp(self):
        for cls in (InMemoryLinkState, SqliteLinkState):
            self.addCleanup(setattr, cls, "store_traffic", cls.store_traffic)
        self.state = InMemoryLinkState(Mock(), Mock())
        self.state.run_ids[7] = RunRecord(Run.create_empty(7))

    def test_actual_handler_placeholder_then_content(self):
        store = Mock()
        store.get.return_value = b""
        request = PullObjectRequest(run_id=7, object_id="a" * 64)
        with patch(
            "flwr.server.superlink.fleet.message_handler.message_handler.check_abort",
            return_value=None,
        ):
            with self.assertRaisesRegex(ValueError, "Both bytes_sent"):
                pull_object(request, self.state, store)
            install_zero_traffic_fix()
            reply = pull_object(request, self.state, store)
            self.assertTrue(reply.object_found)
            self.assertFalse(reply.object_available)
            self.assertEqual(self.state.get_run(7).bytes_sent, 0)
            store.get.return_value = b"ready"
            reply = pull_object(request, self.state, store)
            self.assertTrue(reply.object_available)
            self.assertEqual(reply.object_content, b"ready")
            self.assertEqual(self.state.get_run(7).bytes_sent, 5)

    def test_negative_unknown_and_nonzero_accounting_still_checked(self):
        install_zero_traffic_fix()
        self.state.store_traffic(7, bytes_sent=10, bytes_recv=20)
        self.assertEqual(self.state.get_run(7).bytes_recv, 20)
        with self.assertRaises(ValueError):
            self.state.store_traffic(7, bytes_sent=-1, bytes_recv=0)
        with self.assertRaises(ValueError):
            self.state.store_traffic(8, bytes_sent=0, bytes_recv=0)
        current = InMemoryLinkState.store_traffic
        install_zero_traffic_fix()
        self.assertIs(InMemoryLinkState.store_traffic, current)

    def test_sqlite_zero_update_checks_existing_run(self):
        install_zero_traffic_fix()
        state = object.__new__(SqliteLinkState)
        state.get_run = Mock(return_value=Run.create_empty(7))
        self.assertIsNone(state.store_traffic(7, bytes_sent=0, bytes_recv=0))


class ContinuationTests(unittest.TestCase):
    def test_network_filter_leaves_unresolved_other_chain_untouched(self):
        with tempfile.TemporaryDirectory() as temporary:
            parent = Path(temporary) / "old"
            parent.mkdir()
            jobs = [
                {
                    "batch_id": "old",
                    "run_id": f"job{i}",
                    "network": network,
                    "seed": 2026,
                    "repeat": i,
                }
                for i, network in enumerate(
                    ("hedera-testnet", "arc-testnet", "base-sepolia")
                )
            ]
            write(
                parent / "plan.json",
                {
                    "jobs": jobs,
                    "inputs_lock_sha256": "i",
                    "networks_sha256": "n",
                    "dependency_lock_sha256": "d",
                    "execution": "native",
                    "smoke_rounds": 0,
                },
            )
            failed = parent / "job0"
            failed.mkdir()
            evidence = failed / "evidence.json"
            evidence.write_text('"uncertain"')
            before = sha(evidence)
            remaining, provenance = continuation_jobs(
                parent,
                Path(temporary) / "new",
                "i",
                "n",
                "d",
                "native",
                ["base-sepolia", "arc-testnet"],
            )
            self.assertEqual([job["run_id"] for job in remaining], ["job1", "job2"])
            self.assertEqual([job["repeat"] for job in remaining], [1, 2])
            self.assertEqual(provenance["deferred_parent_jobs"], [jobs[0]])
            self.assertEqual(sha(evidence), before)
            self.assertFalse((failed / "reconciled.json").exists())
            # Selecting the affected chain retains the reconciliation requirement.
            with self.assertRaisesRegex(ValueError, "reconcile"):
                continuation_jobs(
                    parent,
                    Path(temporary) / "new",
                    "i",
                    "n",
                    "d",
                    "native",
                    ["hedera-testnet"],
                )
            for invalid in ([], ["arc-testnet", "arc-testnet"], ["unknown"]):
                with self.assertRaisesRegex(ValueError, "filter"):
                    continuation_jobs(
                        parent,
                        Path(temporary) / "new",
                        "i",
                        "n",
                        "d",
                        "native",
                        invalid,
                    )

    def test_skips_verified_completed_but_retries_partial_with_fresh_batch_identity(
        self,
    ):
        with tempfile.TemporaryDirectory() as temporary:
            parent = Path(temporary) / "old"
            parent.mkdir()
            jobs = [
                {
                    "batch_id": "old",
                    "run_id": f"job{i}",
                    "seed": 42,
                    "network": "arc-testnet",
                    "repeat": i,
                }
                for i in range(3)
            ]
            write(
                parent / "plan.json",
                {
                    "jobs": jobs,
                    "inputs_lock_sha256": "i",
                    "networks_sha256": "n",
                    "dependency_lock_sha256": "d",
                    "execution": "native",
                    "smoke_rounds": 0,
                },
            )
            completed = parent / "job0"
            model = completed / "model/candidate_model.json"
            model.parent.mkdir(parents=True)
            model.write_text("frozen model")
            write(completed / "completed.json", jobs[0])
            write(
                model.parent / "frozen_configuration.json", {"model_sha256": sha(model)}
            )
            write(
                model.parent / "reproduction.json",
                {
                    "original_v7_probabilities_exact": True,
                    "original_v7_best_round_equal": True,
                },
            )
            (parent / "job1").mkdir()
            with self.assertRaisesRegex(ValueError, "reconcile"):
                continuation_jobs(
                    parent, Path(temporary) / "new", "i", "n", "d", "native"
                )
            write(parent / "job1/reconciled.json", {})
            remaining, provenance = continuation_jobs(
                parent, Path(temporary) / "new", "i", "n", "d", "native"
            )
            self.assertEqual([j["run_id"] for j in remaining], ["job1", "job2"])
            self.assertTrue(all(j["batch_id"] == "new" for j in remaining))
            self.assertEqual(provenance["parent_completed_jobs"], ["job0"])
            with self.assertRaisesRegex(ValueError, "unchanged"):
                continuation_jobs(
                    parent, Path(temporary) / "new", "changed", "n", "d", "native"
                )
            model.write_text("tampered")
            with self.assertRaises(ValueError):
                continuation_jobs(
                    parent, Path(temporary) / "new", "i", "n", "d", "native"
                )
