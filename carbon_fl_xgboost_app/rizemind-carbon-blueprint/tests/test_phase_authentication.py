"""Avoid remote authentication amplification without admitting stale proxies."""

import threading
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

from src.comparison import execution_paths, flower_environment
from src.server import FilteredAuthenticatedClientManager


class PhaseAuthenticationTests(unittest.TestCase):
    def setUp(self):
        self.clients = {str(i): SimpleNamespace(cid=str(i)) for i in range(3)}
        self.base = Mock()
        self.base.all.side_effect = lambda: self.clients.copy()

    def test_repeated_counts_and_sampling_use_one_challenge_per_proxy(self):
        with patch("src.server.CanTrainCriterion") as criterion:
            criterion.return_value.select.return_value = True
            manager = FilteredAuthenticatedClientManager(self.base, 2, Mock())
            self.assertEqual(manager.num_available(), 3)
            self.assertEqual(manager.num_available(), 3)
            self.assertEqual([c.cid for c in manager.sample(3)], ["0", "1", "2"])
            self.assertEqual(criterion.return_value.select.call_count, 3)

    def test_new_phase_and_reconnected_proxy_require_new_authentication(self):
        with patch("src.server.CanTrainCriterion") as criterion:
            criterion.return_value.select.return_value = True
            manager = FilteredAuthenticatedClientManager(self.base, 2, Mock())
            manager.num_available()
            self.clients["0"] = SimpleNamespace(cid="0")
            manager.num_available()
            self.assertEqual(criterion.return_value.select.call_count, 4)
            FilteredAuthenticatedClientManager(self.base, 2, Mock()).num_available()
            self.assertEqual(criterion.return_value.select.call_count, 7)

    def test_denials_errors_and_additional_criterion_fail_closed(self):
        def authenticate(client):
            if client.cid == "1":
                raise ValueError("invalid signature")
            return client.cid == "0"

        with patch("src.server.CanTrainCriterion") as criterion:
            criterion.return_value.select.side_effect = authenticate
            manager = FilteredAuthenticatedClientManager(self.base, 2, Mock())
            self.assertEqual(manager.num_available(), 1)
            with self.assertRaises(RuntimeError):
                manager.sample(3)
            reject = Mock()
            reject.select.return_value = False
            with self.assertRaises(RuntimeError):
                manager.sample(1, criterion=reject)
            self.assertEqual(criterion.return_value.select.call_count, 3)

    def test_cli_output_is_unbuffered(self):
        self.assertEqual(flower_environment()["PYTHONUNBUFFERED"], "1")

    def test_native_paths_and_gateway_are_host_paths(self):
        mount = Path.cwd() / "artifacts/comparison"
        output = mount / "batch/job"
        inputs = Path.cwd() / "artifacts/v7_inputs/seed_42"
        runtime = execution_paths("native", inputs, output, mount, 8765)
        self.assertEqual(runtime["v7-bundle-root"], str(inputs.resolve()))
        self.assertEqual(runtime["v7-output-root"], str(output.resolve()))
        self.assertEqual(runtime["v7-rpc-url"], "http://127.0.0.1:8765")

    def test_docker_paths_keep_explicit_mounts(self):
        mount = Path.cwd() / "artifacts/comparison"
        runtime = execution_paths(
            "docker", Path("seed_42"), mount / "batch/job", mount, 8765
        )
        self.assertEqual(runtime["v7-bundle-root"], "/app/v7-inputs/seed_42")
        self.assertEqual(runtime["v7-output-root"], "/app/comparison-output/batch/job")
        self.assertEqual(runtime["v7-rpc-url"], "http://host.docker.internal:8765")

    def test_three_challenges_run_concurrently(self):
        barrier = threading.Barrier(3, timeout=3)

        def authenticate(client):
            barrier.wait()
            return True

        with patch("src.server.CanTrainCriterion") as criterion:
            criterion.return_value.select.side_effect = authenticate
            manager = FilteredAuthenticatedClientManager(self.base, 2, Mock())
            self.assertEqual(manager.num_available(), 3)


if __name__ == "__main__":
    unittest.main()
