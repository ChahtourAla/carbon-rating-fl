from __future__ import annotations

import unittest
from unittest.mock import MagicMock

from flwr.common import Parameters
from flwr.server.server_config import ServerConfig

from src.server import EarlyStoppingServer


class FakeStrategy:
    def __init__(self) -> None:
        self.stopped_early = False

    def evaluate(self, server_round: int, parameters: Parameters):
        return None


class FakeEarlyStoppingServer(EarlyStoppingServer):
    def __init__(self, strategy: FakeStrategy, config_ref: ServerConfig) -> None:
        super().__init__(
            client_manager=MagicMock(),
            strategy=strategy,
            config_ref=config_ref,
        )
        self.fit_round_calls: list[int] = []
        self.evaluate_round_calls: list[int] = []

    def _get_initial_parameters(self, server_round: int, timeout: float | None):
        return Parameters(tensors=[], tensor_type="numpy.ndarray")

    def fit_round(self, server_round: int, timeout: float | None):
        self.fit_round_calls.append(server_round)
        return None, {}, ([], [])

    def evaluate_round(self, server_round: int, timeout: float | None):
        self.evaluate_round_calls.append(server_round)
        if server_round == 2:
            self.strategy.stopped_early = True
        return None


class EarlyStoppingServerTests(unittest.TestCase):
    def test_server_stops_at_round_that_triggers_early_stop(self) -> None:
        strategy = FakeStrategy()
        config = ServerConfig(num_rounds=50)
        server = FakeEarlyStoppingServer(strategy=strategy, config_ref=config)

        _history, elapsed = server.fit(num_rounds=50, timeout=None)

        self.assertEqual(server.fit_round_calls, [1, 2])
        self.assertEqual(server.evaluate_round_calls, [1, 2])
        self.assertEqual(config.num_rounds, 2)
        self.assertGreaterEqual(elapsed, 0.0)


if __name__ == "__main__":
    unittest.main()
