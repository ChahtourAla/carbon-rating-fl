from __future__ import annotations

import unittest
from unittest.mock import MagicMock

from src.server import StableDecentralShapleyValueStrategy


class FakeSwarm:
    def distribute(self, trainer_scores):
        return "0x0"

    def next_round(
        self,
        round_id: int,
        n_trainers: int,
        model_score: float,
        total_contributions: float,
    ) -> str:
        return "0x0"


class ShapleyRoundGuardTests(unittest.TestCase):
    def test_configure_evaluate_skips_when_no_fresh_coalitions_exist(self) -> None:
        base_strategy = MagicMock()
        base_strategy.stopped_early = False
        strategy = StableDecentralShapleyValueStrategy(base_strategy, FakeSwarm())
        strategy.last_coalition_round = 27

        client_manager = MagicMock()
        result = strategy.configure_evaluate(28, MagicMock(), client_manager)

        self.assertEqual(result, [])
        client_manager.sample.assert_not_called()

    def test_configure_evaluate_skips_after_early_stop(self) -> None:
        base_strategy = MagicMock()
        base_strategy.stopped_early = True
        strategy = StableDecentralShapleyValueStrategy(base_strategy, FakeSwarm())
        strategy.last_coalition_round = 27

        client_manager = MagicMock()
        result = strategy.configure_evaluate(28, MagicMock(), client_manager)

        self.assertEqual(result, [])
        client_manager.sample.assert_not_called()

    def test_close_round_returns_safe_default_for_stale_round(self) -> None:
        swarm = MagicMock()
        swarm.distribute.return_value = "0x0"
        swarm.next_round.return_value = "0x0"

        base_strategy = MagicMock()
        base_strategy.stopped_early = False
        strategy = StableDecentralShapleyValueStrategy(base_strategy, swarm)
        strategy.last_coalition_round = 27

        loss, metrics = strategy.close_round(28)

        self.assertEqual(loss, 1.0)
        self.assertEqual(metrics, {})
        swarm.distribute.assert_not_called()
        swarm.next_round.assert_not_called()


if __name__ == "__main__":
    unittest.main()
