from __future__ import annotations

import unittest
from unittest.mock import MagicMock, patch

from src.server import StableDecentralShapleyValueStrategy


class FakeSwarm:
    def distribute(self, trainer_scores):
        return "0x0"

    def current_round(self) -> int:
        return 1

    def next_round(
        self,
        round_id: int,
        n_trainers: int,
        model_score: float,
        total_contributions: float,
    ) -> str:
        return "0x0"


class ShapleyRoundGuardTests(unittest.TestCase):
    def test_evaluate_delegates_to_wrapped_strategy_for_central_validation(
        self,
    ) -> None:
        expected = (0.42, {"val_f1_macro": 0.73})
        base_strategy = MagicMock()
        base_strategy.evaluate.return_value = expected

        strategy = StableDecentralShapleyValueStrategy(base_strategy, FakeSwarm())
        parameters = MagicMock()

        result = strategy.evaluate(7, parameters)

        self.assertEqual(result, expected)
        base_strategy.evaluate.assert_called_once_with(7, parameters)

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

    def test_close_round_uses_swarm_round_when_flower_round_skips(self) -> None:
        swarm = MagicMock()
        swarm.current_round.return_value = 5
        swarm.distribute.return_value = "0x0"
        swarm.next_round.return_value = "0x1"

        base_strategy = MagicMock()
        base_strategy.stopped_early = False
        strategy = StableDecentralShapleyValueStrategy(base_strategy, swarm)
        strategy.last_coalition_round = 6
        strategy.last_swarm_round = 5
        strategy.get_coalitions = MagicMock(return_value=[])
        strategy.compute_contributions = MagicMock(return_value=[])
        strategy.evaluate_coalitions = MagicMock(
            return_value=(
                0.4,
                {
                    "accuracy": 0.6,
                    "f1_macro": 0.55,
                    "f1_weighted": 0.58,
                },
            )
        )
        strategy.select_aggregate = MagicMock(return_value=None)

        with patch(
            "src.server._safe_swarm_next_round", return_value="0x1"
        ) as mock_next_round:
            loss, metrics = strategy.close_round(6)

        self.assertEqual(loss, 0.4)
        self.assertEqual(metrics["f1_macro"], 0.55)
        mock_next_round.assert_called_once_with(
            swarm,
            round_id=5,
            n_trainers=0,
            model_score=0.0,
            total_contributions=0,
        )
        base_strategy.record_contribution_round.assert_called_once()
        self.assertEqual(
            base_strategy.record_contribution_round.call_args.kwargs["round_id"],
            6,
        )
        self.assertEqual(
            base_strategy.record_contribution_round.call_args.kwargs["swarm_round_id"],
            5,
        )


if __name__ == "__main__":
    unittest.main()
