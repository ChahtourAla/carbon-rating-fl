from __future__ import annotations

import unittest
from types import SimpleNamespace
from unittest.mock import MagicMock

from rizemind.authentication.eth_account_strategy import (
    CannotTrainException,
    EthAccountStrategy,
)


class FakeSwarm:
    def __init__(self, *, can_train: bool) -> None:
        self._can_train = can_train

    def get_eip712_domain(self):
        return SimpleNamespace(
            verifyingContract="0x0000000000000000000000000000000000000001"
        )

    def can_train(self, trainer: str, round_id: int) -> bool:
        return self._can_train


class AuthIntegrationTests(unittest.TestCase):
    def test_eth_account_strategy_rejects_unauthorized_client(self) -> None:
        base_strategy = MagicMock()
        base_strategy.aggregate_fit.return_value = ("aggregated", {})
        auth_strategy = EthAccountStrategy(
            base_strategy,
            FakeSwarm(can_train=False),
            MagicMock(),
        )
        auth_strategy._recover_signer = MagicMock(
            return_value="0x0000000000000000000000000000000000000002"
        )

        failures: list[BaseException] = []
        result = auth_strategy.aggregate_fit(
            1,
            [(MagicMock(), MagicMock())],
            failures,
        )

        self.assertEqual(result, ("aggregated", {}))
        call = base_strategy.aggregate_fit.call_args
        self.assertEqual(call.args[0], 1)
        self.assertEqual(call.args[1], [])
        self.assertIs(call.args[2], failures)
        self.assertEqual(len(failures), 1)
        self.assertIsInstance(failures[0], CannotTrainException)

    def test_eth_account_strategy_passes_authorized_client(self) -> None:
        base_strategy = MagicMock()
        base_strategy.aggregate_fit.return_value = ("aggregated", {})
        auth_strategy = EthAccountStrategy(
            base_strategy,
            FakeSwarm(can_train=True),
            MagicMock(),
        )
        auth_strategy._recover_signer = MagicMock(
            return_value="0x0000000000000000000000000000000000000002"
        )
        client = MagicMock()
        res = MagicMock()

        failures: list[BaseException] = []
        auth_strategy.aggregate_fit(1, [(client, res)], failures)

        call = base_strategy.aggregate_fit.call_args
        self.assertEqual(len(call.args[1]), 1)
        self.assertEqual(call.args[1][0], (client, res))
        self.assertEqual(failures, [])


if __name__ == "__main__":
    unittest.main()
