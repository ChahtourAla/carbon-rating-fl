import unittest
from types import SimpleNamespace

from src.server import _apply_network_fee_overrides


class HederaFeeTests(unittest.TestCase):
    def test_bad_eip1559_defaults_are_replaced_by_live_quote(self):
        original = {
            "maxFeePerGas": 196,
            "maxPriorityFeePerGas": 0,
            "type": 2,
            "accessList": [],
            "nonce": 569,
            "gas": 37320,
        }
        provider = SimpleNamespace(
            eth=SimpleNamespace(chain_id=296, gas_price=1050000000000)
        )
        adjusted = _apply_network_fee_overrides(original, w3=provider)
        self.assertEqual(
            adjusted, {"gasPrice": 1050000000000, "nonce": 569, "gas": 37320}
        )
        self.assertEqual(original["maxFeePerGas"], 196)
        provider.eth.gas_price = 1060000000000
        self.assertEqual(
            _apply_network_fee_overrides(original, w3=provider)["gasPrice"],
            1060000000000,
        )

    def test_non_hedera_is_unchanged_and_invalid_quote_fails(self):
        original = {"maxFeePerGas": 196, "maxPriorityFeePerGas": 0}
        provider = SimpleNamespace(eth=SimpleNamespace(chain_id=84532))
        self.assertEqual(_apply_network_fee_overrides(original, w3=provider), original)
        provider.eth.chain_id = 296
        provider.eth.gas_price = 0
        with self.assertRaises(ValueError):
            _apply_network_fee_overrides(original, w3=provider)
