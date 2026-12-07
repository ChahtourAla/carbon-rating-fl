import tempfile
import unittest
from pathlib import Path
from unittest.mock import MagicMock, patch

from eth_account import Account
from hexbytes import HexBytes
from web3 import Web3

from src.recovery_route import route_recovery
from src.v7_bundle import read, write


class ExplicitRecoveryRouteTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        self.old = self.root / "nold"
        self.account = Account.from_key("11" * 32)
        self.original = {
            "transaction_hash": "0x" + "aa" * 32,
            "sender": self.account.address,
            "nonce": 7,
            "status": "uncertain",
        }
        self.path = self.root / "original.json"
        write(self.path, self.original)
        self.signed = self.account.sign_transaction(
            {
                "chainId": 84532,
                "nonce": 7,
                "to": self.account.address,
                "value": 0,
                "gas": 21000,
                "gasPrice": 20,
            }
        )
        self.hash = "0x" + Web3.keccak(HexBytes(self.signed.raw_transaction)).hex()
        self.previous = {
            "transaction_hash": self.hash,
            "chain_id": 84532,
            "sender": self.account.address,
            "contract": self.account.address,
            "nonce": 7,
            "value_base_units": "0",
            "calldata_bytes": 0,
            "recovers_transaction_hash": self.original["transaction_hash"],
            "rpc_error_diagnostics": {"http_status": 429},
            "status": "uncertain",
            "gas_limit": 21000,
            "signed_fee_parameters": {"gasPrice": "20"},
        }
        self.previous_path = self.old / "transactions" / (self.hash + ".json")
        self.previous_path.parent.mkdir(parents=True)
        write(self.previous_path, self.previous)
        self.config = {
            "chain_id": 84532,
            "rpc_url": "https://public.invalid",
            "receipt_timeout_seconds": 0,
            "provider_identity": {
                "profile_id": "public",
                "provider": "Public",
                "endpoint_id": "public-v1",
            },
        }
        self.original_config = {
            **self.config,
            "provider_identity": {"profile_id": "tenderly"},
        }
        self.directory = self.root / ("nr" + "aa" * 6)
        self.gateway = MagicMock()
        self.gateway.directory = self.directory / "transactions"
        self.gateway.directory.mkdir(parents=True)
        self.gateway.save.side_effect = lambda path, value: write(path, value)
        self.mined = False
        self.pending_nonce = 7
        self.gateway.upstream.side_effect = self.rpc
        self.gateway.request.side_effect = self.rpc
        self.gateway.send.side_effect = self.send
        self.context = {"phase": "recovery", "rpc_profile": "tenderly"}

    def rpc(self, method, params):
        if method == "eth_getTransactionReceipt":
            return {
                "result": {
                    "transactionHash": self.hash,
                    "blockHash": "0x123",
                    "status": "0x1",
                }
                if self.mined and params[0] == self.hash
                else None
            }
        if method == "eth_getTransactionByHash":
            return {
                "result": {
                    "hash": self.hash,
                    "from": self.account.address,
                    "to": self.account.address,
                    "nonce": "0x7",
                    "value": "0x0",
                    "input": "0x",
                }
                if self.mined and params[0] == self.hash
                else None
            }
        if method == "eth_getTransactionCount":
            return {"result": hex(8 if self.mined else self.pending_nonce)}
        if method == "eth_getCode":
            return {"result": "0x"}
        raise AssertionError(method)

    def send(self, raw):
        self.assertEqual(bytes(raw), bytes(self.signed.raw_transaction))
        write(self.gateway.directory / (self.hash + ".json"), {"status": "intent"})
        self.mined = True
        return {"result": self.hash}

    def run_route(self, submit=False):
        with (
            patch("src.recovery_route.resolve", return_value=self.config),
            patch("src.recovery_route.Gateway", return_value=self.gateway),
            patch(
                "src.runtime_config.build_server_account_bundle",
                return_value=(None, self.account, []),
            ),
        ):
            return route_recovery(
                self.path,
                self.old,
                self.original_config,
                self.context,
                "public",
                "unused",
                "unused",
                submit,
            )

    def test_preview_no_send_and_originals_unchanged(self):
        result = self.run_route()
        self.assertFalse(result["submit"])
        self.gateway.send.assert_not_called()
        self.assertEqual(read(self.path), self.original)
        self.assertEqual(read(self.previous_path), self.previous)

    def test_submit_identical_hash_and_repeated_submit_only_observes(self):
        self.assertTrue(self.run_route(True)["resolved"])
        self.assertTrue(self.run_route(True)["resolved"])
        self.gateway.send.assert_called_once()
        self.assertEqual(read(self.path)["status"], "superseded")
        self.assertEqual(
            read(self.previous_path)["status"], "resolved_via_explicit_recovery_rpc"
        )
        binding = read(self.directory / "route.json")
        self.assertTrue(binding["training_provider_unchanged"])

    def test_changed_nonce_blocks(self):
        self.pending_nonce = 8
        with self.assertRaisesRegex(RuntimeError, "Nonce changed"):
            self.run_route(True)
        self.gateway.send.assert_not_called()

    def test_wrong_chain_blocks(self):
        self.config["chain_id"] = 296
        with self.assertRaisesRegex(ValueError, "chain differs"):
            self.run_route(True)
        self.gateway.send.assert_not_called()

    def test_non_self_transfer_blocks(self):
        write(self.previous_path, {**self.previous, "value_base_units": "1"})
        with self.assertRaisesRegex(ValueError, "expected rate-rejected"):
            self.run_route(True)
        self.gateway.send.assert_not_called()

    def test_existing_uncertain_route_never_resends(self):
        write(self.gateway.directory / (self.hash + ".json"), {"status": "uncertain"})
        with self.assertRaises(TimeoutError):
            self.run_route(True)
        self.gateway.send.assert_not_called()

    def test_wrong_reconstructed_hash_blocks(self):
        write(self.previous_path, {**self.previous, "gas_limit": 22000})
        with self.assertRaisesRegex(ValueError, "hash differs"):
            self.run_route(True)
        self.gateway.send.assert_not_called()
