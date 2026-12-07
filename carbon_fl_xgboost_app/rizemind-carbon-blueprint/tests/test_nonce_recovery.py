import tempfile
import unittest
from pathlib import Path
from unittest.mock import MagicMock, patch

from eth_account import Account
from web3 import Web3

from src.nonce_recovery import prove_consumed, recover
from src.v7_bundle import read, write


class NonceRecoveryTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        self.run = self.root / "old_job"
        (self.run / "transactions").mkdir(parents=True)
        self.account = Account.from_key("11" * 32)
        self.old_hash = "0x" + "aa" * 32
        self.new_hash = "0x" + "bb" * 32
        self.original = {
            "transaction_hash": self.old_hash,
            "status": "uncertain",
            "network": "hedera-testnet",
            "chain_id": 296,
            "sender": self.account.address,
            "nonce": 336,
        }
        self.old_path = self.run / "transactions" / (self.old_hash + ".json")
        write(self.old_path, self.original)
        write(
            self.run / "started.json",
            {
                "network": "hedera-testnet",
                "run_id": "old_job",
                "seed": 2026,
                "repeat": 0,
                "batch_id": "old",
            },
        )
        self.receipt = {
            "transactionHash": self.new_hash,
            "status": "0x1",
            "blockHash": "0xabc",
        }
        self.tx = {
            "hash": self.new_hash,
            "from": self.account.address,
            "to": self.account.address,
            "nonce": "0x150",
            "value": "0x0",
            "input": "0x",
        }
        self.gateway = MagicMock()
        self.gateway.directory = self.root / "rpc_transactions"
        self.gateway.directory.mkdir()
        self.gateway.upstream.side_effect = self.rpc
        self.gateway.request.return_value = {"result": self.receipt}
        self.gateway.send.return_value = {"result": self.new_hash}
        self.gateway.save.side_effect = self.save
        self.gateway_patch = patch(
            "src.nonce_recovery.Gateway", return_value=self.gateway
        )
        self.gateway_patch.start()
        self.addCleanup(self.gateway_patch.stop)
        self.nonce = 336

    def save(self, path, value):
        path.parent.mkdir(parents=True, exist_ok=True)
        write(path, value)

    def rpc(self, method, params):
        if method == "eth_getTransactionReceipt":
            return {"result": None if params[0] == self.old_hash else self.receipt}
        if method == "eth_getTransactionByHash":
            return {"result": None if params[0] == self.old_hash else self.tx}
        return {
            "result": {
                "eth_getTransactionCount": hex(self.nonce),
                "eth_getCode": "0x",
                "eth_gasPrice": "0xa",
                "eth_estimateGas": "0x5208",
            }[method]
        }

    def test_default_preview_never_signs_or_submits(self):
        result = recover(self.run, "hedera-testnet", self.old_hash)
        self.assertFalse(result["submit"])
        self.assertEqual(result["nonce"], 336)
        self.gateway.send.assert_not_called()
        self.gateway.save.assert_not_called()
        self.assertEqual(read(self.old_path), self.original)

    def base_original(self):
        self.original.update(
            network="base-sepolia",
            chain_id=84532,
            signed_fee_parameters={"maxFeePerGas": "101", "maxPriorityFeePerGas": "3"},
        )
        write(self.old_path, self.original)
        write(
            self.run / "started.json", {"network": "base-sepolia", "run_id": "old_job"}
        )

    def test_base_preview_bumps_both_fee_caps_without_submission(self):
        self.base_original()
        result = recover(self.run, "base-sepolia", self.old_hash)
        self.assertEqual(result["gas_price_base_units"], "127")
        self.assertIn("L1 data", result["fee_note"])
        self.gateway.send.assert_not_called()
        self.assertEqual(read(self.old_path)["status"], "uncertain")

    def test_base_signed_recovery_uses_selected_chain_and_same_nonce(self):
        from src.rpc_audit import transaction_details

        self.base_original()

        def send(raw):
            decoded = transaction_details(raw)
            self.assertEqual(decoded["chain_id"], 84532)
            self.assertEqual(decoded["nonce"], self.original["nonce"])
            self.assertEqual(decoded["contract"], self.account.address)
            self.assertEqual(decoded["value_base_units"], "0")
            self.nonce += 1
            return {"result": self.new_hash}

        self.gateway.send.side_effect = send
        with patch(
            "src.runtime_config.build_server_account_bundle",
            return_value=(None, self.account, []),
        ):
            result = recover(self.run, "base-sepolia", self.old_hash, submit=True)
        self.assertTrue(result["resolved"])
        self.assertEqual(read(self.old_path)["status"], "superseded")

    def test_base_pending_original_blocks_replacement(self):
        self.base_original()
        original_rpc = self.rpc

        def known(method, params):
            if method == "eth_getTransactionByHash" and params[0] == self.old_hash:
                return {"result": {"hash": self.old_hash}}
            return original_rpc(method, params)

        self.gateway.upstream.side_effect = known
        with self.assertRaisesRegex(RuntimeError, "known/pending"):
            recover(self.run, "base-sepolia", self.old_hash, submit=True)
        self.gateway.send.assert_not_called()

    def test_direct_alternate_route_preview_without_failed_retirement(self):
        from src.networks import profile

        self.base_original()
        self.original["rpc_error_diagnostics"] = {"http_status": 429}
        write(self.old_path, self.original)
        source = {
            **profile("base-sepolia"),
            "provider_identity": {"profile_id": "source", "provider": "Source"},
        }
        alternate = {
            **source,
            "provider_identity": {
                "profile_id": "alternate",
                "provider": "Alternate",
                "endpoint_id": "alternate-v1",
            },
        }
        with patch("src.providers.resolve", side_effect=[source, alternate]):
            result = recover(
                self.run,
                "base-sepolia",
                self.old_hash,
                rpc_profile="source",
                recovery_rpc_profile="alternate",
            )
        self.assertEqual(result["original_rpc_profile"], "source")
        self.assertEqual(result["recovery_rpc_profile"], "alternate")
        self.assertFalse(result["submit"])
        self.gateway.send.assert_not_called()
        self.assertEqual(read(self.old_path)["status"], "uncertain")

    def test_direct_alternate_route_rejects_wrong_chain(self):
        from src.networks import profile

        self.base_original()
        self.original["rpc_error_diagnostics"] = {"http_status": 429}
        write(self.old_path, self.original)
        source = {
            **profile("base-sepolia"),
            "provider_identity": {"profile_id": "source"},
        }
        alternate = {**source, "chain_id": 296}
        with patch("src.providers.resolve", side_effect=[source, alternate]):
            with self.assertRaisesRegex(ValueError, "chain differs"):
                recover(
                    self.run,
                    "base-sepolia",
                    self.old_hash,
                    rpc_profile="source",
                    recovery_rpc_profile="alternate",
                    submit=True,
                )
        self.gateway.send.assert_not_called()

    def test_changed_nonce_blocks_fresh_submission(self):
        self.nonce = 337
        with self.assertRaisesRegex(RuntimeError, "nonce changed"):
            recover(self.run, "hedera-testnet", self.old_hash, submit=True)
        self.gateway.send.assert_not_called()

    def test_submit_records_nonce_proof_and_keeps_original_fees_unavailable(self):
        def send(raw):
            self.nonce = 337
            return {"result": self.new_hash}

        self.gateway.send.side_effect = send
        with (
            patch(
                "src.runtime_config.build_server_account_bundle",
                return_value=(None, self.account, []),
            ),
            patch("src.runtime_config.load_runtime_toml_config"),
        ):
            result = recover(self.run, "hedera-testnet", self.old_hash, submit=True)
        self.assertTrue(result["resolved"])
        self.gateway.send.assert_called_once()
        self.gateway.reconcile.assert_called_once()
        event = read(self.old_path)
        self.assertEqual(event["status"], "superseded")
        self.assertEqual(event["original_submission_status"], "uncertain")
        self.assertEqual(
            event["nonce_consumption_evidence"]["recovery_hash"], self.new_hash
        )
        self.assertNotIn("total_fee_base_units", event)

    def test_existing_attempt_only_reads_never_signs_again(self):
        self.nonce = 337
        write(
            self.gateway.directory / (self.new_hash + ".json"),
            {
                "transaction_hash": self.new_hash,
                "recovers_transaction_hash": self.old_hash,
            },
        )
        with patch("src.runtime_config.build_server_account_bundle") as account:
            self.assertTrue(
                recover(self.run, "hedera-testnet", self.old_hash, submit=True)[
                    "resolved"
                ]
            )
        account.assert_not_called()
        self.gateway.send.assert_not_called()

    def test_explicit_serialization_retry_reconstructs_identical_hash(self):
        signed = self.account.sign_transaction(
            {
                "chainId": 296,
                "nonce": 336,
                "to": self.account.address,
                "value": 0,
                "gas": 22828,
                "gasPrice": 10,
            }
        )
        self.new_hash = "0x" + Web3.keccak(signed.raw_transaction).hex()
        self.tx["hash"] = self.new_hash
        self.receipt["transactionHash"] = self.new_hash
        write(
            self.gateway.directory / (self.new_hash + ".json"),
            {
                "transaction_hash": self.new_hash,
                "recovers_transaction_hash": self.old_hash,
                "status": "uncertain",
                "submission_error_type": "TypeError",
                "gas_limit": 22828,
                "signed_fee_parameters": {"gasPrice": "10"},
            },
        )
        original_rpc = self.rpc

        def reads(method, params):
            if method == "eth_getTransactionByHash" and self.nonce == 336:
                return {"result": None}
            return original_rpc(method, params)

        self.gateway.upstream.side_effect = reads

        def send(raw, **kwargs):
            self.assertTrue(kwargs["retry_local_serialization"])
            self.assertEqual(raw, signed.raw_transaction)
            self.nonce = 337
            return {"result": self.new_hash}

        self.gateway.send.side_effect = send
        with (
            patch(
                "src.runtime_config.build_server_account_bundle",
                return_value=(None, self.account, []),
            ),
            patch("src.runtime_config.load_runtime_toml_config"),
        ):
            result = recover(
                self.run,
                "hedera-testnet",
                self.old_hash,
                submit=True,
                retry_local_serialization=True,
            )
        self.assertTrue(result["resolved"])
        self.gateway.send.assert_called_once()

    def test_explicit_serialization_retry_cannot_create_a_fresh_intent(self):
        with self.assertRaisesRegex(ValueError, "No saved recovery intent"):
            recover(
                self.run,
                "hedera-testnet",
                self.old_hash,
                submit=True,
                retry_local_serialization=True,
            )
        self.gateway.send.assert_not_called()

    def test_wrong_sender_nonce_or_destination_cannot_retire_original(self):
        self.nonce = 337
        for key, value in (
            ("nonce", "0x151"),
            ("from", "0x" + "22" * 20),
            ("to", "0x" + "22" * 20),
            ("value", "0x1"),
            ("input", "0xab"),
        ):
            with self.subTest(key=key):
                old = self.tx[key]
                self.tx[key] = value
                with self.assertRaises(ValueError):
                    prove_consumed(self.gateway, self.original, self.new_hash)
                self.tx[key] = old
        self.assertEqual(read(self.old_path), self.original)

    def test_already_mined_original_requires_regular_reconciliation(self):
        self.gateway.upstream.side_effect = None
        self.gateway.upstream.return_value = {"result": self.receipt}
        with self.assertRaisesRegex(RuntimeError, "normal reconciliation"):
            recover(self.run, "hedera-testnet", self.old_hash, submit=True)
        self.gateway.send.assert_not_called()

    def test_network_and_path_traversal_rejected(self):
        with self.assertRaises(ValueError):
            recover(self.run, "base-sepolia", self.old_hash, submit=True)
        with self.assertRaises(ValueError):
            recover(self.run, "hedera-testnet", "../../other")
        self.gateway.send.assert_not_called()
