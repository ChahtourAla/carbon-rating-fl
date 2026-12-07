from __future__ import annotations

import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import numpy as np
from eth_account import Account
from hexbytes import HexBytes
from web3 import Web3

from src.comparison import flower_environment, preflight, resume_state
from src.comparison_report import report, union_seconds
from src.networks import profile, receipt_fees
from src.rpc_audit import Gateway, transaction_details
from src.v7_bundle import Bundle, read, sha, verify, write
from src.v7_runtime import V7Shapley, V7Strategy, server_components


class PreflightTests(unittest.TestCase):
    def test_flower_redirected_output_supports_unicode(self):
        import subprocess
        import sys

        with patch.dict("os.environ", {"PYTHONIOENCODING": "cp1252"}):
            result = subprocess.run(
                [sys.executable, "-c", "print(chr(0x1F38A))"],
                env=flower_environment(),
                capture_output=True,
                check=True,
            )
        self.assertEqual(result.stdout.decode("utf-8").strip(), chr(0x1F38A))

    def test_lowercase_foundry_address_is_checksummed_before_rpc(self):
        address = "0xa513e6e4b8f2a923d98304ec87f64353c4d5c853"
        w3 = MagicMock()
        w3.eth.get_balance.return_value = 100
        w3.eth.get_code.return_value = b"contract"
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            artifact = (
                root / "forge/broadcast/SwarmV1Factory.s.sol/31337/run-latest.json"
            )
            artifact.parent.mkdir(parents=True)
            write(
                artifact,
                {
                    "transactions": [
                        {"contractName": "SwarmV1Factory", "contractAddress": address}
                    ]
                },
            )
            with (
                patch("src.comparison.ROOT", root),
                patch("src.networks.connect", return_value=w3),
                patch("src.runtime_config.load_runtime_toml_config"),
                patch(
                    "src.runtime_config.build_server_account_bundle",
                    return_value=(
                        None,
                        SimpleNamespace(address="aggregator"),
                        ["trainer1", "trainer2", "trainer3"],
                    ),
                ),
                patch("builtins.print"),
            ):
                result = preflight(
                    "localnet", Path(__file__).resolve().parents[1] / "networks.json"
                )
        expected = Web3.to_checksum_address(address)
        w3.eth.get_code.assert_called_once_with(expected)
        self.assertEqual(result["factory_address"], expected)


class FeeTests(unittest.TestCase):
    def test_arc_uses_native_18_decimals(self):
        config = profile("arc-testnet")
        receipt = {"gasUsed": "0x5208", "effectiveGasPrice": hex(20_000_000_000)}
        values = receipt_fees(receipt, config)
        self.assertEqual(values["decimals"], 18)
        self.assertEqual(values["total_fee_base_units"], "420000000000000")

    def test_base_missing_l1_fee_is_unavailable(self):
        receipt = {"gasUsed": 21_000, "effectiveGasPrice": 2**60}
        self.assertIsNone(
            receipt_fees(receipt, profile("base-sepolia"))["total_fee_base_units"]
        )
        receipt["l1Fee"] = "0x32"
        self.assertEqual(
            int(receipt_fees(receipt, profile("base-sepolia"))["total_fee_base_units"]),
            21000 * 2**60 + 50,
        )

    def test_missing_effective_price_is_not_zero(self):
        self.assertIsNone(
            receipt_fees({"gasUsed": 21000}, profile("localnet"))[
                "total_fee_base_units"
            ]
        )

    def test_overlapping_waits_are_not_double_counted(self):
        self.assertEqual(union_seconds([(1, 5), (2, 4), (4, 7), (10, 11)]), 7)


class GatewayTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.directory = Path(self.temporary.name)
        self.gateway = Gateway(
            profile("localnet"),
            self.directory,
            {"network": "localnet", "seed": 42, "run_id": "test"},
        )
        self.account = Account.from_key("0x" + "11" * 32)
        self.raw = self.signed(31337, 0)

    def tearDown(self):
        self.temporary.cleanup()

    def signed(self, chain, nonce):
        tx = self.account.sign_transaction(
            {
                "chainId": chain,
                "nonce": nonce,
                "to": "0x" + "22" * 20,
                "gas": 21000,
                "gasPrice": 10,
                "value": 0,
            }
        )
        return "0x" + tx.raw_transaction.hex()

    def upstream(self, method, params):
        if method == "eth_chainId":
            return {"result": hex(31337)}
        if method == "eth_sendRawTransaction":
            files = list(self.directory.glob("0x*.json"))
            self.assertEqual(read(files[0])["status"], "intent")
            return {"result": "0x" + Web3.keccak(bytes.fromhex(params[0][2:])).hex()}
        raise AssertionError(method)

    def test_intent_precedes_broadcast_and_duplicates_do_not_resend(self):
        self.gateway.upstream = MagicMock(side_effect=self.upstream)
        first = self.gateway.send(self.raw)
        self.assertEqual(self.gateway.send(self.raw), first)
        sends = [
            call
            for call in self.gateway.upstream.call_args_list
            if call.args[0] == "eth_sendRawTransaction"
        ]
        self.assertEqual(len(sends), 1)
        event = read(next(self.directory.glob("0x*.json")))
        self.assertNotIn(self.raw, str(event))
        self.assertEqual(event["sender"], self.account.address)

    def test_hexbytes_direct_send_crosses_real_json_encoding_boundary(self):
        import json

        self.gateway.checked_chain = lambda: None
        response = MagicMock()
        txhash = "0x" + Web3.keccak(HexBytes(self.raw)).hex()
        response.__enter__.return_value.read.return_value = json.dumps(
            {"result": txhash}
        ).encode()
        with patch(
            "src.rpc_audit.urllib.request.urlopen", return_value=response
        ) as urlopen:
            self.assertEqual(self.gateway.send(HexBytes(self.raw)), {"result": txhash})
        payload = json.loads(urlopen.call_args.args[0].data)
        self.assertEqual(payload["params"], [self.raw])

    def test_local_serialization_retry_requires_explicit_same_self_transfer(self):
        self.gateway.checked_chain = lambda: None
        self.gateway.context["phase"] = "recovery"
        signed = self.account.sign_transaction(
            {
                "chainId": 31337,
                "nonce": 0,
                "to": self.account.address,
                "value": 0,
                "gas": 21000,
                "gasPrice": 10,
            }
        )
        self.gateway.upstream = MagicMock(
            side_effect=TypeError("old HexBytes serialization")
        )
        with self.assertRaises(TypeError):
            self.gateway.send(signed.raw_transaction)
        with self.assertRaises(ValueError):
            self.gateway.send(signed.raw_transaction)
        self.gateway.upstream = MagicMock(side_effect=self.upstream)
        self.gateway.send(signed.raw_transaction, retry_local_serialization=True)
        event = read(next(self.directory.glob("0x*.json")))
        self.assertEqual(event["status"], "accepted")
        self.assertEqual(
            event["prior_local_serialization_failure"]["submission_error_type"],
            "TypeError",
        )
        self.assertEqual(
            event["prior_local_serialization_failure"]["transaction_hash"],
            event["transaction_hash"],
        )

    def test_uncertain_send_cannot_be_rebroadcast(self):
        self.gateway.checked_chain = lambda: None
        self.gateway.upstream = MagicMock(side_effect=TimeoutError())
        with self.assertRaises(TimeoutError):
            self.gateway.send(self.raw)
        with self.assertRaises(ValueError):
            self.gateway.send(self.raw)
        self.assertEqual(self.gateway.upstream.call_count, 2)
        self.assertEqual(
            read(next(self.directory.glob("0x*.json")))["status"], "uncertain"
        )

    def test_journal_replace_permission_retry_keeps_old_record_until_success(self):
        path = self.directory / "journal.json"
        self.gateway.save(path, {"status": "accepted"})
        original = Path.replace
        attempts = []

        def replace(source, destination):
            attempts.append(source)
            if len(attempts) < 3:
                self.assertEqual(read(path), {"status": "accepted"})
                raise PermissionError(13, "sharing violation")
            return original(source, destination)

        with (
            patch.object(Path, "replace", replace),
            patch("src.rpc_audit.time.sleep") as sleep,
        ):
            self.gateway.save(path, {"status": "success"})
        self.assertEqual(read(path), {"status": "success"})
        self.assertEqual(len(attempts), 3)
        self.assertEqual(sleep.call_count, 2)
        self.assertFalse(list(self.directory.glob("*.tmp")))

    def test_journal_open_permission_is_retried(self):
        original = Path.open
        calls = []

        def open_file(path, *args, **kwargs):
            calls.append(path)
            if len(calls) == 1:
                raise PermissionError(13, "sharing violation")
            return original(path, *args, **kwargs)

        path = self.directory / "journal.json"
        with patch.object(Path, "open", open_file), patch("src.rpc_audit.time.sleep"):
            self.gateway.save(path, {"status": "accepted"})
        self.assertEqual(read(path), {"status": "accepted"})

    def test_journal_temporary_fits_windows_path_limit_near_long_destination(self):
        directory = self.directory / (
            "x" * (180 - len(str(self.directory.resolve())) - 1)
        )
        directory.mkdir()
        destination = directory / ("0x" + "a" * 64 + ".json")
        original = Path.open
        opened = []

        def windows_open(path, *args, **kwargs):
            length = len(str(path.resolve()))
            if length >= 260:
                raise FileNotFoundError(2, "Windows path exceeds MAX_PATH")
            opened.append(path)
            return original(path, *args, **kwargs)

        self.assertLess(len(str(destination.resolve())), 260)
        self.assertGreater(len(str(destination.resolve())) + 37, 260)
        with patch.object(Path, "open", windows_open):
            self.gateway.save(destination, {"status": "success"})
        self.assertEqual(read(destination), {"status": "success"})
        self.assertTrue(all(path.name.startswith(".audit_") for path in opened))
        self.assertFalse(list(directory.glob("*.tmp")))

    def test_persistent_journal_failure_prevents_broadcast(self):
        self.gateway.checked_chain = lambda: None
        self.gateway.upstream = MagicMock()
        with (
            patch.object(
                Path, "replace", side_effect=PermissionError(13, "access denied")
            ) as replace,
            patch("src.rpc_audit.time.sleep"),
        ):
            with self.assertRaises(PermissionError):
                self.gateway.send(self.raw)
        self.assertEqual(replace.call_count, 6)
        self.gateway.upstream.assert_not_called()
        self.assertEqual(len(list(self.directory.glob("*.tmp"))), 1)

    def test_rpc_error_recovers_known_hash_without_second_broadcast(self):
        self.gateway.checked_chain = lambda: None
        txhash = "0x" + Web3.keccak(HexBytes(self.raw)).hex()
        self.gateway.upstream = MagicMock(
            side_effect=[
                {"error": {"code": -32000, "data": {"http_status": 400}}},
                {"result": {"hash": txhash}},
            ]
        )
        self.assertEqual(self.gateway.send(self.raw), {"result": txhash})
        self.assertEqual(
            [call.args[0] for call in self.gateway.upstream.call_args_list],
            ["eth_sendRawTransaction", "eth_getTransactionByHash"],
        )
        event = read(next(self.directory.glob("0x*.json")))
        self.assertEqual(event["status"], "accepted")
        self.assertEqual(event["rpc_error_code"], -32000)
        self.assertEqual(event["gas_limit"], 21000)
        self.assertIn("gasPrice", event["signed_fee_parameters"])

    def test_rpc_error_absent_hash_remains_uncertain_and_blocks_replay(self):
        self.gateway.checked_chain = lambda: None
        error = {"error": {"code": -32000}}
        self.gateway.upstream = MagicMock(side_effect=[error, {"result": None}])
        self.assertEqual(self.gateway.send(self.raw), error)
        self.assertEqual(
            read(next(self.directory.glob("0x*.json")))["status"], "uncertain"
        )
        with self.assertRaises(ValueError):
            self.gateway.send(self.raw)
        self.assertEqual(self.gateway.upstream.call_count, 2)

    def test_lost_send_response_resolves_by_read_without_rebroadcast(self):
        self.gateway.checked_chain = lambda: None
        txhash = "0x" + Web3.keccak(HexBytes(self.raw)).hex()
        self.gateway.upstream = MagicMock(
            side_effect=[TimeoutError(), {"result": {"hash": txhash}}]
        )
        self.assertEqual(self.gateway.send(self.raw), {"result": txhash})
        self.assertEqual(
            [call.args[0] for call in self.gateway.upstream.call_args_list],
            ["eth_sendRawTransaction", "eth_getTransactionByHash"],
        )

    def test_wrong_chain_is_rejected_before_broadcast(self):
        self.gateway.upstream = MagicMock()
        with self.assertRaises(ValueError):
            self.gateway.send(self.signed(84532, 0))
        self.gateway.upstream.assert_not_called()

    def test_rpc_wrong_chain_is_rejected(self):
        self.gateway.upstream = MagicMock(return_value={"result": hex(84532)})
        with self.assertRaises(ValueError):
            self.gateway.send(self.raw)
        self.assertEqual(len(list(self.directory.glob("0x*.json"))), 0)

    def test_replacement_is_not_silently_submitted(self):
        self.gateway.upstream = self.upstream
        self.gateway.send(self.raw)
        replacement = self.account.sign_transaction(
            {
                "chainId": 31337,
                "nonce": 0,
                "to": "0x" + "22" * 20,
                "gas": 21000,
                "gasPrice": 11,
            }
        )
        with self.assertRaises(ValueError):
            self.gateway.send("0x" + replacement.raw_transaction.hex())

    def test_reverted_receipt_still_has_fees(self):
        self.gateway.upstream = self.upstream
        txhash = self.gateway.send(self.raw)["result"]
        receipt = {
            "transactionHash": txhash,
            "status": "0x0",
            "gasUsed": "0x5208",
            "effectiveGasPrice": "0xa",
            "blockNumber": "0x2",
            "blockHash": "0xabc",
        }
        self.gateway.upstream = MagicMock(
            side_effect=lambda method, params: {
                "eth_getTransactionReceipt": {"result": receipt},
                "eth_blockNumber": {"result": "0x2"},
                "eth_getBlockByNumber": {"result": {"hash": "0xabc"}},
            }[method]
        )
        self.gateway.request("eth_getTransactionReceipt", [txhash])
        event = read(self.directory / f"{txhash}.json")
        self.assertEqual(event["status"], "reverted")
        self.assertEqual(event["total_fee_base_units"], "210000")
        self.assertIsNone(event.get("finality_observed_epoch"))

    def test_zero_hash_receipt_waits_then_accepts_canonical_without_resending(self):
        self.gateway.upstream = self.upstream
        txhash = self.gateway.send(self.raw)["result"]
        pending = {
            "transactionHash": txhash,
            "blockHash": "0x" + "00" * 32,
            "blockNumber": "0x2",
            "status": "0x1",
            "gasUsed": "0x5208",
            "effectiveGasPrice": "0xa",
        }
        self.gateway.upstream = MagicMock(return_value={"result": pending})
        self.assertIsNone(
            self.gateway.request("eth_getTransactionReceipt", [txhash])["result"]
        )
        event = read(self.directory / f"{txhash}.json")
        self.assertEqual(event["status"], "accepted")
        self.assertNotIn("receipt", event)
        self.assertEqual(len(event["provisional_receipts"]), 1)
        final = dict(pending, blockHash="0xabc")
        self.gateway.upstream = MagicMock(
            side_effect=lambda method, params: {
                "eth_getTransactionReceipt": {"result": final},
                "eth_blockNumber": {"result": "0x2"},
                "eth_getBlockByNumber": {"result": {"hash": "0xabc"}},
            }[method]
        )
        self.gateway.request("eth_getTransactionReceipt", [txhash])
        event = read(self.directory / f"{txhash}.json")
        self.assertEqual(event["status"], "success")
        self.assertEqual(event["receipt"], final)
        self.assertTrue(event["confirmation_observed_epoch"])
        self.assertFalse(
            any(
                call.args[0] == "eth_sendRawTransaction"
                for call in self.gateway.upstream.call_args_list
            )
        )

    def test_saved_legacy_zero_hash_is_preserved_and_replaced(self):
        self.gateway.upstream = self.upstream
        txhash = self.gateway.send(self.raw)["result"]
        path = self.directory / f"{txhash}.json"
        event = read(path)
        old = {"blockHash": "0x0"}
        event["receipt"] = old
        write(path, event)
        final = {
            "transactionHash": txhash,
            "blockHash": "0xabc",
            "blockNumber": "0x2",
            "status": "0x1",
            "gasUsed": "0x5208",
            "effectiveGasPrice": "0xa",
        }
        self.gateway.upstream = MagicMock(return_value={"result": final})
        with patch.object(self.gateway, "confirm"):
            self.gateway.request("eth_getTransactionReceipt", [txhash])
        self.assertEqual(read(path)["provisional_receipts"][0]["receipt"], old)
        self.assertEqual(read(path)["receipt"], final)

    def test_real_block_hash_mismatch_still_fails_closed(self):
        event = {"receipt": {"blockNumber": "0x2", "blockHash": "0xabc"}}
        self.gateway.upstream = MagicMock(
            side_effect=[{"result": "0x2"}, {"result": {"hash": "0xdef"}}]
        )
        with self.assertRaisesRegex(ValueError, "no longer canonical"):
            self.gateway.confirm(event, self.directory / "unused.json")

    def test_typed_transaction_chain_and_sender(self):
        signed = self.account.sign_transaction(
            {
                "type": 2,
                "chainId": 31337,
                "nonce": 2,
                "to": "0x" + "22" * 20,
                "gas": 21000,
                "maxFeePerGas": 20,
                "maxPriorityFeePerGas": 1,
            }
        )
        details = transaction_details("0x" + signed.raw_transaction.hex())
        self.assertEqual(details["chain_id"], 31337)
        self.assertEqual(details["sender"], self.account.address)


class TrainingInvariantTests(unittest.TestCase):
    def test_resume_refuses_partial_and_only_skips_reconciled_with_explicit_flag(self):
        with tempfile.TemporaryDirectory() as temporary:
            directory = Path(temporary) / "run"
            job = {"run_id": "run", "network": "localnet", "seed": 42, "repeat": 0}
            self.assertEqual(resume_state(directory, job), "new")
            directory.mkdir()
            with self.assertRaises(ValueError):
                resume_state(directory, job)
            write(directory / "reconciled.json", {"network": "localnet"})
            with self.assertRaises(ValueError):
                resume_state(directory, job)
            self.assertEqual(resume_state(directory, job, True), "skip")

    def test_completed_model_tampering_prevents_resume_skip(self):
        with tempfile.TemporaryDirectory() as temporary:
            directory = Path(temporary)
            (directory / "model").mkdir()
            job = {"run_id": "run", "network": "localnet", "seed": 42, "repeat": 0}
            write(directory / "completed.json", job)
            model = directory / "model/candidate_model.json"
            model.write_text("original")
            write(
                directory / "model/frozen_configuration.json",
                {"model_sha256": sha(model)},
            )
            self.assertEqual(resume_state(directory, job), "skip")
            model.write_text("changed")
            with self.assertRaises(ValueError):
                resume_state(directory, job)

    def test_best_round_is_tracked_before_minimum_cycle(self):
        strategy = V7Strategy.__new__(V7Strategy)
        strategy.history = []
        strategy.round_times = []
        strategy.best_score = -1.0
        strategy.no_improve = 0
        strategy.best_round = 0
        strategy.training_started = 0.0
        strategy.early_stop_min_rounds = 3
        strategy.early_stop_patience = 2
        for cycle, score in enumerate((0.5, 0.7, 0.6, 0.6), 1):
            strategy._record_central_validation_state(
                server_round=cycle,
                loss=1 - score,
                metrics={"val_f1_macro": score},
                model_bytes=str(cycle).encode(),
            )
        self.assertEqual(strategy.best_round, 2)
        self.assertEqual(strategy.best_model, b"2")
        self.assertTrue(strategy.stopped_early)

    def test_subset_or_duplicate_updates_fail_closed(self):
        strategy = V7Strategy.__new__(V7Strategy)
        for ids in ([0, 1], [0, 0, 2], [0, 1, 2, 3]):
            results = [
                (None, SimpleNamespace(metrics={"partition_id": i})) for i in ids
            ]
            with self.assertRaises(ValueError):
                strategy.aggregate_fit(1, results, [])

    def test_shapley_does_not_select_subset_for_next_fit(self):
        wrapper = V7Shapley.__new__(V7Shapley)
        wrapper.strategy = MagicMock()
        wrapper.select_aggregate = MagicMock(
            side_effect=AssertionError("Must not select coalition for training")
        )
        parameters = object()
        manager = object()
        wrapper.configure_fit(2, parameters, manager)
        wrapper.strategy.configure_fit.assert_called_once_with(2, parameters, manager)

    def test_coalition_failure_cannot_mark_benchmark_complete(self):
        wrapper = V7Shapley.__new__(V7Shapley)
        with self.assertRaises(ValueError):
            wrapper.aggregate_evaluate(1, [], [RuntimeError()])


class PreparedInputTests(unittest.TestCase):
    def test_server_startup_constructs_components_with_mocked_chain(self):
        root = Path(__file__).resolve().parents[1] / "artifacts/v7_inputs/seed_42"
        if not root.exists():
            self.skipTest("Run prepare for artifact integration tests")
        w3 = MagicMock()
        w3.eth.chain_id = 31337
        toml = MagicMock()
        sections = {
            "tool.web3": {"url": "http://127.0.0.1:8765"},
            "tool.web3.swarm": {"factory_v1": {"name": "v7_test"}},
        }
        toml.get.side_effect = sections.get
        with tempfile.TemporaryDirectory() as temporary:
            context = SimpleNamespace(
                run_config={
                    "v7-bundle-root": str(root),
                    "v7-manifest-sha256": sha(root / "manifest.json"),
                    "num-supernodes": 3,
                    "rizemind-network": "localnet",
                    "v7-output-root": temporary,
                    "v7-run-id": "startup-test",
                    "v7-smoke-rounds": 2,
                }
            )
            with (
                patch("src.runtime_config.load_runtime_toml_config", return_value=toml),
                patch(
                    "src.runtime_config.build_server_account_bundle",
                    return_value=(
                        None,
                        MagicMock(),
                        ["trainer0", "trainer1", "trainer2"],
                    ),
                ),
                patch("src.v7_runtime.Web3Config") as web3_config,
                patch(
                    "src.server._get_or_deploy_swarm",
                    return_value=MagicMock(address="swarm"),
                ) as deploy,
            ):
                web3_config.return_value.get_web3.return_value = w3
                components = server_components(context)
        self.assertEqual(components.config.num_rounds, 2)
        self.assertEqual(components.config.round_timeout, 300.0)
        self.assertEqual(len(deploy.call_args.kwargs["members"]), 3)

    def test_hash_tampering_is_detected(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            (root / "data.csv").write_text("original")
            write(
                root / "manifest.json",
                {
                    "seed": 42,
                    "method": "final_confidence_reliability_aware",
                    "files": {"data.csv": sha(root / "data.csv")},
                },
            )
            expected = sha(root / "manifest.json")
            verify(root, expected)
            (root / "data.csv").write_text("changed")
            with self.assertRaises(ValueError):
                verify(root, expected)

    def test_weight_and_feature_scope_on_real_seed42_bundle(self):
        root = Path(__file__).resolve().parents[1] / "artifacts/v7_inputs/seed_42"
        if not root.exists():
            self.skipTest("Run prepare for artifact integration tests")
        bundle = Bundle(root)
        self.assertNotIn("sample_weight", bundle.features)
        self.assertNotIn("pseudo_label_confidence", bundle.features)
        dtrain, dvalid, ntrain, _ = bundle.client(0)
        self.assertEqual(ntrain, 1295)
        self.assertEqual(len(dtrain.get_weight()), ntrain)
        self.assertTrue(np.all(dtrain.get_weight() > 0))
        self.assertEqual(len(dvalid.get_weight()), 0)

    def test_report_unions_waits_and_preserves_decimal_fees(self):
        import csv

        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            directory = root / "runs/job"
            (directory / "transactions").mkdir(parents=True)
            job = {"network": "localnet", "run_id": "job", "seed": 42, "repeat": 0}
            write(directory / "started.json", job)
            write(
                directory / "completed.json",
                dict(
                    job,
                    training_wall_seconds=5.0,
                    training_start_epoch=100.0,
                    training_end_epoch=105.0,
                    smoke=False,
                ),
            )
            write(
                directory / "transactions/0xabc.json",
                dict(
                    job,
                    operation="nextRound",
                    status="success",
                    total_fee_base_units="21000000000000000001",
                    submission_to_confirmation_seconds=0.2,
                ),
            )
            write(
                directory / "transactions/span_a.json",
                {"start_epoch": 100.0, "end_epoch": 104.0},
            )
            write(
                directory / "transactions/span_b.json",
                {"start_epoch": 102.0, "end_epoch": 105.0},
            )
            report(
                root / "runs",
                root / "report",
                Path(__file__).resolve().parents[1] / "networks.json",
            )
            with (root / "report/runs.csv").open() as handle:
                row = next(csv.DictReader(handle))
            self.assertEqual(row["blockchain_wait_union_seconds"], "5.0")
            self.assertEqual(row["total_fee_tokens"], "21.000000000000000001")
            self.assertEqual(
                read(root / "report/recommendation.json")["non_cost_order"], []
            )

    def test_empty_report_does_not_invent_results(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            runs = root / "runs"
            runs.mkdir()
            report(
                runs,
                root / "report",
                Path(__file__).resolve().parents[1] / "networks.json",
            )
            self.assertIn("Observed runs: 0", (root / "report/report.md").read_text())


if __name__ == "__main__":
    unittest.main()
