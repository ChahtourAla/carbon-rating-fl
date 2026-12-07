import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from src.hedera import consensus_measurements
from src.networks import profile, receipt_fees
from src.rpc_audit import Gateway
from src.v7_bundle import read, write

HASH = "0x" + "ab" * 32
TIMESTAMP = "1792454165.287987560"


def fixture():
    return {"hash": HASH, "timestamp": TIMESTAMP}, {
        "transactions": [
            {
                "consensus_timestamp": TIMESTAMP,
                "name": "ETHEREUMTRANSACTION",
                "nonce": 0,
                "parent_consensus_timestamp": None,
                "transaction_id": "0.0.123-1792454159-425820791",
                "charged_tx_fee": 3978375,
                "transfers": [],
            }
        ],
        "links": {"next": None},
    }


class HederaTests(unittest.TestCase):
    def test_gateway_supplies_application_user_agent(self):
        with tempfile.TemporaryDirectory() as temporary:
            gateway = Gateway(profile("hedera-testnet"), temporary, {})
            with patch("src.rpc_audit.urllib.request.urlopen") as urlopen:
                urlopen.return_value.__enter__.return_value.read.return_value = (
                    b'{"result":"0x128"}'
                )
                self.assertEqual(gateway.upstream("eth_chainId", [])["result"], "0x128")
                request = urlopen.call_args.args[0]
                self.assertEqual(
                    request.get_header("User-agent"), "carbon-v7-comparison/1.0"
                )

    def test_profile_units_and_no_allowlist(self):
        config = profile("hedera-testnet")
        self.assertEqual(config["chain_id"], 296)
        self.assertEqual(config["decimals"], 18)
        self.assertEqual(config["native_ledger_decimals"], 8)
        self.assertNotIn("deployer_allowlist", config)

    def test_gas_product_alone_is_not_total(self):
        fees = receipt_fees(
            {"gasUsed": "0x5208", "effectiveGasPrice": "0x64"},
            profile("hedera-testnet"),
        )
        self.assertEqual(fees["execution_fee_base_units"], "2100000")
        self.assertIsNone(fees["total_fee_base_units"])
        self.assertFalse(fees["fee_complete"])

    def test_charged_fee_conversion_and_finality_label(self):
        result = consensus_measurements(HASH, *fixture(), 1792454200.0)
        self.assertEqual(result["total_fee_base_units"], "39783750000000000")
        self.assertEqual(
            result["finality_observation"], "hedera_mirror_consensus_upper_bound"
        )
        self.assertIsNone(result["relay_provider_fee_base_units"])

    def test_wrong_hash_duplicate_and_child_records_rejected(self):
        result, records = fixture()
        with self.assertRaises(ValueError):
            consensus_measurements("0x" + "cd" * 32, result, records, 1)
        records["transactions"].append(dict(records["transactions"][0]))
        with self.assertRaises(ValueError):
            consensus_measurements(HASH, result, records, 1)
        records["transactions"] = records["transactions"][:1]
        records["transactions"][0]["nonce"] = 1
        with self.assertRaises(ValueError):
            consensus_measurements(HASH, result, records, 1)

    def test_fractional_and_missing_fees_rejected(self):
        for fee in (None, 1.5, -1, True):
            result, records = fixture()
            records["transactions"][0]["charged_tx_fee"] = fee
            with self.assertRaises(ValueError):
                consensus_measurements(HASH, result, records, 1)

    def test_reconcile_persists_raw_evidence_and_does_not_poll_finalized(self):
        with tempfile.TemporaryDirectory() as temporary:
            directory = Path(temporary)
            event = {
                "transaction_hash": HASH,
                "receipt": {"status": "0x1"},
                "submit_epoch": 1792454150.0,
                "fee_complete": False,
            }
            write(directory / (HASH + ".json"), event)
            gateway = Gateway(profile("hedera-testnet"), directory, {})
            measurements = consensus_measurements(HASH, *fixture(), 1792454200.0)
            with (
                patch.object(gateway, "checked_chain"),
                patch.object(gateway, "request"),
                patch.object(gateway, "upstream") as upstream,
                patch("src.hedera.collect", return_value=(measurements, {"raw": True})),
            ):
                gateway.reconcile()
                upstream.assert_not_called()
            self.assertTrue(read(directory / (HASH + ".json"))["fee_complete"])
            self.assertTrue((directory / ("hedera_" + HASH + ".json")).exists())

    def test_mirror_unavailable_keeps_total_unavailable(self):
        with tempfile.TemporaryDirectory() as temporary:
            directory = Path(temporary)
            write(
                directory / (HASH + ".json"),
                {
                    "transaction_hash": HASH,
                    "receipt": {"status": "0x1"},
                    "fee_complete": False,
                    "total_fee_base_units": None,
                },
            )
            gateway = Gateway(profile("hedera-testnet"), directory, {})
            with (
                patch.object(gateway, "checked_chain"),
                patch.object(gateway, "request"),
                patch("src.hedera.collect", side_effect=TimeoutError),
            ):
                gateway.reconcile()
            result = read(directory / (HASH + ".json"))
            self.assertIsNone(result["total_fee_base_units"])
            self.assertEqual(result["hedera_measurement_error_type"], "TimeoutError")

    def test_historical_rizenet_profile_preserved(self):
        self.assertEqual(profile("rizenet-testnet")["chain_id"], 79123)
        self.assertTrue(profile("rizenet-testnet")["archived"])

    def test_active_study_replaces_rizenet_with_hedera(self):
        config = read(Path(__file__).resolve().parents[1] / "networks.json")
        self.assertEqual(
            config["comparison_networks"],
            ["base-sepolia", "arc-testnet", "hedera-testnet"],
        )
