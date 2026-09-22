from __future__ import annotations

import json
import tomllib
import unittest
from pathlib import Path


BLUEPRINT_ROOT = Path(__file__).resolve().parents[1]
REPO_ROOT = BLUEPRINT_ROOT.parent
PYPROJECT_PATH = BLUEPRINT_ROOT / "pyproject.toml"
AGENCY_SUMMARY_PATH = REPO_ROOT / "data" / "agency_split_summary.json"


class BestLocalNetworkConfigTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.pyproject = tomllib.loads(PYPROJECT_PATH.read_text(encoding="utf-8"))
        cls.flwr_config = cls.pyproject["tool"]["flwr"]["app"]["config"]
        cls.mlflow_config = cls.pyproject["tool"]["mlflow"]["config"]
        cls.agency_summary = json.loads(
            AGENCY_SUMMARY_PATH.read_text(encoding="utf-8")
        )

    def test_defaults_match_stable_rizemind_local_chain_profile(self) -> None:
        expected = {
            "num-server-rounds": 50,
            "partition-type": "agency",
            "active-agencies": "calyx,bezero,sylvera,cadt",
            "agency-test-scope": "all",
            "agency-data-mode": "default",
            "agency-nodes-per-agency": 1,
            "local-epochs": 1,
            "early-stop-enabled": True,
            "early-stop-metric": "val_f1_macro",
            "early-stop-patience": 12,
            "early-stop-min-delta": 0.001,
            "early-stop-min-rounds": 10,
            "min-train-nodes": 4,
            "min-evaluate-nodes": 4,
            "min-available-nodes": 4,
            "num-supernodes": 4,
            "rizemind-network": "localnet",
        }
        for key, expected_value in expected.items():
            self.assertEqual(self.flwr_config[key], expected_value, key)

        self.assertEqual(
            self.mlflow_config["run_name"],
            "agency_all_human_cadt_lite_refine_local_chain_r50_e1",
        )

    def test_xgboost_params_match_winning_pre_rizemind_run(self) -> None:
        expected = {
            "params.eta": 0.036960145938,
            "params.max_depth": 8,
            "params.subsample": 0.552967060276,
            "params.colsample_bytree": 0.888871685232,
            "params.min_child_weight": 4,
            "params.reg_alpha": 0.018553400991,
            "params.reg_lambda": 2.016814137192,
            "params.gamma": 0.71305290459,
            "params.max_delta_step": 2,
            "params.nthread": 1,
            "params.tree_method": "hist",
            "params.seed": 42,
        }
        for key, expected_value in expected.items():
            actual = self._lookup_config_value(key)
            if isinstance(expected_value, float):
                self.assertAlmostEqual(actual, expected_value, places=12, msg=key)
            else:
                self.assertEqual(actual, expected_value, key)

    def test_root_agency_data_matches_winning_cadt_lite_materialization(self) -> None:
        weighting = self.agency_summary["weighting"]
        counts = self.agency_summary["counts"]

        expected_weighting = {
            "min_domain_score": 0.462106497687,
            "cadt_weight": 0.021026871608,
            "domain_weight_floor": 0.666305490114,
            "max_cadt_rows": 5000,
            "cadt_class_balance": True,
            "cadt_participation_rate": 0.1,
            "cadt_sample_seed": 42,
        }
        for key, expected_value in expected_weighting.items():
            actual = weighting[key]
            if isinstance(expected_value, float):
                self.assertAlmostEqual(actual, expected_value, places=12, msg=key)
            else:
                self.assertEqual(actual, expected_value, key)

        self.assertEqual(counts["cadt_rows_after_max_rows"], 5000)
        self.assertEqual(counts["cadt_rows_after_participation"], 500)

    def test_network_profiles_cover_localnet_base_sepolia_and_arc(self) -> None:
        rizemind_config = self.pyproject["tool"]["rizemind"]
        self.assertEqual(rizemind_config["default-network"], "localnet")

        localnet = rizemind_config["networks"]["localnet"]
        base_sepolia = rizemind_config["networks"]["base-sepolia"]
        arc_testnet = rizemind_config["networks"]["arc-testnet"]
        testnet = rizemind_config["networks"]["testnet"]

        self.assertEqual(self.pyproject["tool"]["web3"], localnet["web3"])
        self.assertEqual(self.pyproject["tool"]["mlflow"], localnet["mlflow"])
        self.assertEqual(base_sepolia["web3"]["url"], "https://sepolia.base.org")
        self.assertEqual(
            base_sepolia["web3"]["swarm"]["factory_v1"]["name"], "test_model"
        )
        self.assertEqual(
            base_sepolia["web3"]["swarm"]["factory_v1"]["local_factory_deployment_path"],
            "forge/broadcast/SwarmV1Factory.s.sol/84532/run-latest.json",
        )
        self.assertEqual(
            base_sepolia["mlflow"]["config"]["experiment_name"],
            "rizemind_base_sepolia",
        )
        self.assertEqual(arc_testnet["web3"]["url"], "https://rpc.testnet.arc.network")
        self.assertEqual(
            arc_testnet["web3"]["swarm"]["factory_v1"]["local_factory_deployment_path"],
            "forge/broadcast/SwarmV1Factory.s.sol/5042002/run-latest.json",
        )
        self.assertEqual(
            arc_testnet["mlflow"]["config"]["experiment_name"],
            "rizemind_arc_testnet",
        )
        self.assertEqual(testnet, base_sepolia)

    def _lookup_config_value(self, dotted_key: str):
        value = self.flwr_config
        for part in dotted_key.split("."):
            value = value[part]
        return value


if __name__ == "__main__":
    unittest.main()
