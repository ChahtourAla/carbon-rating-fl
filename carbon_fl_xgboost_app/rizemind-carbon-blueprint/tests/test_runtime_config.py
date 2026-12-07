from __future__ import annotations

import os
import tempfile
import unittest
from pathlib import Path

from src.runtime_config import (
    RIZEMIND_NETWORK_ENV_VAR,
    build_client_account_config,
    build_server_account_bundle,
    load_runtime_toml_config,
    selected_rizemind_network,
    trainer_account_index,
)

TEST_MNEMONIC = "test test test test test test test test test test test junk"


class RuntimeConfigTests(unittest.TestCase):
    def test_trainer_account_index_reserves_zero_for_aggregator(self) -> None:
        self.assertEqual(trainer_account_index(0), 1)
        self.assertEqual(trainer_account_index(3), 4)
        with self.assertRaises(ValueError):
            trainer_account_index(-1)

    def test_load_runtime_toml_config_reads_env_backed_mnemonic(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            (root / ".env").write_text(
                f'RIZENET_MNEMONIC="{TEST_MNEMONIC}"\n',
                encoding="utf-8",
            )
            (root / "pyproject.toml").write_text(
                "\n".join(
                    [
                        "[tool.eth.account]",
                        'mnemonic = "$RIZENET_MNEMONIC"',
                        "",
                        "[tool.web3]",
                        'url = "http://localhost:8545"',
                    ]
                ),
                encoding="utf-8",
            )

            previous = os.environ.pop("RIZENET_MNEMONIC", None)
            try:
                toml_config = load_runtime_toml_config(root / "pyproject.toml")
                client_config = build_client_account_config(
                    toml_config,
                    partition_id=2,
                )
                _server_config, aggregator, trainers = build_server_account_bundle(
                    toml_config,
                    num_supernodes=2,
                )
            finally:
                if previous is not None:
                    os.environ["RIZENET_MNEMONIC"] = previous
                else:
                    os.environ.pop("RIZENET_MNEMONIC", None)

            self.assertEqual(client_config.mnemonic, TEST_MNEMONIC)
            self.assertEqual(client_config.default_account_index, 3)
            self.assertEqual(len(trainers), 2)
            self.assertNotEqual(aggregator.address, trainers[0])

    def test_load_runtime_toml_config_applies_base_sepolia_profile_from_run_config(
        self,
    ) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            (root / ".env").write_text(
                f'RIZENET_MNEMONIC="{TEST_MNEMONIC}"\n',
                encoding="utf-8",
            )
            (root / "pyproject.toml").write_text(
                "\n".join(
                    [
                        "[tool.eth.account]",
                        'mnemonic = "$RIZENET_MNEMONIC"',
                        "",
                        "[tool.web3]",
                        'url = "http://localhost:8545"',
                        "",
                        "[tool.web3.swarm.factory_v1]",
                        'name = "local_model"',
                        'local_factory_deployment_path = "forge/broadcast/SwarmV1Factory.s.sol/31337/run-latest.json"',
                        "",
                        "[tool.mlflow.config]",
                        'run_name = "local_run"',
                        'experiment_name = "local_exp"',
                        'mlflow_uri = "file:./artifacts/mlruns"',
                        "",
                        "[tool.rizemind]",
                        'default-network = "localnet"',
                        "",
                        "[tool.rizemind.networks.localnet.web3]",
                        'url = "http://localhost:8545"',
                        "",
                        "[tool.rizemind.networks.localnet.web3.swarm.factory_v1]",
                        'name = "local_model"',
                        'local_factory_deployment_path = "forge/broadcast/SwarmV1Factory.s.sol/31337/run-latest.json"',
                        "",
                        "[tool.rizemind.networks.localnet.mlflow.config]",
                        'run_name = "local_run"',
                        'experiment_name = "local_exp"',
                        'mlflow_uri = "file:./artifacts/mlruns"',
                        "",
                        "[tool.rizemind.networks.base-sepolia.web3]",
                        'url = "https://sepolia.base.org"',
                        "",
                        "[tool.rizemind.networks.base-sepolia.web3.swarm.factory_v1]",
                        'name = "base_sepolia_model"',
                        'local_factory_deployment_path = "forge/broadcast/SwarmV1Factory.s.sol/84532/run-latest.json"',
                        "",
                        "[tool.rizemind.networks.base-sepolia.mlflow.config]",
                        'run_name = "base_sepolia_run"',
                        'experiment_name = "base_sepolia_exp"',
                        'mlflow_uri = "file:./artifacts/mlruns"',
                        "",
                        "[tool.rizemind.networks.testnet.web3]",
                        'url = "https://sepolia.base.org"',
                        "",
                        "[tool.rizemind.networks.testnet.web3.swarm.factory_v1]",
                        'name = "base_sepolia_model"',
                        'local_factory_deployment_path = "forge/broadcast/SwarmV1Factory.s.sol/84532/run-latest.json"',
                        "",
                        "[tool.rizemind.networks.testnet.mlflow.config]",
                        'run_name = "base_sepolia_run"',
                        'experiment_name = "base_sepolia_exp"',
                        'mlflow_uri = "file:./artifacts/mlruns"',
                    ]
                ),
                encoding="utf-8",
            )

            previous_mnemonic = os.environ.pop("RIZENET_MNEMONIC", None)
            previous_network = os.environ.pop(RIZEMIND_NETWORK_ENV_VAR, None)
            try:
                toml_config = load_runtime_toml_config(
                    root / "pyproject.toml",
                    run_config={"rizemind-network": "base-sepolia"},
                )
            finally:
                if previous_mnemonic is not None:
                    os.environ["RIZENET_MNEMONIC"] = previous_mnemonic
                else:
                    os.environ.pop("RIZENET_MNEMONIC", None)
                if previous_network is not None:
                    os.environ[RIZEMIND_NETWORK_ENV_VAR] = previous_network
                else:
                    os.environ.pop(RIZEMIND_NETWORK_ENV_VAR, None)

            self.assertEqual(selected_rizemind_network(toml_config), "base-sepolia")
            self.assertEqual(
                toml_config.get("tool.web3.url"),
                "https://sepolia.base.org",
            )
            self.assertEqual(
                toml_config.get("tool.web3.swarm.factory_v1.name"),
                "base_sepolia_model",
            )
            self.assertEqual(
                toml_config.get(
                    "tool.web3.swarm.factory_v1.local_factory_deployment_path"
                ),
                "forge/broadcast/SwarmV1Factory.s.sol/84532/run-latest.json",
            )
            self.assertEqual(
                toml_config.get("tool.mlflow.config.run_name"),
                "base_sepolia_run",
            )

    def test_load_runtime_toml_config_applies_arc_testnet_profile_from_run_config(
        self,
    ) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            (root / ".env").write_text(
                f'RIZENET_MNEMONIC="{TEST_MNEMONIC}"\n',
                encoding="utf-8",
            )
            (root / "pyproject.toml").write_text(
                "\n".join(
                    [
                        "[tool.eth.account]",
                        'mnemonic = "$RIZENET_MNEMONIC"',
                        "",
                        "[tool.web3]",
                        'url = "http://localhost:8545"',
                        "",
                        "[tool.web3.swarm.factory_v1]",
                        'name = "local_model"',
                        'local_factory_deployment_path = "forge/broadcast/SwarmV1Factory.s.sol/31337/run-latest.json"',
                        "",
                        "[tool.mlflow.config]",
                        'run_name = "local_run"',
                        'experiment_name = "local_exp"',
                        'mlflow_uri = "file:./artifacts/mlruns"',
                        "",
                        "[tool.rizemind]",
                        'default-network = "localnet"',
                        "",
                        "[tool.rizemind.networks.localnet.web3]",
                        'url = "http://localhost:8545"',
                        "",
                        "[tool.rizemind.networks.localnet.web3.swarm.factory_v1]",
                        'name = "local_model"',
                        'local_factory_deployment_path = "forge/broadcast/SwarmV1Factory.s.sol/31337/run-latest.json"',
                        "",
                        "[tool.rizemind.networks.localnet.mlflow.config]",
                        'run_name = "local_run"',
                        'experiment_name = "local_exp"',
                        'mlflow_uri = "file:./artifacts/mlruns"',
                        "",
                        "[tool.rizemind.networks.arc-testnet.web3]",
                        'url = "https://rpc.testnet.arc.network"',
                        "",
                        "[tool.rizemind.networks.arc-testnet.web3.swarm.factory_v1]",
                        'name = "arc_testnet_model"',
                        'local_factory_deployment_path = "forge/broadcast/SwarmV1Factory.s.sol/5042002/run-latest.json"',
                        "",
                        "[tool.rizemind.networks.arc-testnet.mlflow.config]",
                        'run_name = "arc_testnet_run"',
                        'experiment_name = "rizemind_arc_testnet"',
                        'mlflow_uri = "file:./artifacts/mlruns"',
                    ]
                ),
                encoding="utf-8",
            )

            previous_mnemonic = os.environ.pop("RIZENET_MNEMONIC", None)
            previous_network = os.environ.pop(RIZEMIND_NETWORK_ENV_VAR, None)
            try:
                toml_config = load_runtime_toml_config(
                    root / "pyproject.toml",
                    run_config={"rizemind-network": "arc-testnet"},
                )
            finally:
                if previous_mnemonic is not None:
                    os.environ["RIZENET_MNEMONIC"] = previous_mnemonic
                else:
                    os.environ.pop("RIZENET_MNEMONIC", None)
                if previous_network is not None:
                    os.environ[RIZEMIND_NETWORK_ENV_VAR] = previous_network
                else:
                    os.environ.pop(RIZEMIND_NETWORK_ENV_VAR, None)

            self.assertEqual(selected_rizemind_network(toml_config), "arc-testnet")
            self.assertEqual(
                toml_config.get("tool.web3.url"),
                "https://rpc.testnet.arc.network",
            )
            self.assertEqual(
                toml_config.get("tool.web3.swarm.factory_v1.name"),
                "arc_testnet_model",
            )
            self.assertEqual(
                toml_config.get(
                    "tool.web3.swarm.factory_v1.local_factory_deployment_path"
                ),
                "forge/broadcast/SwarmV1Factory.s.sol/5042002/run-latest.json",
            )
            self.assertEqual(
                toml_config.get("tool.mlflow.config.experiment_name"),
                "rizemind_arc_testnet",
            )

    def test_load_runtime_toml_config_supports_testnet_alias(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            (root / ".env").write_text(
                f'RIZENET_MNEMONIC="{TEST_MNEMONIC}"\n',
                encoding="utf-8",
            )
            (root / "pyproject.toml").write_text(
                "\n".join(
                    [
                        "[tool.eth.account]",
                        'mnemonic = "$RIZENET_MNEMONIC"',
                        "",
                        "[tool.web3]",
                        'url = "http://localhost:8545"',
                        "",
                        "[tool.web3.swarm.factory_v1]",
                        'name = "local_model"',
                        'local_factory_deployment_path = "forge/broadcast/SwarmV1Factory.s.sol/31337/run-latest.json"',
                        "",
                        "[tool.mlflow.config]",
                        'run_name = "local_run"',
                        'experiment_name = "local_exp"',
                        'mlflow_uri = "file:./artifacts/mlruns"',
                        "",
                        "[tool.rizemind]",
                        'default-network = "localnet"',
                        "",
                        "[tool.rizemind.networks.localnet.web3]",
                        'url = "http://localhost:8545"',
                        "",
                        "[tool.rizemind.networks.localnet.web3.swarm.factory_v1]",
                        'name = "local_model"',
                        'local_factory_deployment_path = "forge/broadcast/SwarmV1Factory.s.sol/31337/run-latest.json"',
                        "",
                        "[tool.rizemind.networks.testnet.web3]",
                        'url = "https://sepolia.base.org"',
                        "",
                        "[tool.rizemind.networks.testnet.web3.swarm.factory_v1]",
                        'name = "base_sepolia_model"',
                        'local_factory_deployment_path = "forge/broadcast/SwarmV1Factory.s.sol/84532/run-latest.json"',
                    ]
                ),
                encoding="utf-8",
            )

            previous_mnemonic = os.environ.pop("RIZENET_MNEMONIC", None)
            previous_network = os.environ.pop(RIZEMIND_NETWORK_ENV_VAR, None)
            try:
                toml_config = load_runtime_toml_config(
                    root / "pyproject.toml",
                    run_config={"rizemind-network": "testnet"},
                )
            finally:
                if previous_mnemonic is not None:
                    os.environ["RIZENET_MNEMONIC"] = previous_mnemonic
                else:
                    os.environ.pop("RIZENET_MNEMONIC", None)
                if previous_network is not None:
                    os.environ[RIZEMIND_NETWORK_ENV_VAR] = previous_network
                else:
                    os.environ.pop(RIZEMIND_NETWORK_ENV_VAR, None)

            self.assertEqual(selected_rizemind_network(toml_config), "testnet")
            self.assertEqual(
                toml_config.get("tool.web3.url"),
                "https://sepolia.base.org",
            )
            self.assertEqual(
                toml_config.get(
                    "tool.web3.swarm.factory_v1.local_factory_deployment_path"
                ),
                "forge/broadcast/SwarmV1Factory.s.sol/84532/run-latest.json",
            )

    def test_run_config_network_overrides_env_network(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            (root / ".env").write_text(
                f'RIZENET_MNEMONIC="{TEST_MNEMONIC}"\n',
                encoding="utf-8",
            )
            (root / "pyproject.toml").write_text(
                "\n".join(
                    [
                        "[tool.eth.account]",
                        'mnemonic = "$RIZENET_MNEMONIC"',
                        "",
                        "[tool.web3]",
                        'url = "http://localhost:8545"',
                        "",
                        "[tool.web3.swarm.factory_v1]",
                        'name = "local_model"',
                        'local_factory_deployment_path = "forge/broadcast/SwarmV1Factory.s.sol/31337/run-latest.json"',
                        "",
                        "[tool.mlflow.config]",
                        'run_name = "local_run"',
                        'experiment_name = "local_exp"',
                        'mlflow_uri = "file:./artifacts/mlruns"',
                        "",
                        "[tool.rizemind]",
                        'default-network = "localnet"',
                        "",
                        "[tool.rizemind.networks.localnet.web3]",
                        'url = "http://localhost:8545"',
                        "",
                        "[tool.rizemind.networks.localnet.web3.swarm.factory_v1]",
                        'name = "local_model"',
                        'local_factory_deployment_path = "forge/broadcast/SwarmV1Factory.s.sol/31337/run-latest.json"',
                        "",
                        "[tool.rizemind.networks.base-sepolia.web3]",
                        'url = "https://sepolia.base.org"',
                        "",
                        "[tool.rizemind.networks.base-sepolia.web3.swarm.factory_v1]",
                        'name = "base_sepolia_model"',
                    ]
                ),
                encoding="utf-8",
            )

            previous_mnemonic = os.environ.pop("RIZENET_MNEMONIC", None)
            previous_network = os.environ.get(RIZEMIND_NETWORK_ENV_VAR)
            os.environ[RIZEMIND_NETWORK_ENV_VAR] = "base-sepolia"
            try:
                toml_config = load_runtime_toml_config(
                    root / "pyproject.toml",
                    run_config={"rizemind-network": "localnet"},
                )
            finally:
                if previous_mnemonic is not None:
                    os.environ["RIZENET_MNEMONIC"] = previous_mnemonic
                else:
                    os.environ.pop("RIZENET_MNEMONIC", None)
                if previous_network is not None:
                    os.environ[RIZEMIND_NETWORK_ENV_VAR] = previous_network
                else:
                    os.environ.pop(RIZEMIND_NETWORK_ENV_VAR, None)

            self.assertEqual(selected_rizemind_network(toml_config), "localnet")
            self.assertEqual(
                toml_config.get("tool.web3.url"),
                "http://localhost:8545",
            )
            self.assertEqual(
                toml_config.get(
                    "tool.web3.swarm.factory_v1.local_factory_deployment_path"
                ),
                "forge/broadcast/SwarmV1Factory.s.sol/31337/run-latest.json",
            )


if __name__ == "__main__":
    unittest.main()
