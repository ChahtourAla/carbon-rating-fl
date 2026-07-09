from __future__ import annotations

import os
import tempfile
import unittest
from pathlib import Path

from src.runtime_config import (
    build_client_account_config,
    build_server_account_bundle,
    load_runtime_toml_config,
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


if __name__ == "__main__":
    unittest.main()
