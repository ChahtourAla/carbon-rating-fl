"""Runtime configuration helpers for Rizemind-backed Flower apps."""

from __future__ import annotations

from pathlib import Path

from dotenv import load_dotenv
from eth_account.signers.base import BaseAccount
from rizemind.authentication.config import AccountConfig
from rizemind.configuration.toml_config import TomlConfig

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_ENV_FILE = ".env"
DEFAULT_TOML_FILE = "pyproject.toml"


def load_runtime_env(project_root: str | Path | None = None) -> Path | None:
    """Load a project-local .env file when present."""
    root = Path(project_root) if project_root is not None else PROJECT_ROOT
    env_path = root / DEFAULT_ENV_FILE
    if env_path.is_file():
        load_dotenv(env_path, override=False)
        return env_path
    return None


def load_runtime_toml_config(path: str | Path | None = None) -> TomlConfig:
    """Load pyproject.toml after hydrating env-backed values."""
    config_path = Path(path) if path is not None else PROJECT_ROOT / DEFAULT_TOML_FILE
    load_runtime_env(config_path.resolve().parent)
    return TomlConfig(config_path)


def trainer_account_index(partition_id: int) -> int:
    """Reserve account 0 for the aggregator and map trainers to 1..N."""
    if partition_id < 0:
        raise ValueError("partition_id must be >= 0")
    return partition_id + 1


def build_client_account_config(
    toml_config: TomlConfig,
    *,
    partition_id: int,
) -> AccountConfig:
    """Build the trainer account config for a specific client partition."""
    account_data = dict(toml_config.get("tool.eth.account") or {})
    return AccountConfig(
        **(account_data | {"default_account_index": trainer_account_index(partition_id)})
    )


def build_server_account_bundle(
    toml_config: TomlConfig,
    *,
    num_supernodes: int,
) -> tuple[AccountConfig, BaseAccount, list[str]]:
    """Build aggregator and trainer account metadata for the current run."""
    if num_supernodes < 1:
        raise ValueError("num_supernodes must be >= 1")
    account_data = dict(toml_config.get("tool.eth.account") or {})
    account_config = AccountConfig(**account_data)
    aggregator_account = account_config.get_account(0)
    trainer_addresses = [
        account_config.get_account(index).address
        for index in range(1, num_supernodes + 1)
    ]
    return account_config, aggregator_account, trainer_addresses


def describe_account_source(toml_config: TomlConfig) -> str:
    """Describe the configured authentication source without exposing secrets."""
    account_data = dict(toml_config.get("tool.eth.account") or {})
    if account_data.get("mnemonic_store"):
        return "mnemonic_store"
    if account_data.get("mnemonic"):
        return "mnemonic"
    return "unknown"
