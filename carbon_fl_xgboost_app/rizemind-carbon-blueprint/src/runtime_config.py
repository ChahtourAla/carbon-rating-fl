"""Runtime configuration helpers for Rizemind-backed Flower apps."""

from __future__ import annotations

import os
from collections.abc import Mapping
from copy import deepcopy
from pathlib import Path
from typing import Any

from dotenv import load_dotenv
from eth_account.signers.base import BaseAccount
from rizemind.authentication.config import AccountConfig
from rizemind.configuration.toml_config import TomlConfig

PROJECT_ROOT = Path(
    os.environ.get("V7_RESOURCE_ROOT", Path(__file__).resolve().parents[1])
)
DEFAULT_ENV_FILE = ".env"
DEFAULT_TOML_FILE = "pyproject.toml"
DEFAULT_RIZEMIND_NETWORK = "localnet"
RIZEMIND_NETWORK_ENV_VAR = "RIZEMIND_NETWORK"
RIZEMIND_NETWORK_RUN_CONFIG_KEY = "rizemind-network"


def load_runtime_env(project_root: str | Path | None = None) -> Path | None:
    """Load a project-local .env file when present."""
    root = Path(project_root) if project_root is not None else PROJECT_ROOT
    env_path = root / DEFAULT_ENV_FILE
    if env_path.is_file():
        load_dotenv(env_path, override=False)
        return env_path
    return None


def _normalize_network_name(value: object | None) -> str | None:
    if value is None:
        return None
    network_name = str(value).strip().lower()
    return network_name or None


def _tool_data(toml_config: TomlConfig) -> dict[str, Any]:
    data = toml_config.data
    tool = data.setdefault("tool", {})
    if not isinstance(tool, dict):
        raise ValueError("tool section must be a table")
    return tool


def _rizemind_data(toml_config: TomlConfig) -> dict[str, Any]:
    tool = _tool_data(toml_config)
    rizemind = tool.setdefault("rizemind", {})
    if not isinstance(rizemind, dict):
        raise ValueError("tool.rizemind section must be a table")
    return rizemind


def available_rizemind_networks(toml_config: TomlConfig) -> dict[str, Any]:
    networks = toml_config.get("tool.rizemind.networks") or {}
    if not isinstance(networks, dict):
        raise ValueError("tool.rizemind.networks section must be a table")
    return networks


def resolve_rizemind_network(
    toml_config: TomlConfig,
    *,
    run_config: Mapping[str, object] | None = None,
) -> str:
    network_name = None
    if run_config is not None:
        network_name = _normalize_network_name(
            run_config.get(RIZEMIND_NETWORK_RUN_CONFIG_KEY)
        )
    if network_name is None:
        network_name = _normalize_network_name(os.getenv(RIZEMIND_NETWORK_ENV_VAR))
    if network_name is None:
        network_name = _normalize_network_name(
            toml_config.get("tool.rizemind.default-network")
        )
    if network_name is None:
        network_name = DEFAULT_RIZEMIND_NETWORK

    networks = available_rizemind_networks(toml_config)
    if networks and network_name not in networks:
        if run_config and run_config.get("v7-bundle-root"):
            from src.networks import profile

            profile(network_name)  # New EVM networks require only networks.json.
            return network_name
        available = ", ".join(sorted(networks))
        raise ValueError(
            f"Unknown Rizemind network {network_name!r}. Available networks: {available}"
        )
    return network_name


def selected_rizemind_network(toml_config: TomlConfig) -> str:
    selected = _normalize_network_name(
        toml_config.get("tool.rizemind.selected-network")
    )
    if selected is not None:
        return selected
    return resolve_rizemind_network(toml_config)


def apply_rizemind_network_profile(
    toml_config: TomlConfig,
    *,
    network_name: str,
) -> None:
    networks = available_rizemind_networks(toml_config)
    if networks:
        profile = networks.get(network_name)
        if not isinstance(profile, dict):
            raise ValueError(
                f"tool.rizemind.networks.{network_name} section must be a table"
            )

        tool = _tool_data(toml_config)
        for section_name in ("web3", "mlflow", "eth"):
            if section_name in profile:
                tool[section_name] = deepcopy(profile[section_name])

    rizemind = _rizemind_data(toml_config)
    rizemind["selected-network"] = network_name


def load_runtime_toml_config(
    path: str | Path | None = None,
    *,
    run_config: Mapping[str, object] | None = None,
) -> TomlConfig:
    """Load pyproject.toml after hydrating env-backed values and network overrides."""
    config_path = Path(path) if path is not None else PROJECT_ROOT / DEFAULT_TOML_FILE
    load_runtime_env(config_path.resolve().parent)
    toml_config = TomlConfig(config_path)
    network_name = resolve_rizemind_network(toml_config, run_config=run_config)
    if (
        run_config
        and run_config.get("v7-bundle-root")
        and network_name not in available_rizemind_networks(toml_config)
    ):
        _rizemind_data(toml_config)["selected-network"] = network_name
    else:
        apply_rizemind_network_profile(toml_config, network_name=network_name)
    if run_config and run_config.get("v7-bundle-root"):
        from src.networks import profile

        network = profile(network_name)
        tool = _tool_data(toml_config)
        # All traffic, including Rizemind hook transactions, must use the gateway.
        gateway = str(run_config.get("v7-rpc-url", ""))
        if not gateway:
            raise ValueError("V7 requires the audited RPC gateway")
        tool["web3"]["url"] = gateway
        if run_config.get("v7-observability"):
            os.environ["V7_PHASE_GATEWAY"] = gateway
        else:
            os.environ.pop("V7_PHASE_GATEWAY", None)
        from src.rpc_transport import install_gateway_transport

        install_gateway_transport()
        install_wait_telemetry(gateway)
        tool["web3"]["swarm"]["factory_v1"]["local_factory_deployment_path"] = str(
            PROJECT_ROOT
            / f"forge/broadcast/SwarmV1Factory.s.sol/{network['chain_id']}/run-latest.json"
        )
        tool["mlflow"]["config"]["run_name"] = str(run_config["v7-run-id"])
        tool["mlflow"]["config"]["experiment_name"] = "v7_blockchain_comparison"
    return toml_config


def install_wait_telemetry(gateway):
    """Measure actual blocking waits in server AND client library hooks."""
    from web3.eth import Eth

    if getattr(Eth.wait_for_transaction_receipt, "_v7_instrumented", False):
        return
    import json
    import time
    import urllib.request

    original = Eth.wait_for_transaction_receipt

    def measured(self, *args, **kwargs):
        start = time.time()
        mono_start = time.perf_counter()
        error_type = None
        try:
            return original(self, *args, **kwargs)
        except BaseException as exc:
            error_type = type(exc).__name__
            raise
        finally:
            from hexbytes import HexBytes

            txhash = None
            try:
                value = HexBytes(args[0] if args else kwargs.get("transaction_hash"))
                if len(value) == 32:
                    txhash = "0x" + value.hex()
            except (TypeError, ValueError):
                pass
            payload = {
                "jsonrpc": "2.0",
                "id": 1,
                "method": "audit_span",
                "params": [
                    {
                        "kind": "receipt_wait",
                        "start_epoch": start,
                        "end_epoch": start + time.perf_counter() - mono_start,
                        "duration_clock": "monotonic_anchored",
                        "outcome": "failed" if error_type else "success",
                        "error_type": error_type,
                        "transaction_hash": txhash,
                        "timeout_seconds": kwargs.get(
                            "timeout", args[1] if len(args) > 1 else 120
                        ),
                    }
                ],
            }
            request = urllib.request.Request(
                gateway,
                json.dumps(payload).encode(),
                {"Content-Type": "application/json"},
            )
            # Fail closed: missing instrumentation must not yield a complete benchmark.
            with urllib.request.urlopen(request, timeout=30) as response:
                if json.load(response).get("error"):
                    raise RuntimeError("Receipt wait instrumentation failed")

    measured._v7_instrumented = True
    Eth.wait_for_transaction_receipt = measured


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
        **(
            account_data
            | {"default_account_index": trainer_account_index(partition_id)}
        )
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
