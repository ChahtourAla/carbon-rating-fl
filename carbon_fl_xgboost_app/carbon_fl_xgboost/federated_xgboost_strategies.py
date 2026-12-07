"""Validated Flower XGBoost strategy selection and fair budget resolution."""
from __future__ import annotations
import importlib.metadata
import json
from pathlib import Path
from typing import Any
import numpy as np
from flwr.common import ArrayRecord, ConfigRecord, Message, MetricRecord
from flwr.server import Grid
from flwr.serverapp.strategy import FedXgbCyclic

from .feature_schema import REPO_ROOT
from .multiclass_fedxgb_bagging import (AggregationValidationError, MulticlassFedXgbBagging,
    _parse_and_validate_model)

DEFAULT_CONFIG = REPO_ROOT / "configs" / "federated_xgboost_strategies_v1.json"


class FederatedStrategyError(ValueError):
    pass


def load_federated_strategy_config(path: Path = DEFAULT_CONFIG, *, verify_installed: bool = True) -> dict[str, Any]:
    from .embedded_deployment_config import enabled
    if enabled() and path == DEFAULT_CONFIG and not path.is_file():
        from .embedded_deployment_config import CONFIGS
        config = CONFIGS["federated_xgboost_strategies_v1"]
    else:
        config = json.loads(path.read_text(encoding="utf-8"))
    if config.get("schema_version") != "1.0" or config.get("configuration_id") != "federated_xgboost_strategies_v1":
        raise FederatedStrategyError("Unsupported federated XGBoost strategy configuration")
    if config.get("strategies") != ["fedxgb_bagging", "fedxgb_cyclic"] or config.get("client_count") != 3:
        raise FederatedStrategyError("Strategy comparison requires bagging, cyclic, and exactly three clients")
    if config.get("budget_unit") != "total_local_boosting_steps":
        raise FederatedStrategyError("Strategy budget must be total local boosting steps")
    if verify_installed and importlib.metadata.version("flwr") != config.get("verified_flower_version"):
        raise FederatedStrategyError(
            f"Flower API was verified for {config.get('verified_flower_version')}, installed={importlib.metadata.version('flwr')}")
    return config


def normalize_strategy_name(value: object) -> str:
    normalized = str(value).strip().lower().replace("-", "_")
    aliases = {"bagging": "fedxgb_bagging", "fedxgbbagging": "fedxgb_bagging",
        "cyclic": "fedxgb_cyclic", "fedxgbcyclic": "fedxgb_cyclic"}
    normalized = aliases.get(normalized, normalized)
    if normalized not in {"fedxgb_bagging", "fedxgb_cyclic"}:
        raise FederatedStrategyError(f"Unsupported federated strategy: {value!r}")
    return normalized


def resolve_strategy_budget(strategy_name: str, *, local_boosting_rounds: int,
                            comparison_cycles: int | None = None,
                            config: dict[str, Any] | None = None) -> dict[str, Any]:
    policy = config or load_federated_strategy_config(); name = normalize_strategy_name(strategy_name)
    if int(local_boosting_rounds) <= 0: raise FederatedStrategyError("Local boosting rounds must be positive")
    cycles = int(comparison_cycles if comparison_cycles is not None else policy["comparison_cycles"])
    if cycles <= 0: raise FederatedStrategyError("Comparison cycles must be positive")
    plan = policy["strategy_plans"][name]; server_rounds = cycles * int(plan["server_rounds_per_comparison_cycle"])
    client_updates = server_rounds * int(plan["clients_per_server_round"])
    return {"strategy": name, "client_count": 3, "comparison_cycles": cycles,
        "server_rounds": server_rounds, "clients_per_server_round": plan["clients_per_server_round"],
        "total_client_updates": client_updates, "local_boosting_rounds_per_update": int(local_boosting_rounds),
        "total_local_boosting_steps": client_updates * int(local_boosting_rounds),
        "central_validation_interval_server_rounds": plan["central_validation_interval_server_rounds"]}


def validate_fair_strategy_pair(*, local_boosting_rounds: int, comparison_cycles: int | None = None,
                                config: dict[str, Any] | None = None) -> dict[str, dict[str, Any]]:
    policy = config or load_federated_strategy_config()
    plans = {name: resolve_strategy_budget(name, local_boosting_rounds=local_boosting_rounds,
        comparison_cycles=comparison_cycles, config=policy) for name in policy["strategies"]}
    if len({plan["total_client_updates"] for plan in plans.values()}) != 1 or len(
        {plan["total_local_boosting_steps"] for plan in plans.values()}) != 1:
        raise FederatedStrategyError("Bagging and cyclic local training budgets are not comparable")
    return plans


def validate_multiclass_cyclic_model(raw: bytes) -> bytes:
    """Validate the full sequential model returned by one cyclic client."""
    try:
        _parse_and_validate_model(raw, role="cyclic client")
    except AggregationValidationError as exc:
        raise FederatedStrategyError(str(exc)) from exc
    return raw


class DeterministicMulticlassFedXgbCyclic(FedXgbCyclic):
    """FedXgbCyclic with sorted-node order and multiclass model validation."""

    deterministic_node_order: list[int] | None = None

    def _make_sampling(self, grid: Grid, server_round: int, configure_type: str) -> list[int]:
        node_ids = sorted(int(node_id) for node_id in grid.get_node_ids())
        if len(node_ids) < self.min_available_nodes:
            raise FederatedStrategyError(
                f"{configure_type} requires {self.min_available_nodes} nodes, found {len(node_ids)}")
        if self.deterministic_node_order is None:
            self.deterministic_node_order = node_ids
        elif node_ids != self.deterministic_node_order:
            raise FederatedStrategyError("Connected cyclic node set changed after deterministic order was frozen")
        return [node_ids[(int(server_round) - 1) % len(node_ids)]]

    def aggregate_train(self, server_round: int, replies):
        arrays, metrics = super().aggregate_train(server_round, replies)
        if arrays is not None:
            if len(arrays) != 1: raise FederatedStrategyError("Cyclic update must contain exactly one model array")
            validate_multiclass_cyclic_model(arrays["0"].numpy().tobytes())
        return arrays, metrics


def build_federated_strategy(strategy_name: str, *, fraction_train: float, fraction_evaluate: float,
                             min_train_nodes: int, min_evaluate_nodes: int,
                             min_available_nodes: int):
    name = normalize_strategy_name(strategy_name)
    if name == "fedxgb_bagging":
        return MulticlassFedXgbBagging(fraction_train=fraction_train, fraction_evaluate=fraction_evaluate,
            min_train_nodes=min_train_nodes, min_evaluate_nodes=min_evaluate_nodes,
            min_available_nodes=min_available_nodes)
    if fraction_train != 1.0 or fraction_evaluate != 1.0:
        raise FederatedStrategyError("FedXgbCyclic requires fraction_train=fraction_evaluate=1.0")
    return DeterministicMulticlassFedXgbCyclic(fraction_train=1.0, fraction_evaluate=1.0,
        min_available_nodes=min_available_nodes)
