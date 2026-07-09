"""Rizemind-backed Flower server for carbon FL XGBoost training."""

from __future__ import annotations

import math
import os
import time
from datetime import datetime
from logging import INFO
from pathlib import Path
from typing import cast

from flwr.common import Context, Metrics, Scalar, ndarrays_to_parameters
from flwr.common.logger import log
import numpy as np
from flwr.server import ServerApp, ServerAppComponents, ServerConfig
from flwr.server.client_manager import SimpleClientManager
from flwr.server.history import History
from flwr.server.server import Server
from rizemind.authentication.eth_account_strategy import EthAccountStrategy
from rizemind.logging.metrics_storage_strategy import (
    MetricPhases,
    MetricsStorageStrategy,
)
from rizemind.logging.mlflow.config import MLFlowConfig
from rizemind.logging.mlflow.metrics_storage import MLFLowMetricStorage
from rizemind.strategies.contribution.calculators.calculator import PlayerScore
from rizemind.strategies.contribution.shapley.decentralized.shapley_value_strategy import (
    DecentralShapleyValueStrategy as BaseDecentralShapleyValueStrategy,
)
from rizemind.strategies.contribution.shapley.shapley_value_strategy import (
    TrainerSetAggregate,
)
from rizemind.swarm.config import SwarmConfig
from rizemind.web3.config import Web3Config

from src.multiclass_fedxgb_bagging import CarbonFedXgbBagging
from src.runtime_config import (
    build_server_account_bundle,
    describe_account_source,
    load_runtime_toml_config,
)
from src.task import (
    ensure_num_class,
    load_global_test,
    load_global_validation,
    replace_keys,
    resolve_active_agencies,
    unflatten_dict,
)


def _to_bool(value: object, default: bool) -> bool:
    if value is None:
        return default
    if isinstance(value, bool):
        return value
    return str(value).strip().lower() not in {"0", "false", "off", "no"}


def _to_float(value: object, default: float) -> float:
    try:
        return float(value)
    except (TypeError, ValueError):
        return default


def _to_int(value: object, default: int) -> int:
    try:
        return int(value)
    except (TypeError, ValueError):
        return default


def _normalize_partition_type(value: object) -> str:
    return str(value).strip().lower().replace("_", "-")


class EarlyStoppingServer(Server):
    """Stop the Flower run immediately after the round that triggers early stop."""

    def __init__(self, *args, config_ref: ServerConfig | None = None, **kwargs) -> None:
        super().__init__(*args, **kwargs)
        self.config_ref = config_ref

    @staticmethod
    def _stopped_early(strategy: object) -> bool:
        return bool(getattr(strategy, "stopped_early", False))

    def _truncate_config_rounds(self, completed_round: int) -> None:
        if self.config_ref is None:
            return
        if completed_round < 0:
            completed_round = 0
        self.config_ref.num_rounds = min(self.config_ref.num_rounds, completed_round)

    def fit(self, num_rounds: int, timeout: float | None) -> tuple[History, float]:
        """Run training rounds and terminate as soon as early stop is active."""
        history = History()

        log(INFO, "[INIT]")
        self.parameters = self._get_initial_parameters(server_round=0, timeout=timeout)
        log(INFO, "Starting evaluation of initial global parameters")
        res = self.strategy.evaluate(0, parameters=self.parameters)
        if res is not None:
            log(
                INFO,
                "initial parameters (loss, other metrics): %s, %s",
                res[0],
                res[1],
            )
            history.add_loss_centralized(server_round=0, loss=res[0])
            history.add_metrics_centralized(server_round=0, metrics=res[1])
        else:
            log(INFO, "Evaluation returned no results (`None`)")

        start_time = time.perf_counter()

        for current_round in range(1, num_rounds + 1):
            if self._stopped_early(self.strategy):
                self._truncate_config_rounds(current_round - 1)
                log(
                    INFO,
                    "Early stop already active before round %s, terminating run.",
                    current_round,
                )
                break

            log(INFO, "")
            log(INFO, "[ROUND %s]", current_round)
            res_fit = self.fit_round(
                server_round=current_round,
                timeout=timeout,
            )
            if res_fit is not None:
                parameters_prime, fit_metrics, _ = res_fit
                if parameters_prime:
                    self.parameters = parameters_prime
                history.add_metrics_distributed_fit(
                    server_round=current_round,
                    metrics=fit_metrics,
                )

            res_cen = self.strategy.evaluate(current_round, parameters=self.parameters)
            if res_cen is not None:
                loss_cen, metrics_cen = res_cen
                log(
                    INFO,
                    "fit progress: (%s, %s, %s, %s)",
                    current_round,
                    loss_cen,
                    metrics_cen,
                    time.perf_counter() - start_time,
                )
                history.add_loss_centralized(server_round=current_round, loss=loss_cen)
                history.add_metrics_centralized(
                    server_round=current_round,
                    metrics=metrics_cen,
                )

            res_fed = self.evaluate_round(server_round=current_round, timeout=timeout)
            if res_fed is not None:
                loss_fed, evaluate_metrics_fed, _ = res_fed
                if loss_fed is not None:
                    history.add_loss_distributed(
                        server_round=current_round,
                        loss=loss_fed,
                    )
                    history.add_metrics_distributed(
                        server_round=current_round,
                        metrics=evaluate_metrics_fed,
                    )

            if self._stopped_early(self.strategy):
                self._truncate_config_rounds(current_round)
                log(INFO, "Early stop triggered at round %s, terminating run.", current_round)
                break

        elapsed = time.perf_counter() - start_time
        return history, elapsed


class StableMetricsStorageStrategy(MetricsStorageStrategy):
    """Retry evaluation sampling to tolerate transient post-fit client unavailability."""

    def __init__(
        self,
        *args,
        evaluate_retry_attempts: int = 5,
        evaluate_retry_delay: float = 2.0,
        **kwargs,
    ) -> None:
        super().__init__(*args, **kwargs)
        self.evaluate_retry_attempts = max(1, int(evaluate_retry_attempts))
        self.evaluate_retry_delay = max(0.0, float(evaluate_retry_delay))

    @staticmethod
    def _is_transient_client_error(exc: Exception) -> bool:
        if isinstance(exc, IndexError):
            return True
        message = str(exc).lower()
        return (
            "sampling failed" in message
            or "available clients" in message
            or "list index out of range" in message
        )

    def _retry_configure(self, phase, fn, server_round, parameters, client_manager):
        last_error: Exception | None = None
        for attempt in range(1, self.evaluate_retry_attempts + 1):
            try:
                return fn(server_round, parameters, client_manager)
            except Exception as exc:  # pragma: no cover - defensive integration guard
                if not self._is_transient_client_error(exc):
                    raise
                last_error = exc
                if attempt >= self.evaluate_retry_attempts:
                    raise
                print(
                    f"WARNING: configure_{phase} hit a transient client availability "
                    "issue; "
                    f"retrying ({attempt}/{self.evaluate_retry_attempts}) "
                    f"after {self.evaluate_retry_delay:.1f}s."
                )
                time.sleep(self.evaluate_retry_delay)
        if last_error is not None:
            raise last_error
        return []

    def configure_fit(self, server_round, parameters, client_manager):
        return self._retry_configure(
            "fit",
            super().configure_fit,
            server_round,
            parameters,
            client_manager,
        )

    def configure_evaluate(self, server_round, parameters, client_manager):
        return self._retry_configure(
            "evaluate",
            super().configure_evaluate,
            server_round,
            parameters,
            client_manager,
        )


class StableDecentralShapleyValueStrategy(BaseDecentralShapleyValueStrategy):
    """Make Rizemind reward distribution tolerant to failed coalition evaluations."""

    def __init__(self, *args, **kwargs) -> None:
        super().__init__(*args, **kwargs)
        self.last_coalition_round: int | None = None

    @staticmethod
    def _finite_or_default(value: object, default: float = 0.0) -> float:
        try:
            numeric = float(value)
        except (TypeError, ValueError):
            return default
        if not math.isfinite(numeric):
            return default
        return numeric

    def normalize_contribution_scores(
        self,
        trainers_and_contributions: list[PlayerScore],
    ) -> list[PlayerScore]:
        normalized: list[PlayerScore] = []
        for score in trainers_and_contributions:
            numeric = self._finite_or_default(score.score, 0.0)
            if numeric < 0:
                numeric = 0.0
            normalized.append(
                PlayerScore(
                    trainer_address=score.trainer_address,
                    score=numeric,
                )
            )
        return normalized

    def create_coalitions(self, server_round, results):
        # Rizemind's default store keeps prior-round coalitions unless cleared.
        # If one client fails in a later round, stale 4-player coalitions from the
        # previous round can mix with current 3-player coalitions and break the
        # Shapley weight math (negative factorial).
        self.set_aggregates.clear()
        coalitions = super().create_coalitions(server_round, results)
        self.last_coalition_round = int(server_round)
        return coalitions

    def configure_evaluate(self, server_round, parameters, client_manager):
        if getattr(self.strategy, "stopped_early", False):
            print(
                "INFO: configure_evaluate: skipping decentralized evaluation "
                "after early stop."
            )
            return []
        if self.last_coalition_round != int(server_round):
            print(
                "INFO: configure_evaluate: skipping decentralized evaluation "
                "because no fresh coalitions were created for this round."
            )
            return []
        return super().configure_evaluate(server_round, parameters, client_manager)

    def close_round(self, round_id: int) -> tuple[float, dict[str, Scalar]]:
        if self.last_coalition_round != int(round_id):
            print(
                "WARNING: aggregate_evaluate: skipping stale coalition closure "
                f"for round {round_id}; latest coalition round is "
                f"{self.last_coalition_round}."
            )
            return 1.0, {}
        coalitions = self.get_coalitions()
        player_scores = self.compute_contributions(round_id, coalitions)
        player_scores = self.normalize_contribution_scores(player_scores)

        for player_score in player_scores:
            if player_score.score == 0:
                print(
                    "WARNING: aggregate_evaluate: free rider detected! "
                    f"Trainer address: {player_score.trainer_address}, "
                    f"Score: {player_score.score}"
                )

        trainer_scores = [
            (
                player_score.trainer_address,
                self._finite_or_default(player_score.score, 0.0),
            )
            for player_score in player_scores
        ]
        distribute_tx_hash = self.swarm.distribute(trainer_scores)

        loss, metrics = self.evaluate_coalitions()
        safe_loss = self._finite_or_default(loss, 1.0)

        safe_metrics: dict[str, Scalar] = {}
        for key, value in metrics.items():
            if isinstance(value, (int, float)):
                safe_metrics[key] = self._finite_or_default(value, 0.0)
            else:
                safe_metrics[key] = value

        next_model = self.select_aggregate()
        model_score = (
            0.0
            if next_model is None
            else self._finite_or_default(self.get_coalition_score(next_model), 0.0)
        )
        total_contributions = sum(score for _address, score in trainer_scores)

        next_round_tx_hash = self.swarm.next_round(
            round_id,
            len(player_scores),
            model_score,
            total_contributions,
        )
        if hasattr(self.strategy, "record_contribution_round"):
            self.strategy.record_contribution_round(
                round_id=round_id,
                trainer_scores=trainer_scores,
                model_score=model_score,
                total_contributions=total_contributions,
                loss=safe_loss,
                metrics=safe_metrics,
                distribute_tx_hash=distribute_tx_hash,
                next_round_tx_hash=next_round_tx_hash,
            )
        if hasattr(self.strategy, "finalize_after_distributed_evaluate"):
            self.strategy.finalize_after_distributed_evaluate(
                server_round=round_id,
                loss=safe_loss,
                metrics=safe_metrics,
            )

        return safe_loss, safe_metrics


def _weighted_metrics(keys: list[str], metrics: list[tuple[int, Metrics]]) -> Metrics:
    if not metrics:
        return {}
    total_num_examples = sum(num_examples for num_examples, _ in metrics)
    if total_num_examples <= 0:
        return {}
    aggregated: dict[str, float] = {}
    for key in keys:
        weighted_sum = 0.0
        for num_examples, metric_dict in metrics:
            try:
                weighted_sum += float(metric_dict[key]) * num_examples
            except (KeyError, TypeError, ValueError):
                continue
        aggregated[key] = weighted_sum / total_num_examples
    return aggregated


def weighted_metrics(metrics: list[tuple[int, Metrics]]) -> Metrics:
    return _weighted_metrics(["accuracy", "f1_macro", "f1_weighted"], metrics)


def weighted_aggregated_coalition_metrics(
    coalitions: list[TrainerSetAggregate],
) -> dict[str, Scalar]:
    metrics: list[tuple[int, Metrics]] = []
    for coalition in coalitions:
        if not coalition._evaluation_res:
            continue
        evaluation = coalition._evaluation_res[0]
        metrics.append((evaluation.num_examples, evaluation.metrics))
    aggregated = weighted_metrics(metrics)
    return {key: float(value) for key, value in aggregated.items()}


def _resolve_artifact_dir() -> Path:
    candidates: list[Path] = []
    env_value = os.environ.get("CARBON_ARTIFACTS_DIR")
    if env_value:
        candidates.append(Path(env_value).expanduser())
    candidates.extend(
        [
            Path("/app/artifacts"),
            Path.cwd() / "artifacts",
            Path(__file__).resolve().parents[1] / "artifacts",
            Path(__file__).resolve().parents[2] / "artifacts",
        ]
    )
    for candidate in candidates:
        if candidate.exists():
            return candidate
    return candidates[0]


def _slugify(value: object) -> str:
    text = str(value).strip().lower()
    cleaned = "".join(ch if ch.isalnum() else "-" for ch in text)
    while "--" in cleaned:
        cleaned = cleaned.replace("--", "-")
    return cleaned.strip("-") or "run"


def _reserve_run_output_dir(
    artifact_root: Path,
    experiment_name: str,
    run_name: str,
) -> Path:
    export_root = artifact_root / "exports" / _slugify(experiment_name)
    export_root.mkdir(parents=True, exist_ok=True)
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    base_dir = export_root / f"{timestamp}__{_slugify(run_name)}"
    reserved_dir = base_dir
    suffix = 2
    while reserved_dir.exists():
        reserved_dir = export_root / f"{base_dir.name}_{suffix}"
        suffix += 1
    return reserved_dir


def server_fn(context: Context):
    num_rounds = int(context.run_config["num-server-rounds"])
    fraction_train = float(context.run_config.get("fraction-train", 1.0))
    fraction_evaluate = float(context.run_config.get("fraction-evaluate", 1.0))
    local_epochs = _to_int(context.run_config.get("local-epochs"), 1)

    partition_type = str(context.run_config.get("partition-type", "iid"))
    active_agencies = str(context.run_config.get("active-agencies", "all"))
    agency_test_scope = str(context.run_config.get("agency-test-scope", "selected"))
    agency_data_mode = str(context.run_config.get("agency-data-mode", "default"))
    agency_nodes_per_agency = _to_int(
        context.run_config.get("agency-nodes-per-agency"),
        1,
    )

    cfg = replace_keys(unflatten_dict(dict(context.run_config)))
    params = dict(cfg["params"])
    num_class = ensure_num_class(
        params,
        partition_type=partition_type,
        agency_data_mode=agency_data_mode,
    )

    early_stop_enabled = _to_bool(
        context.run_config.get("early-stop-enabled"),
        False,
    )
    early_stop_metric = str(
        context.run_config.get("early-stop-metric", "val_f1_macro")
    )
    early_stop_patience = _to_int(
        context.run_config.get("early-stop-patience"),
        10,
    )
    early_stop_min_delta = _to_float(
        context.run_config.get("early-stop-min-delta"),
        1e-3,
    )
    early_stop_min_rounds = _to_int(
        context.run_config.get("early-stop-min-rounds"),
        10,
    )

    min_train_nodes = _to_int(context.run_config.get("min-train-nodes"), 1)
    min_evaluate_nodes = _to_int(context.run_config.get("min-evaluate-nodes"), 1)
    min_available_nodes = _to_int(context.run_config.get("min-available-nodes"), 1)
    agency_auto_min_nodes = _to_bool(
        context.run_config.get("agency-auto-min-nodes"),
        True,
    )

    if _normalize_partition_type(partition_type) == "agency" and agency_auto_min_nodes:
        active_agency_count = len(
            resolve_active_agencies(active_agencies, agency_data_mode=agency_data_mode)
        )
        total_required_nodes = active_agency_count * max(1, agency_nodes_per_agency)
        min_train_nodes = total_required_nodes
        min_evaluate_nodes = total_required_nodes
        min_available_nodes = total_required_nodes

    dval = load_global_validation(
        partition_type=partition_type,
        active_agencies=active_agencies,
        agency_test_scope=agency_test_scope,
        agency_data_mode=agency_data_mode,
    )
    dtest = load_global_test(
        partition_type=partition_type,
        active_agencies=active_agencies,
        agency_test_scope=agency_test_scope,
        agency_data_mode=agency_data_mode,
    )

    toml_config = load_runtime_toml_config()
    num_supernodes = int(context.run_config["num-supernodes"])

    _auth_config, account, members = build_server_account_bundle(
        toml_config,
        num_supernodes=num_supernodes,
    )

    web3_config = Web3Config(**toml_config.get("tool.web3"))
    w3 = web3_config.get_web3()
    swarm_config = SwarmConfig(**toml_config.get("tool.web3.swarm"))
    swarm = swarm_config.get_or_deploy(deployer=account, trainers=members, w3=w3)
    print(f"INFO: aggregator address: {account.address}")
    print(f"INFO: swarm contract address: {swarm.address}")

    mlflow_config = MLFlowConfig(**toml_config.get("tool.mlflow.config"))
    output_dir = _reserve_run_output_dir(
        artifact_root=_resolve_artifact_dir(),
        experiment_name=mlflow_config.experiment_name,
        run_name=mlflow_config.run_name,
    )
    print(f"INFO: reserved run export directory: {output_dir}")

    strategy = CarbonFedXgbBagging(
        params=params,
        dval=dval,
        dtest=dtest,
        num_class=num_class,
        output_dir=output_dir,
        experiment_name=mlflow_config.experiment_name,
        run_name=mlflow_config.run_name,
        partition_type=partition_type,
        active_agencies=active_agencies,
        agency_test_scope=agency_test_scope,
        agency_data_mode=agency_data_mode,
        agency_nodes_per_agency=agency_nodes_per_agency,
        num_rounds=num_rounds,
        local_epochs=local_epochs,
        early_stop_enabled=early_stop_enabled,
        early_stop_metric=early_stop_metric,
        early_stop_patience=early_stop_patience,
        early_stop_min_delta=early_stop_min_delta,
        early_stop_min_rounds=early_stop_min_rounds,
        fraction_fit=fraction_train,
        fraction_evaluate=fraction_evaluate,
        min_fit_clients=min_train_nodes,
        min_evaluate_clients=min_evaluate_nodes,
        min_available_clients=min_available_nodes,
        evaluate_metrics_aggregation_fn=weighted_metrics,
        initial_parameters=ndarrays_to_parameters([np.array([], dtype=np.uint8)]),
    )
    strategy.set_rizemind_audit_metadata(
        {
            "account_source": describe_account_source(toml_config),
            "aggregator_address": account.address,
            "trainer_addresses": members,
            "swarm_address": swarm.address,
            "web3_url": str(web3_config.url) if web3_config.url is not None else None,
            "num_supernodes": int(num_supernodes),
        }
    )

    shapley_strategy = StableDecentralShapleyValueStrategy(
        strategy,
        swarm,
        aggregate_coalition_metrics_fn=weighted_aggregated_coalition_metrics,
    )
    auth_strategy = EthAccountStrategy(shapley_strategy, swarm, account)

    mlflow_metrics_storage = MLFLowMetricStorage(
        experiment_name=mlflow_config.experiment_name,
        run_name=mlflow_config.run_name,
        mlflow_uri=mlflow_config.mlflow_uri,
    )
    metrics_storage_strategy = StableMetricsStorageStrategy(
        strategy=auth_strategy,
        metrics_storage=mlflow_metrics_storage,
        enabled_metric_phases=[MetricPhases.AGGREGATE_EVALUATE],
        save_best_model=False,
        evaluate_retry_attempts=6,
        evaluate_retry_delay=2.0,
    )

    config = ServerConfig(num_rounds=num_rounds)
    server = EarlyStoppingServer(
        client_manager=SimpleClientManager(),
        strategy=metrics_storage_strategy,
        config_ref=config,
    )
    return ServerAppComponents(server=server, config=config)


app = ServerApp(server_fn=server_fn)
