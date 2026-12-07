"""Rizemind-backed Flower server for carbon FL XGBoost training."""

from __future__ import annotations

import math
import os
import time
from concurrent.futures import ThreadPoolExecutor
from logging import INFO
from typing import cast

from eth_account.signers.base import BaseAccount
from eth_account.types import TransactionDictType
from flwr.common import Context, Metrics, Scalar
from flwr.common.logger import log
from flwr.server import ServerApp, ServerConfig
from flwr.server.history import History
from flwr.server.server import Server
from hexbytes import HexBytes
from rizemind.authentication.authenticated_client_manager import (
    AuthenticatedClientManager,
)
from rizemind.authentication.eth_account_strategy import EthAccountStrategy
from rizemind.authentication.notary.model.config import prepare_model_notary_config
from rizemind.authentication.notary.model.model_signature import (
    hash_parameters,
    sign_parameters_model,
)
from rizemind.contracts.swarm.constants import (
    CONTRIBUTION_DECIMALS,
    MODEL_SCORE_DECIMALS,
)
from rizemind.contracts.swarm.swarm_v1.swarm_v1_factory import (
    SwarmV1Factory,
)
from rizemind.contracts.swarm.swarm_v1.swarm_v1_factory import (
    abi as swarm_v1_factory_abi,
)
from rizemind.logging.metrics_storage_strategy import (
    MetricsStorageStrategy,
)
from rizemind.strategies.contribution.calculators.calculator import PlayerScore
from rizemind.strategies.contribution.shapley.decentralized.shapley_value_strategy import (
    DecentralShapleyValueStrategy as BaseDecentralShapleyValueStrategy,
)
from rizemind.strategies.contribution.shapley.shapley_value_strategy import (
    TrainerSetAggregate,
)
from rizemind.swarm.config import SwarmConfig
from rizemind.swarm.swarm import Swarm
from web3 import Web3
from web3.exceptions import BadFunctionCallOutput, Web3RPCError

from src.authentication import AuditedCanTrainCriterion as CanTrainCriterion
from src.observability import phase

SWARM_READY_ATTEMPTS = 20
SWARM_READY_DELAY_SECONDS = 3.0
CHAIN_TX_RETRY_ATTEMPTS = 4
CHAIN_TX_RETRY_DELAY_SECONDS = 3.0
ARC_TESTNET_CHAIN_ID = 5_042_002
ARC_TESTNET_MIN_MAX_FEE_PER_GAS_WEI = 20_000_000_000
ARC_TESTNET_MIN_PRIORITY_FEE_PER_GAS_WEI = 1_000_000_000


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


def _wait_for_swarm_readiness(
    *,
    w3: Web3,
    address: str,
    account,
    attempts: int = SWARM_READY_ATTEMPTS,
    delay_seconds: float = SWARM_READY_DELAY_SECONDS,
) -> Swarm:
    swarm_address = Web3.to_checksum_address(address)
    last_error: Exception | None = None

    for attempt in range(1, attempts + 1):
        code = w3.eth.get_code(swarm_address)
        if len(code) == 0:
            print(
                "WARNING: deployed swarm address has no bytecode yet; "
                f"retrying ({attempt}/{attempts}) after {delay_seconds:.1f}s. "
                f"Address: {swarm_address}"
            )
            if attempt < attempts:
                time.sleep(delay_seconds)
            continue

        try:
            swarm = Swarm(w3=w3, address=swarm_address, account=account)
            domain = swarm.get_eip712_domain()
            print(
                "INFO: swarm contract is readable. "
                f"Address: {swarm_address}, version: {domain.version}"
            )
            return swarm
        except BadFunctionCallOutput as exc:
            last_error = exc
            print(
                "WARNING: deployed swarm address is not readable yet; "
                f"retrying ({attempt}/{attempts}) after {delay_seconds:.1f}s. "
                f"Address: {swarm_address}"
            )
        except Exception as exc:  # pragma: no cover - defensive chain integration
            last_error = exc
            print(
                "WARNING: deployed swarm contract is not ready yet; "
                f"retrying ({attempt}/{attempts}) after {delay_seconds:.1f}s. "
                f"Address: {swarm_address}, error: {type(exc).__name__}: {exc}"
            )

        if attempt < attempts:
            time.sleep(delay_seconds)

    raise RuntimeError(
        "Timed out while waiting for the deployed swarm contract to become "
        f"readable at {swarm_address}."
    ) from last_error


def _get_or_deploy_swarm(
    *, swarm_config: SwarmConfig, account, members, w3: Web3
) -> Swarm:
    if swarm_config.factory_v1 is None:
        return swarm_config.get(account=account, w3=w3)

    factory = SwarmV1Factory(swarm_config.factory_v1)
    deployment = _deploy_swarm_via_factory(
        factory=factory,
        deployer=account,
        member_addresses=members,
        w3=w3,
    )
    print(f"INFO: swarm deployment returned address: {deployment.address}")
    return _wait_for_swarm_readiness(
        w3=w3,
        address=deployment.address,
        account=account,
    )


def _is_replacement_underpriced(exc: BaseException) -> bool:
    return "replacement transaction underpriced" in str(exc).lower()


def _bump_transaction_fees(
    tx: dict[str, object],
    *,
    multiplier: float,
) -> dict[str, object]:
    bumped = dict(tx)
    for key in ("gasPrice", "maxFeePerGas", "maxPriorityFeePerGas"):
        value = bumped.get(key)
        if isinstance(value, int):
            bumped[key] = max(value + 1, int(value * multiplier))
    return bumped


def _is_arc_testnet_chain(w3: Web3) -> bool:
    try:
        return int(w3.eth.chain_id) == ARC_TESTNET_CHAIN_ID
    except Exception:  # pragma: no cover - defensive provider guard
        return False


def _apply_network_fee_overrides(
    tx: dict[str, object],
    *,
    w3: Web3,
) -> dict[str, object]:
    adjusted = dict(tx)
    if int(w3.eth.chain_id) == 296:
        # Web3's inferred EIP-1559 defaults can use a tiny relay block base fee
        # (observed maxFeePerGas=196) instead of Hedera's actual gas quote.
        # Use the relay's fresh legacy quote for each newly signed transaction.
        price = int(w3.eth.gas_price)
        if price <= 0:
            raise ValueError("Hedera RPC returned an invalid gas price")
        for key in ("maxFeePerGas", "maxPriorityFeePerGas", "type", "accessList"):
            adjusted.pop(key, None)
        adjusted["gasPrice"] = price
        return adjusted
    if not _is_arc_testnet_chain(w3):
        return adjusted

    if isinstance(adjusted.get("gasPrice"), int):
        adjusted["gasPrice"] = max(
            int(adjusted["gasPrice"]),
            ARC_TESTNET_MIN_MAX_FEE_PER_GAS_WEI,
        )
        return adjusted

    current_max_fee = adjusted.get("maxFeePerGas")
    current_priority_fee = adjusted.get("maxPriorityFeePerGas")
    adjusted["maxFeePerGas"] = max(
        int(current_max_fee) if isinstance(current_max_fee, int) else 0,
        ARC_TESTNET_MIN_MAX_FEE_PER_GAS_WEI,
    )
    adjusted["maxPriorityFeePerGas"] = max(
        int(current_priority_fee) if isinstance(current_priority_fee, int) else 0,
        ARC_TESTNET_MIN_PRIORITY_FEE_PER_GAS_WEI,
    )
    return adjusted


@phase("transaction_submission")
def _submit_contract_transaction_receipt(
    *,
    contract_fn,
    account: BaseAccount,
    w3: Web3,
    label: str,
    max_attempts: int = CHAIN_TX_RETRY_ATTEMPTS,
    retry_delay_seconds: float = CHAIN_TX_RETRY_DELAY_SECONDS,
) -> tuple[HexBytes, dict]:
    last_error: BaseException | None = None

    for attempt in range(1, max_attempts + 1):
        signed_tx = _prepare_signed_transaction(contract_fn, account, w3, attempt)
        try:
            tx_hash = w3.eth.send_raw_transaction(signed_tx.raw_transaction)
            tx_receipt = w3.eth.wait_for_transaction_receipt(tx_hash)
            assert tx_receipt["status"] != 0, f"{label} returned an error"
            return tx_hash, tx_receipt
        except Web3RPCError as exc:
            last_error = exc
            if not _is_replacement_underpriced(exc) or attempt >= max_attempts:
                raise
            print(
                f"WARNING: {label}: replacement transaction underpriced; "
                f"retrying ({attempt}/{max_attempts}) after "
                f"{retry_delay_seconds:.1f}s."
            )
            time.sleep(retry_delay_seconds)

    raise RuntimeError(f"{label} failed after {max_attempts} attempts.") from last_error


@phase("transaction_preparation")
def _prepare_signed_transaction(contract_fn, account, w3, attempt):
    nonce = w3.eth.get_transaction_count(account.address, "pending")
    tx = contract_fn.build_transaction({"from": account.address, "nonce": nonce})
    tx = _apply_network_fee_overrides(tx, w3=w3)
    if attempt > 1:
        tx = _bump_transaction_fees(tx, multiplier=1.0 + (0.15 * attempt))
        tx = _apply_network_fee_overrides(tx, w3=w3)
    return account.sign_transaction(cast(TransactionDictType, tx))


def _submit_contract_transaction(
    *,
    contract_fn,
    account: BaseAccount,
    w3: Web3,
    label: str,
    max_attempts: int = CHAIN_TX_RETRY_ATTEMPTS,
    retry_delay_seconds: float = CHAIN_TX_RETRY_DELAY_SECONDS,
) -> HexBytes:
    tx_hash, _receipt = _submit_contract_transaction_receipt(
        contract_fn=contract_fn,
        account=account,
        w3=w3,
        label=label,
        max_attempts=max_attempts,
        retry_delay_seconds=retry_delay_seconds,
    )
    return tx_hash


def _deploy_swarm_via_factory(
    *,
    factory: SwarmV1Factory,
    deployer: BaseAccount,
    member_addresses: list[str],
    w3: Web3,
):
    factory_meta = factory.config.get_factory_deployment(w3.eth.chain_id)
    factory_contract = w3.eth.contract(
        abi=swarm_v1_factory_abi,
        address=factory_meta.address_as_bytes(),
    )
    log(INFO, "Web3 swarm contract address: %s", factory_meta.address)

    trainer_selector_params = factory.config.trainer_selector.get_selector_params()
    evaluator_selector_params = factory.config.evaluator_selector.get_selector_params()
    salt = os.urandom(32)
    swarm_params = {
        "swarm": {
            "name": factory.config.name,
            "symbol": factory.config.ticker,
            "aggregator": deployer.address,
            "trainers": member_addresses,
        },
        "trainerSelector": {
            "id": trainer_selector_params.id,
            "initData": trainer_selector_params.init_data,
        },
        "evaluatorSelector": {
            "id": evaluator_selector_params.id,
            "initData": evaluator_selector_params.init_data,
        },
    }

    tx_hash, tx_receipt = _submit_contract_transaction_receipt(
        contract_fn=factory_contract.functions.createSwarm(salt, swarm_params),
        account=deployer,
        w3=w3,
        label="createSwarm",
    )
    logs = factory_contract.events.ContractCreated().process_receipt(tx_receipt)
    assert len(logs) == 1, "no events discovered, factory might not be deployed"
    proxy_address = Web3.to_checksum_address(logs[0]["args"]["proxyAddress"])
    print(f"INFO: createSwarm transaction hash: {tx_hash.to_0x_hex()}")
    return type(factory_meta)(address=proxy_address)


def _safe_swarm_distribute(
    swarm: Swarm,
    *,
    trainer_scores: list[tuple[str, float]],
) -> str:
    account = swarm.swarm.get_account()
    trainers = [trainer for trainer, _ in trainer_scores]
    contributions = [
        int(contribution * 10**CONTRIBUTION_DECIMALS)
        for _, contribution in trainer_scores
    ]
    tx_hash = _submit_contract_transaction(
        contract_fn=swarm.swarm.contract.functions.distribute(trainers, contributions),
        account=account,
        w3=swarm.w3,
        label="distribute",
    )
    log(INFO, "distribute: trainers rewards distributed:")
    log(INFO, "Reward (Address, Value):")
    for trainer, contribution in zip(trainers, contributions):
        log(INFO, "\t(%s, %s)", trainer, contribution)
    return tx_hash.to_0x_hex()


def _safe_swarm_next_round(
    swarm: Swarm,
    *,
    round_id: int,
    n_trainers: int,
    model_score: float,
    total_contributions: float,
) -> str:
    training = swarm.training
    account = training.get_account()
    round_summary_data: tuple[int, int, int, int] = (
        round_id,
        n_trainers,
        math.floor(model_score * 10**MODEL_SCORE_DECIMALS),
        math.floor(total_contributions * 10**CONTRIBUTION_DECIMALS),
    )
    tx_hash = _submit_contract_transaction(
        contract_fn=training.contract.functions.nextRound(round_summary_data),
        account=account,
        w3=training.w3,
        label="nextRound",
    )
    return tx_hash.to_0x_hex()


class FilteredAuthenticatedClientManager(AuthenticatedClientManager):
    """Authenticate once per proxy per phase, never across rounds or phases.

    Flower calls num_available repeatedly while sampling. Each signed challenge
    is a remote ClientApp invocation, so repeating it here is very expensive.
    Fit and evaluation construct separate managers and fresh challenges.
    """

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self._decisions = {}
        self.observations = {}

    @phase("authentication")
    def _authorized(self):
        clients = sorted(self._base.all().values(), key=lambda client: client.cid)
        pending = [
            c for c in clients if self._decisions.get(c.cid, (None,))[0] is not c
        ]
        if pending:
            criterion = CanTrainCriterion(self.round_id, self.swarm)

            def check(client):
                try:
                    return bool(criterion.select(client))
                except Exception:
                    # Authentication failures must never admit a client.
                    return False

            with ThreadPoolExecutor(max_workers=min(3, len(pending))) as pool:
                for client, allowed in zip(pending, pool.map(check, pending)):
                    self._decisions[client.cid] = (client, allowed)
            observations = getattr(criterion, "observations", {})
            if isinstance(observations, dict):
                self.observations.update(observations)
        return [c for c in clients if self._decisions[c.cid] == (c, True)]

    def num_available(self) -> int:
        return len(self._authorized())

    def sample(self, num_clients, min_num_clients=None, criterion=None):
        clients = self._authorized()
        minimum = num_clients if min_num_clients is None else min_num_clients
        if len(clients) < minimum:
            raise RuntimeError(
                f"Only {len(clients)} authenticated clients; need {minimum}"
            )
        if criterion is not None:
            clients = [client for client in clients if criterion.select(client)]
        if len(clients) < num_clients:
            raise RuntimeError(
                "Insufficient authenticated clients matching sampling criterion"
            )
        return clients[:num_clients]


class StableEthAccountStrategy(EthAccountStrategy):
    """Use authenticated client counts when sampling fit/evaluate participants."""

    account: BaseAccount
    strat: object

    def configure_fit(self, server_round, parameters, client_manager):
        started = time.perf_counter()
        print(f"INFO: round {server_round}: authenticating fit clients", flush=True)
        auth_cm = FilteredAuthenticatedClientManager(
            client_manager, server_round, self.swarm
        )
        authenticated_clients = auth_cm.num_available()
        self._write_authentication_audit(server_round, "fit", auth_cm)
        raw_clients = client_manager.num_available()
        print(
            "INFO: authenticated fit clients: "
            f"{authenticated_clients} / raw connected clients: {raw_clients}; "
            f"authentication seconds: {time.perf_counter() - started:.3f}",
            flush=True,
        )
        client_instructions = self.strat.configure_fit(
            server_round, parameters, auth_cm
        )
        domain = self.swarm.get_eip712_domain()
        for _, fit_ins in client_instructions:
            signature = sign_parameters_model(
                account=self.account,
                domain=domain,
                parameters=fit_ins.parameters,
                round=server_round,
            )
            notary_config = prepare_model_notary_config(
                round_id=server_round,
                domain=domain,
                signature=signature,
                model_hash=hash_parameters(fit_ins.parameters),
            )
            fit_ins.config = fit_ins.config | notary_config
        return client_instructions

    def configure_evaluate(self, server_round, parameters, client_manager):
        started = time.perf_counter()
        print(
            f"INFO: round {server_round}: authenticating evaluation clients", flush=True
        )
        auth_cm = FilteredAuthenticatedClientManager(
            client_manager, server_round, self.swarm
        )
        authenticated_clients = auth_cm.num_available()
        self._write_authentication_audit(server_round, "evaluate", auth_cm)
        raw_clients = client_manager.num_available()
        print(
            "INFO: authenticated evaluate clients: "
            f"{authenticated_clients} / raw connected clients: {raw_clients}; "
            f"authentication seconds: {time.perf_counter() - started:.3f}",
            flush=True,
        )
        return self.strat.configure_evaluate(server_round, parameters, auth_cm)

    def _write_authentication_audit(self, server_round, phase, manager):
        from src.v7_bundle import write

        for candidate in EarlyStoppingServer._iter_strategy_chain(self.strat):
            if hasattr(candidate, "bundle") and hasattr(candidate, "output_dir"):
                directory = candidate.output_dir / "authentication"
                directory.mkdir(parents=True, exist_ok=True)
                write(
                    directory / f"round_{server_round:03d}_{phase}.json",
                    manager.observations,
                )
                break


class EarlyStoppingServer(Server):
    """Stop the Flower run immediately after the round that triggers early stop."""

    def __init__(self, *args, config_ref: ServerConfig | None = None, **kwargs) -> None:
        super().__init__(*args, **kwargs)
        self.config_ref = config_ref

    @staticmethod
    def _iter_strategy_chain(strategy: object):
        seen: set[int] = set()
        current = strategy
        while current is not None and id(current) not in seen:
            seen.add(id(current))
            yield current
            next_strategy = getattr(current, "strategy", None)
            if next_strategy is None:
                next_strategy = getattr(current, "strat", None)
            current = next_strategy

    @classmethod
    def _stopped_early(cls, strategy: object) -> bool:
        return any(
            bool(getattr(candidate, "stopped_early", False))
            for candidate in cls._iter_strategy_chain(strategy)
        )

    @classmethod
    def _finalize_if_ready(cls, strategy: object, server_round: int) -> None:
        for candidate in cls._iter_strategy_chain(strategy):
            hook = getattr(candidate, "finalize_if_ready", None)
            if callable(hook):
                hook(server_round=server_round)
                return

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

            self._finalize_if_ready(self.strategy, current_round)

            if self._stopped_early(self.strategy):
                self._truncate_config_rounds(current_round)
                log(
                    INFO,
                    "Early stop triggered at round %s, terminating run.",
                    current_round,
                )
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
        self.last_swarm_round: int | None = None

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
        current_round_fn = getattr(self.swarm, "current_round", None)
        if callable(current_round_fn):
            self.last_swarm_round = int(current_round_fn())
        else:
            self.last_swarm_round = int(server_round)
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

    def evaluate(self, server_round, parameters):
        # Keep Rizemind's decentralized contribution evaluation in
        # `aggregate_evaluate`, but forward Flower's centralized validation hook
        # to the wrapped FL strategy so best-model selection and early stop work.
        evaluate_fn = getattr(self.strategy, "evaluate", None)
        if not callable(evaluate_fn):
            return None
        return evaluate_fn(server_round, parameters)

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
        distribute_tx_hash = _safe_swarm_distribute(
            self.swarm,
            trainer_scores=trainer_scores,
        )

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

        swarm_round_id = (
            int(self.last_swarm_round)
            if self.last_swarm_round is not None
            else int(round_id)
        )
        if swarm_round_id != int(round_id):
            print(
                "WARNING: aggregate_evaluate: swarm round drift detected; "
                f"using chain round {swarm_round_id} for Flower round {round_id}."
            )

        next_round_tx_hash = _safe_swarm_next_round(
            self.swarm,
            round_id=swarm_round_id,
            n_trainers=len(player_scores),
            model_score=model_score,
            total_contributions=total_contributions,
        )
        if hasattr(self.strategy, "record_contribution_round"):
            self.strategy.record_contribution_round(
                round_id=round_id,
                swarm_round_id=swarm_round_id,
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


def server_fn(context: Context):
    from src.v7_runtime import server_components

    return server_components(context)


app = ServerApp(server_fn=server_fn)
