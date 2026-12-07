"""V7-specific server using the existing Rizemind authentication/Shapley stack."""

from __future__ import annotations

import time
from pathlib import Path

import numpy as np
from flwr.common import ndarrays_to_parameters
from flwr.server import ServerAppComponents, ServerConfig
from flwr.server.client_manager import SimpleClientManager
from rizemind.swarm.config import SwarmConfig
from rizemind.web3.config import Web3Config

from src.multiclass_fedxgb_bagging import CarbonFedXgbBagging
from src.observability import phase
from src.partial_results import checkpoint
from src.server import StableDecentralShapleyValueStrategy
from src.task import decompress_model_bytes, ndarray_to_model_payload
from src.v7_bundle import from_run_config, sha, write


class V7Strategy(CarbonFedXgbBagging):
    """Exact V7 ordering and stopping; final-test evaluation is a separate gate."""

    def __init__(self, *, bundle, **kwargs):
        self.bundle = bundle
        self.training_started = time.perf_counter()
        self.round_times = []
        super().__init__(**kwargs)

    def configure_fit(self, server_round, parameters, client_manager):
        self.round_start = time.perf_counter()
        checkpoint(self, server_round, "fit_dispatch")
        if hasattr(self, "audit_w3"):
            response = self.audit_w3.provider.make_request(
                "audit_setRound", [server_round]
            )
            if response.get("error"):
                raise RuntimeError("Could not tag blockchain round")
        return super().configure_fit(server_round, parameters, client_manager)

    @phase("aggregation")
    def aggregate_fit(self, server_round, results, failures):
        ids = [int(res.metrics["partition_id"]) for _, res in results]
        if failures or sorted(ids) != [0, 1, 2]:
            checkpoint(
                self, server_round, "missing_agency_updates", "failed", "ValueError"
            )
            raise ValueError(
                "V7 requires exactly one successful update from each agency"
            )
        started = time.perf_counter()
        aggregated = super().aggregate_fit(
            server_round,
            sorted(results, key=lambda pair: int(pair[1].metrics["partition_id"])),
            failures,
        )
        self.last_compute = {
            "aggregation_seconds": time.perf_counter() - started,
            "client_fit_seconds_sum": sum(
                float(res.metrics.get("fit_compute_seconds", 0)) for _, res in results
            ),
            "client_fit_seconds_max": max(
                float(res.metrics.get("fit_compute_seconds", 0)) for _, res in results
            ),
        }
        checkpoint(self, server_round, "aggregation_completed")
        return aggregated

    def _record_central_validation_state(
        self, *, server_round, loss, metrics, model_bytes
    ):
        if server_round <= 0:
            return
        score = float(metrics["val_f1_macro"])
        self.history.append({"round": server_round, "loss_aggregated": loss, **metrics})
        if score > self.best_score + 1e-12:
            self.best_score, self.best_round, self.best_model, self.no_improve = (
                score,
                server_round,
                model_bytes,
                0,
            )
        else:
            self.no_improve += 1
        self.stopped_early = (
            server_round >= self.early_stop_min_rounds
            and self.no_improve >= self.early_stop_patience
        )
        self.round_times.append(
            {
                "round": server_round,
                "fit_and_central_validation_seconds": time.perf_counter()
                - getattr(self, "round_start", self.training_started),
                **getattr(self, "last_compute", {}),
            }
        )
        checkpoint(self, server_round, "human_validation_completed")

    def _write_outputs(self, latest_model):
        import xgboost as xgb

        from src.task import evaluate_booster

        if not self.best_model:
            raise ValueError("No validation-selected model")
        self.output_dir.mkdir(parents=True, exist_ok=True)
        model = xgb.Booster(params=self.params)
        model.load_model(bytearray(self.best_model))
        model.save_model(self.output_dir / "candidate_model.json")
        write(
            self.output_dir / "frozen_configuration.json",
            {
                "artifact_schema_version": "1.0",
                "model_path": str((self.output_dir / "candidate_model.json").resolve()),
                "model_family": "federated_xgboost",
                "scenario": "cadt_augmented_federated",
                "trial_config": {"run_config": self.bundle.config},
                "selected_validation_metrics": {"val_f1_macro": self.best_score},
                "status": "frozen",
                "seed": self.bundle.manifest["seed"],
                "model_sha256": sha(self.output_dir / "candidate_model.json"),
                "input_manifest_sha256": sha(self.bundle.root / "manifest.json"),
                "resolved_run_config": self.bundle.config,
                "best_round": self.best_round,
                "completed_rounds": self.rounds_completed,
                "final_test_evaluated": False,
            },
        )
        write(
            self.output_dir / "validation_metrics.json",
            evaluate_booster(model, self.dval, 3),
        )
        write(self.output_dir / "history.json", self.history)
        write(self.output_dir / "round_times.json", self.round_times)
        write(self.output_dir / "blockchain_audit.json", self.rizemind_audit_metadata)
        from src.comparison import versions

        write(self.output_dir / "runtime_versions.json", versions())
        write(self.output_dir / "contributions.json", self.contribution_history)
        write(
            self.output_dir / "training_complete.json",
            {
                "best_round": self.best_round,
                "completed_rounds": self.rounds_completed,
                "training_wall_seconds": time.perf_counter() - self.training_started,
            },
        )
        self.finalized = True


class V7Shapley(StableDecentralShapleyValueStrategy):
    @phase("contribution_scoring")
    def compute_contributions(self, *args, **kwargs):
        return super().compute_contributions(*args, **kwargs)

    def configure_evaluate(self, server_round, parameters, client_manager):
        checkpoint(
            getattr(self, "strategy", None), server_round, "coalition_evaluation"
        )
        available = client_manager.num_available()
        if available != 3:
            raise RuntimeError(
                f"V7 round {server_round}: coalition evaluation requires three authenticated agencies; "
                f"got {available}. Inspect model/authentication for failure stages."
            )
        self.coalition_start = time.perf_counter()
        # Close the stopping round on-chain too; only the NEXT fit is suppressed.
        if self.last_coalition_round != int(server_round):
            raise ValueError("Missing current-round coalitions")
        from rizemind.strategies.contribution.shapley.decentralized.shapley_value_strategy import (
            DecentralShapleyValueStrategy,
        )

        return DecentralShapleyValueStrategy.configure_evaluate(
            self, server_round, parameters, client_manager
        )

    @phase("contribution_close")
    def aggregate_evaluate(self, server_round, results, failures):
        if failures:
            checkpoint(
                getattr(self, "strategy", None),
                server_round,
                "incomplete_coalition_evaluation",
                "failed",
                "ValueError",
            )
            raise ValueError(
                "Incomplete coalition evaluation; benchmark cannot be marked complete"
            )
        checkpoint(self.strategy, server_round, "contribution_and_chain_closure")
        try:
            result = super().aggregate_evaluate(server_round, results, failures)
        except BaseException as exc:
            checkpoint(
                self.strategy,
                server_round,
                "contribution_and_chain_closure",
                "failed",
                type(exc).__name__,
            )
            raise
        if self.strategy.round_times:
            self.strategy.round_times[-1].update(
                total_round_seconds=time.perf_counter() - self.strategy.round_start,
                coalition_evaluation_and_chain_close_seconds=time.perf_counter()
                - self.coalition_start,
            )
        if self.strategy.finalized:
            write(
                self.strategy.output_dir / "round_times.json", self.strategy.round_times
            )
        checkpoint(self.strategy, server_round, "round_closed", "complete")
        return result

    def configure_fit(self, server_round, parameters, client_manager):
        # The best Shapley coalition is for attribution only. V7 trains all agencies.
        self.last_round_parameters = parameters
        return self.strategy.configure_fit(server_round, parameters, client_manager)

    def create_coalitions(self, server_round, results):
        # Rizemind invokes aggregate_fit on EVERY subset. Use a pure temporary
        # aggregate so coalition evaluation cannot mutate the training model.
        strategy = self.strategy
        original = strategy.aggregate_fit
        previous = strategy.global_model

        def coalition_fit(round_id, subset, failures):
            from flwr.common import parameters_to_ndarrays

            from src.multiclass_fedxgb_bagging import _aggregate_multiclass_bagging
            from src.task import compress_model_bytes, model_payload_to_ndarray

            raw = previous
            for _, result in sorted(
                subset, key=lambda pair: int(pair[1].metrics["partition_id"])
            ):
                for array in parameters_to_ndarrays(result.parameters):
                    raw = _aggregate_multiclass_bagging(
                        raw, decompress_model_bytes(ndarray_to_model_payload(array))
                    )
            return ndarrays_to_parameters(
                [model_payload_to_ndarray(compress_model_bytes(raw))]
            ), {}

        strategy.aggregate_fit = coalition_fit
        try:
            return super().create_coalitions(server_round, results)
        finally:
            strategy.aggregate_fit = original


def server_components(context):
    # Imported lazily to keep the normal module import cycle acyclic.
    from src import server as existing
    from src.networks import profile
    from src.runtime_config import build_server_account_bundle, load_runtime_toml_config

    bundle = from_run_config(context.run_config)
    policy = bundle.manifest["stopping"]
    if int(context.run_config["num-supernodes"]) != 3:
        raise ValueError("V7 requires three clients")
    toml = load_runtime_toml_config(run_config=context.run_config)
    _, account, members = build_server_account_bundle(toml, num_supernodes=3)
    w3 = Web3Config(**toml.get("tool.web3")).get_web3()
    network = profile(str(context.run_config["rizemind-network"]))
    if int(w3.eth.chain_id) != network["chain_id"]:
        raise ValueError("Wrong network")
    swarm = existing._get_or_deploy_swarm(
        swarm_config=SwarmConfig(**toml.get("tool.web3.swarm")),
        account=account,
        members=members,
        w3=w3,
    )
    output = Path(str(context.run_config["v7-output-root"])) / "model"
    rounds = int(context.run_config.get("v7-smoke-rounds", 0)) or int(
        bundle.config["comparison-cycles"]
    )
    strategy = V7Strategy(
        bundle=bundle,
        params=dict(bundle.params),
        dval=bundle.validation(),
        dtest=None,
        num_class=3,
        output_dir=output,
        experiment_name="v7_blockchain_comparison",
        run_name=str(context.run_config["v7-run-id"]),
        partition_type="agency",
        active_agencies="calyx,bezero,sylvera",
        agency_test_scope="all",
        agency_data_mode="v7",
        agency_nodes_per_agency=1,
        num_rounds=rounds,
        local_epochs=int(bundle.config["local-boosting-rounds"]),
        early_stop_enabled=True,
        early_stop_metric="val_f1_macro",
        early_stop_patience=policy["patience"],
        early_stop_min_delta=1e-12,
        early_stop_min_rounds=policy["minimum_cycles"],
        fraction_fit=1.0,
        fraction_evaluate=1.0,
        min_fit_clients=3,
        min_evaluate_clients=3,
        min_available_clients=3,
        accept_failures=False,
        evaluate_metrics_aggregation_fn=existing.weighted_metrics,
        initial_parameters=ndarrays_to_parameters([np.array([], dtype=np.uint8)]),
    )
    strategy.set_rizemind_audit_metadata(
        {
            "network": network["name"],
            "chain_id": network["chain_id"],
            "swarm_address": swarm.address,
            "aggregator_address": account.address,
            "trainer_addresses": members,
        }
    )
    strategy.audit_w3 = w3
    wrapped = V7Shapley(
        strategy,
        swarm,
        aggregate_coalition_metrics_fn=existing.weighted_aggregated_coalition_metrics,
    )
    wrapped = existing.StableEthAccountStrategy(wrapped, swarm, account)
    round_timeout = float(context.run_config.get("v7-round-timeout", 300))
    if not np.isfinite(round_timeout) or round_timeout <= 0:
        raise ValueError("V7 round timeout must be finite and positive")
    config = ServerConfig(num_rounds=rounds, round_timeout=round_timeout)
    return ServerAppComponents(
        server=existing.EarlyStoppingServer(
            client_manager=SimpleClientManager(), strategy=wrapped, config_ref=config
        ),
        config=config,
    )
