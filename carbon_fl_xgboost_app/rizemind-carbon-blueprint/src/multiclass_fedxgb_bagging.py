"""FedXgbBagging variant that correctly appends multiclass XGBoost updates."""

from __future__ import annotations

import csv
import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import xgboost as xgb
from flwr.common import Metrics, Parameters, Scalar, ndarrays_to_parameters, parameters_to_ndarrays
from flwr.server.client_proxy import ClientProxy
from flwr.server.strategy import FedXgbBagging
from flwr.server.strategy.aggregate import weighted_loss_avg
from flwr.common import EvaluateRes

from src.task import (
    compress_model_bytes,
    decompress_model_bytes,
    evaluate_booster,
    model_payload_to_ndarray,
    ndarray_to_model_payload,
)


def _aggregate_multiclass_bagging(
    bst_prev_org: bytes | None,
    bst_curr_org: bytes,
) -> bytes:
    """Append all trees and iteration pointers from a client XGBoost update."""
    if not bst_prev_org:
        return bst_curr_org

    bst_prev = json.loads(bytearray(bst_prev_org))
    bst_curr = json.loads(bytearray(bst_curr_org))

    prev_model = bst_prev["learner"]["gradient_booster"]["model"]
    curr_model = bst_curr["learner"]["gradient_booster"]["model"]

    prev_num_trees = int(prev_model["gbtree_model_param"]["num_trees"])
    curr_num_trees = int(curr_model["gbtree_model_param"]["num_trees"])

    curr_trees = curr_model["trees"]
    curr_tree_info = curr_model.get("tree_info", [])
    curr_indptr = curr_model["iteration_indptr"]

    if len(curr_trees) != curr_num_trees:
        raise ValueError(
            "Inconsistent XGBoost update: "
            f"num_trees={curr_num_trees}, actual_trees={len(curr_trees)}"
        )

    for offset, tree in enumerate(curr_trees):
        tree["id"] = prev_num_trees + offset
        prev_model["trees"].append(tree)

    if curr_tree_info:
        prev_model["tree_info"].extend(curr_tree_info)
    else:
        prev_model["tree_info"].extend([0] * curr_num_trees)

    prev_last = int(prev_model["iteration_indptr"][-1])
    for curr_ptr in curr_indptr[1:]:
        prev_model["iteration_indptr"].append(prev_last + int(curr_ptr))

    prev_model["gbtree_model_param"]["num_trees"] = str(
        prev_num_trees + curr_num_trees
    )
    return bytes(json.dumps(bst_prev), "utf-8")


def _score_to_loss(metric_name: str, scores: dict[str, float]) -> float:
    if metric_name == "val_accuracy":
        return 1.0 - float(scores["accuracy"])
    if metric_name == "val_f1_weighted":
        return 1.0 - float(scores["f1_weighted"])
    return 1.0 - float(scores["f1_macro"])


def _json_safe_scalar(value: Scalar) -> bool | float | int | str:
    if isinstance(value, (bool, float, int, str)):
        return value
    return str(value)


class CarbonFedXgbBagging(FedXgbBagging):
    """FedXgbBagging with multiclass aggregation and artifact writing."""

    def __init__(
        self,
        *,
        params: dict[str, Any],
        dval: xgb.DMatrix,
        dtest: xgb.DMatrix,
        num_class: int,
        output_dir: Path,
        experiment_name: str,
        run_name: str,
        partition_type: str,
        active_agencies: str,
        agency_test_scope: str,
        agency_data_mode: str,
        agency_nodes_per_agency: int,
        num_rounds: int,
        local_epochs: int,
        early_stop_enabled: bool,
        early_stop_metric: str,
        early_stop_patience: int,
        early_stop_min_delta: float,
        early_stop_min_rounds: int,
        **kwargs: Any,
    ) -> None:
        super().__init__(evaluate_function=self._evaluate_global_model, **kwargs)
        self.params = params
        self.dval = dval
        self.dtest = dtest
        self.num_class = num_class
        self.output_dir = output_dir
        self.experiment_name = experiment_name
        self.run_name = run_name
        self.partition_type = partition_type
        self.active_agencies = active_agencies
        self.agency_test_scope = agency_test_scope
        self.agency_data_mode = agency_data_mode
        self.agency_nodes_per_agency = agency_nodes_per_agency
        self.num_rounds = num_rounds
        self.local_epochs = local_epochs
        self.early_stop_enabled = early_stop_enabled
        self.early_stop_metric = early_stop_metric
        self.early_stop_patience = early_stop_patience
        self.early_stop_min_delta = early_stop_min_delta
        self.early_stop_min_rounds = early_stop_min_rounds
        self.history: list[dict[str, float | int]] = []
        self.best_score = float("-inf")
        self.best_round = 0
        self.best_model: bytes | None = None
        self.no_improve = 0
        self.stopped_early = False
        self.rounds_completed = 0
        self.finalized = False
        self.final_test_payload: dict[str, float] | None = None
        self.rizemind_audit_metadata: dict[str, Any] = {}
        self.contribution_history: list[dict[str, Any]] = []
        self.decentralized_history: list[dict[str, float | int]] = []

    def set_rizemind_audit_metadata(self, metadata: dict[str, Any]) -> None:
        self.rizemind_audit_metadata = dict(metadata)

    def record_contribution_round(
        self,
        *,
        round_id: int,
        swarm_round_id: int | None = None,
        trainer_scores: list[tuple[str, float]],
        model_score: float,
        total_contributions: float,
        loss: float,
        metrics: dict[str, Scalar],
        distribute_tx_hash: str,
        next_round_tx_hash: str,
    ) -> None:
        self.contribution_history.append(
            {
                "round": int(round_id),
                "swarm_round": (
                    int(swarm_round_id)
                    if swarm_round_id is not None
                    else int(round_id)
                ),
                "trainer_scores": [
                    {
                        "trainer_address": trainer_address,
                        "score": float(score),
                    }
                    for trainer_address, score in trainer_scores
                ],
                "model_score": float(model_score),
                "total_contributions": float(total_contributions),
                "loss": float(loss),
                "metrics": {
                    key: _json_safe_scalar(value) for key, value in metrics.items()
                },
                "distribute_tx_hash": distribute_tx_hash,
                "next_round_tx_hash": next_round_tx_hash,
            }
        )

    @staticmethod
    def _metric_to_float(
        metrics: dict[str, Scalar],
        *keys: str,
    ) -> float | None:
        for key in keys:
            value = metrics.get(key)
            if value is None:
                continue
            try:
                return float(value)
            except (TypeError, ValueError):
                continue
        return None

    def _upsert_history_row(self, history_row: dict[str, float | int]) -> None:
        round_id = int(history_row["round"])
        for index, row in enumerate(self.history):
            if int(row["round"]) == round_id:
                self.history[index] = history_row
                return
        self.history.append(history_row)

    def _upsert_decentralized_history_row(
        self,
        history_row: dict[str, float | int],
    ) -> None:
        round_id = int(history_row["round"])
        for index, row in enumerate(self.decentralized_history):
            if int(row["round"]) == round_id:
                self.decentralized_history[index] = history_row
                return
        self.decentralized_history.append(history_row)

    def _record_central_validation_state(
        self,
        *,
        server_round: int,
        loss: float,
        metrics: dict[str, Scalar],
        model_bytes: bytes | None,
    ) -> None:
        accuracy = self._metric_to_float(metrics, "val_accuracy", "accuracy")
        f1_macro = self._metric_to_float(metrics, "val_f1_macro", "f1_macro")
        f1_weighted = self._metric_to_float(
            metrics,
            "val_f1_weighted",
            "f1_weighted",
        )
        if accuracy is None or f1_macro is None or f1_weighted is None:
            return

        history_row = {
            "round": int(server_round),
            "val_accuracy": accuracy,
            "val_f1_macro": f1_macro,
            "val_f1_weighted": f1_weighted,
            "loss_aggregated": float(loss),
        }
        self._upsert_history_row(history_row)
        self.rounds_completed = max(self.rounds_completed, server_round)

        tracked_score = float(
            history_row.get(self.early_stop_metric, history_row["val_f1_macro"])
        )
        if server_round <= 0:
            if self.best_score == float("-inf"):
                self.best_score = tracked_score
                if model_bytes is not None:
                    self.best_model = model_bytes
            return

        if self.best_score == float("-inf"):
            self.best_score = tracked_score
            self.best_round = server_round
            if model_bytes is not None:
                self.best_model = model_bytes
            self.no_improve = 0
        elif (
            server_round >= self.early_stop_min_rounds
            and tracked_score > self.best_score + self.early_stop_min_delta
        ):
            self.best_score = tracked_score
            self.best_round = server_round
            if model_bytes is not None:
                self.best_model = model_bytes
            self.no_improve = 0
        elif server_round >= self.early_stop_min_rounds:
            self.no_improve += 1

        if (
            self.early_stop_enabled
            and server_round >= self.early_stop_min_rounds
            and self.no_improve >= self.early_stop_patience
        ):
            self.stopped_early = True

    def _record_decentralized_evaluate_state(
        self,
        *,
        server_round: int,
        loss: float,
        metrics: dict[str, Scalar],
    ) -> None:
        accuracy = self._metric_to_float(metrics, "val_accuracy", "accuracy")
        f1_macro = self._metric_to_float(metrics, "val_f1_macro", "f1_macro")
        f1_weighted = self._metric_to_float(
            metrics,
            "val_f1_weighted",
            "f1_weighted",
        )
        if accuracy is None or f1_macro is None or f1_weighted is None:
            return
        self._upsert_decentralized_history_row(
            {
                "round": int(server_round),
                "val_accuracy": accuracy,
                "val_f1_macro": f1_macro,
                "val_f1_weighted": f1_weighted,
                "loss_aggregated": float(loss),
            }
        )
        self.rounds_completed = max(self.rounds_completed, server_round)

    def finalize_after_distributed_evaluate(
        self,
        *,
        server_round: int,
        loss: float,
        metrics: dict[str, Scalar],
    ) -> None:
        self._record_decentralized_evaluate_state(
            server_round=server_round,
            loss=loss,
            metrics=metrics,
        )

    def finalize_if_ready(self, *, server_round: int) -> None:
        latest_model = self.global_model or self.best_model
        if latest_model is None or self.finalized:
            return
        self.rounds_completed = max(self.rounds_completed, server_round)
        if server_round >= self.num_rounds or self.stopped_early:
            self._write_outputs(latest_model)

    def configure_fit(self, server_round, parameters, client_manager):
        if self.stopped_early:
            return []
        return super().configure_fit(server_round, parameters, client_manager)

    def configure_evaluate(self, server_round, parameters, client_manager):
        if self.stopped_early:
            return []
        return super().configure_evaluate(server_round, parameters, client_manager)

    def aggregate_fit(self, server_round, results, failures):
        if not results:
            return None, {}
        if not self.accept_failures and failures:
            return None, {}

        global_model = self.global_model
        for _, fit_res in results:
            update_arrays = parameters_to_ndarrays(fit_res.parameters)
            for update_array in update_arrays:
                model_payload = ndarray_to_model_payload(update_array)
                model_bytes = decompress_model_bytes(model_payload)
                global_model = _aggregate_multiclass_bagging(global_model, model_bytes)

        self.global_model = global_model
        self.rounds_completed = max(self.rounds_completed, server_round)
        if global_model is None:
            return None, {}

        global_payload = compress_model_bytes(global_model)
        print(
            "INFO: aggregate_fit: global model payload "
            f"raw={len(global_model)}B compressed={len(global_payload)}B"
        )
        return (
            ndarrays_to_parameters([model_payload_to_ndarray(global_payload)]),
            {},
        )

    def aggregate_evaluate(
        self,
        server_round: int,
        results: list[tuple[ClientProxy, EvaluateRes]],
        failures: list[tuple[ClientProxy, EvaluateRes] | BaseException],
    ) -> tuple[float | None, dict[str, Scalar]]:
        if not results:
            return None, {}
        if not self.accept_failures and failures:
            return None, {}

        metrics_aggregated: dict[str, Scalar] = {}
        if self.evaluate_metrics_aggregation_fn:
            eval_metrics = [(res.num_examples, res.metrics) for _, res in results]
            metrics_aggregated = self.evaluate_metrics_aggregation_fn(eval_metrics)

        loss_aggregated = weighted_loss_avg(
            [(res.num_examples, res.loss) for _, res in results]
        )
        return loss_aggregated, metrics_aggregated

    def _evaluate_global_model(
        self,
        server_round: int,
        parameters: Parameters,
        config: dict[str, Scalar],
    ) -> tuple[float, dict[str, Scalar]] | None:
        arrays = parameters_to_ndarrays(parameters)
        if not arrays:
            return None

        model_payload = ndarray_to_model_payload(arrays[0])
        raw = decompress_model_bytes(model_payload)
        if not raw:
            return None
        bst = xgb.Booster(params=self.params)
        bst.load_model(bytearray(raw))
        scores = evaluate_booster(bst, self.dval, num_class=self.num_class)
        loss = _score_to_loss(self.early_stop_metric, scores)
        self._record_central_validation_state(
            server_round=server_round,
            loss=loss,
            metrics={
                "val_accuracy": float(scores["accuracy"]),
                "val_f1_macro": float(scores["f1_macro"]),
                "val_f1_weighted": float(scores["f1_weighted"]),
            },
            model_bytes=raw,
        )

        return loss, {
            "val_accuracy": float(scores["accuracy"]),
            "val_f1_macro": float(scores["f1_macro"]),
            "val_f1_weighted": float(scores["f1_weighted"]),
        }

    def _write_outputs(self, latest_model: bytes) -> None:
        model_bytes = self.best_model or latest_model
        if not model_bytes:
            return

        self.output_dir.mkdir(parents=True, exist_ok=True)

        bst = xgb.Booster(params=self.params)
        bst.load_model(bytearray(model_bytes))
        final_model_path = self.output_dir / "final_model.json"
        bst.save_model(final_model_path)
        final_model_sha256 = hashlib.sha256(final_model_path.read_bytes()).hexdigest()

        test_scores = evaluate_booster(bst, self.dtest, num_class=self.num_class)
        self.final_test_payload = {
            "test_accuracy": float(test_scores["accuracy"]),
            "test_f1_macro": float(test_scores["f1_macro"]),
            "test_f1_weighted": float(test_scores["f1_weighted"]),
        }

        with (self.output_dir / "metrics_history.csv").open(
            "w", newline="", encoding="utf-8"
        ) as handle:
            writer = csv.DictWriter(
                handle,
                fieldnames=[
                    "round",
                    "val_accuracy",
                    "val_f1_macro",
                    "val_f1_weighted",
                    "loss_aggregated",
                ],
            )
            writer.writeheader()
            writer.writerows(self.history)

        with (self.output_dir / "rizemind_evaluate_history.csv").open(
            "w", newline="", encoding="utf-8"
        ) as handle:
            writer = csv.DictWriter(
                handle,
                fieldnames=[
                    "round",
                    "val_accuracy",
                    "val_f1_macro",
                    "val_f1_weighted",
                    "loss_aggregated",
                ],
            )
            writer.writeheader()
            writer.writerows(self.decentralized_history)

        (self.output_dir / "final_test_metrics.json").write_text(
            json.dumps(self.final_test_payload, indent=2),
            encoding="utf-8",
        )

        (self.output_dir / "xgboost_params.json").write_text(
            json.dumps(self.params, indent=2),
            encoding="utf-8",
        )

        training_config = {
            "experiment_name": self.experiment_name,
            "run_name": self.run_name,
            "partition_type": self.partition_type,
            "active_agencies": self.active_agencies,
            "agency_test_scope": self.agency_test_scope,
            "agency_data_mode": self.agency_data_mode,
            "agency_nodes_per_agency": int(self.agency_nodes_per_agency),
            "num_rounds_configured": int(self.num_rounds),
            "local_epochs": int(self.local_epochs),
            "early_stop_enabled": bool(self.early_stop_enabled),
            "early_stop_metric": self.early_stop_metric,
            "early_stop_patience": int(self.early_stop_patience),
            "early_stop_min_delta": float(self.early_stop_min_delta),
            "early_stop_min_rounds": int(self.early_stop_min_rounds),
        }
        (self.output_dir / "training_config.json").write_text(
            json.dumps(training_config, indent=2),
            encoding="utf-8",
        )

        contribution_rows: list[dict[str, bool | float | int | str]] = []
        for round_entry in self.contribution_history:
            round_metrics = round_entry.get("metrics", {})
            for trainer_score in round_entry.get("trainer_scores", []):
                contribution_rows.append(
                    {
                        "round": int(round_entry["round"]),
                        "trainer_address": str(trainer_score["trainer_address"]),
                        "score": float(trainer_score["score"]),
                        "model_score": float(round_entry["model_score"]),
                        "total_contributions": float(
                            round_entry["total_contributions"]
                        ),
                        "loss": float(round_entry["loss"]),
                        "val_accuracy": float(round_metrics.get("accuracy", 0.0)),
                        "val_f1_macro": float(round_metrics.get("f1_macro", 0.0)),
                        "val_f1_weighted": float(
                            round_metrics.get("f1_weighted", 0.0)
                        ),
                        "distribute_tx_hash": str(round_entry["distribute_tx_hash"]),
                        "next_round_tx_hash": str(round_entry["next_round_tx_hash"]),
                    }
                )

        with (self.output_dir / "rizemind_contributions.csv").open(
            "w", newline="", encoding="utf-8"
        ) as handle:
            writer = csv.DictWriter(
                handle,
                fieldnames=[
                    "round",
                    "trainer_address",
                    "score",
                    "model_score",
                    "total_contributions",
                    "loss",
                    "val_accuracy",
                    "val_f1_macro",
                    "val_f1_weighted",
                    "distribute_tx_hash",
                    "next_round_tx_hash",
                ],
            )
            writer.writeheader()
            writer.writerows(contribution_rows)

        rizemind_audit = {
            "run_id": self.output_dir.name,
            "exported_at_utc": datetime.now(timezone.utc).isoformat(),
            "blockchain": self.rizemind_audit_metadata,
            "training": {
                "best_round": int(self.best_round or self.rounds_completed),
                "rounds_completed": int(self.rounds_completed),
                "stopped_early": bool(self.stopped_early),
                "latest_validation": self.history[-1] if self.history else None,
                "final_test": self.final_test_payload,
            },
            "artifacts": {
                "final_model_path": str(final_model_path),
                "final_model_sha256": final_model_sha256,
                "metrics_history_path": str(self.output_dir / "metrics_history.csv"),
                "decentralized_metrics_history_path": str(
                    self.output_dir / "rizemind_evaluate_history.csv"
                ),
                "contributions_path": str(
                    self.output_dir / "rizemind_contributions.csv"
                ),
            },
            "contribution_rounds": self.contribution_history,
        }
        (self.output_dir / "rizemind_audit.json").write_text(
            json.dumps(rizemind_audit, indent=2),
            encoding="utf-8",
        )

        latest_history = self.history[-1] if self.history else None
        run_summary = {
            "experiment_name": self.experiment_name,
            "run_name": self.run_name,
            "output_dir": str(self.output_dir),
            "partition_type": self.partition_type,
            "active_agencies": self.active_agencies,
            "agency_test_scope": self.agency_test_scope,
            "agency_data_mode": self.agency_data_mode,
            "agency_nodes_per_agency": int(self.agency_nodes_per_agency),
            "num_rounds_configured": int(self.num_rounds),
            "local_epochs": int(self.local_epochs),
            "best_round": int(self.best_round or self.rounds_completed),
            "rounds_completed": int(self.rounds_completed),
            "stopped_early": bool(self.stopped_early),
            "early_stop_metric": self.early_stop_metric,
            "best_val_f1_macro": max(
                (float(row["val_f1_macro"]) for row in self.history),
                default=float("nan"),
            ),
            "best_val_accuracy": max(
                (float(row["val_accuracy"]) for row in self.history),
                default=float("nan"),
            ),
            "latest_validation": latest_history,
            "final_test": self.final_test_payload,
            "rizemind": {
                "aggregator_address": self.rizemind_audit_metadata.get(
                    "aggregator_address"
                ),
                "swarm_address": self.rizemind_audit_metadata.get("swarm_address"),
                "trainer_addresses": self.rizemind_audit_metadata.get(
                    "trainer_addresses",
                    [],
                ),
                "final_model_sha256": final_model_sha256,
                "audit_path": str(self.output_dir / "rizemind_audit.json"),
                "decentralized_metrics_path": str(
                    self.output_dir / "rizemind_evaluate_history.csv"
                ),
                "contribution_rounds_recorded": len(self.contribution_history),
            },
        }
        (self.output_dir / "run_summary.json").write_text(
            json.dumps(run_summary, indent=2),
            encoding="utf-8",
        )
        print(f"INFO: exported run artifacts to {self.output_dir}")
        self.finalized = True
