"""Flower server app for federated XGBoost training with human-only validation."""

from __future__ import annotations

import json
import hashlib
from collections.abc import Callable, Iterable
from pathlib import Path

import numpy as np
import xgboost as xgb
from flwr.common import ArrayRecord, ConfigRecord, Context, Message, MetricRecord
from flwr.common.serde import message_to_proto
from flwr.server import ServerApp

try:
    from flwr.server.compat.app import Grid
except Exception:  # pragma: no cover
    from flwr.server.superlink.fleet.vce import Grid  # type: ignore

from flwr.serverapp.strategy import FedXgbBagging, FedXgbCyclic
from flwr.serverapp.strategy.result import Result

from .multiclass_fedxgb_bagging import MulticlassFedXgbBagging
from .federated_xgboost_strategies import (build_federated_strategy, normalize_strategy_name,
    resolve_strategy_budget, validate_fair_strategy_pair)
from .output_layout import configured_run_directory, require_absent
from .task import (
    ensure_num_class,
    evaluate_booster,
    load_global_validation,
    replace_keys,
    resolve_active_agencies,
    unflatten_dict,
)
from .scenario_a import SCENARIO_NAME, evaluate_scenario_a_booster, load_scenario_a_validation
from .scenario_b import (MODEL_NAME, SCENARIO_NAME as SCENARIO_B_NAME, evaluate_scenario_b_booster,
    load_scenario_b_validation)
from .federated_selection import persist_and_freeze_federated_run, select_best_validation_round

app = ServerApp()


def _as_bool(value: object, default: bool) -> bool:
    if value is None:
        return default
    if isinstance(value, bool):
        return value
    text = str(value).strip().lower()
    return text not in {"0", "false", "off", "no"}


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


def _clone_arrays(arrays: ArrayRecord) -> ArrayRecord:
    return ArrayRecord([np.array(arrays["0"].numpy(), dtype=np.uint8, copy=True)])


def _metric_from_record(metrics: MetricRecord | None, key: str) -> float | None:
    if metrics is None:
        return None
    value = metrics.get(key)
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def run_fed_with_early_stopping(
    strategy: FedXgbBagging | FedXgbCyclic,
    grid: Grid,
    initial_arrays: ArrayRecord,
    num_rounds: int,
    evaluate_fn: Callable[[int, ArrayRecord], MetricRecord | None] | None = None,
    timeout: float = 3600,
    train_config: ConfigRecord | None = None,
    evaluate_config: ConfigRecord | None = None,
    early_stop_metric: str = "val_f1_macro",
    patience: int = 10,
    min_delta: float = 1e-3,
    min_rounds: int = 10,
    central_evaluation_interval: int = 1,
    parity_mode: bool = False,
    round_records: list[dict] | None = None,
    round_sink: Callable[[dict], None] | None = None,
    round_model_directory: Path | None = None,
) -> tuple[Result, ArrayRecord, int, bool]:
    train_config = ConfigRecord() if train_config is None else train_config
    evaluate_config = ConfigRecord() if evaluate_config is None else evaluate_config

    result = Result()
    arrays = initial_arrays
    best_arrays = _clone_arrays(initial_arrays)
    best_score = float("-inf")
    best_accuracy = float("-inf")
    stopping_reference = float("-inf")
    best_round = 0
    no_improve = 0
    stopped_early = False
    evaluation_count = 0
    if central_evaluation_interval < 1:
        raise ValueError("central_evaluation_interval must be >= 1")
    if parity_mode and central_evaluation_interval != 1:
        raise ValueError("Parity mode requires validation every round")

    if evaluate_fn is not None:
        initial_metrics = evaluate_fn(0, arrays)
        if initial_metrics is not None:
            result.evaluate_metrics_serverapp[0] = initial_metrics
            init_score = _metric_from_record(initial_metrics, early_stop_metric)
            if init_score is not None:
                stopping_reference = init_score

    for current_round in range(1, num_rounds + 1):
        train_messages = list(strategy.configure_train(current_round, arrays, train_config, grid))
        train_replies: Iterable[Message] = grid.send_and_receive(
            messages=train_messages,
            timeout=timeout,
        )
        train_replies = list(train_replies)
        agg_arrays, agg_train_metrics = strategy.aggregate_train(current_round, train_replies)
        if agg_arrays is not None:
            arrays = agg_arrays
            result.arrays = agg_arrays
        if agg_train_metrics is not None:
            result.train_metrics_clientapp[current_round] = agg_train_metrics

        evaluation_messages: list[Message] = []
        evaluate_replies: list[Message] = []
        if not parity_mode:
            evaluation_messages = list(strategy.configure_evaluate(current_round, arrays, evaluate_config, grid))
            evaluate_replies = list(grid.send_and_receive(messages=evaluation_messages, timeout=timeout))
            agg_evaluate_metrics = strategy.aggregate_evaluate(current_round, evaluate_replies)
            if agg_evaluate_metrics is not None:
                result.evaluate_metrics_clientapp[current_round] = agg_evaluate_metrics

        if evaluate_fn is not None and current_round % central_evaluation_interval == 0:
            evaluation_count += 1
            server_metrics = evaluate_fn(current_round, arrays)
            if server_metrics is not None:
                if round_records is not None:
                    raw_model = arrays["0"].numpy().tobytes()
                    if round_model_directory is not None:
                        with (round_model_directory / f"round_{current_round:04d}.json").open("xb") as handle:
                            handle.write(raw_model)
                    tree_model = json.loads(raw_model)["learner"]["gradient_booster"]["model"]
                    clients = []
                    def encoded_sizes(messages, *, outgoing):
                        sizes = {}
                        for message in messages:
                            node = message.metadata.dst_node_id if outgoing else message.metadata.src_node_id
                            if node in sizes or message.has_error():
                                raise ValueError("Missing, failed, or duplicate node message in telemetry")
                            sizes[node] = message_to_proto(message).ByteSize()
                        return sizes
                    train_out = encoded_sizes(train_messages, outgoing=True)
                    train_in = encoded_sizes(train_replies, outgoing=False)
                    eval_out = encoded_sizes(evaluation_messages, outgoing=True)
                    eval_in = encoded_sizes(evaluate_replies, outgoing=False)
                    if set(train_out) != set(train_in) or set(eval_out) != set(eval_in):
                        raise ValueError("Incomplete per-client communication telemetry")
                    for reply in train_replies:
                        metrics = reply.content.metric_records["metrics"]
                        node = reply.metadata.src_node_id
                        clients.append({"partition_id": int(metrics["partition-id"]),
                            "client_process_id": int(metrics["client-process-id"]),
                            "training_seconds": float(metrics["training-seconds"]),
                            "model_bytes_sent": int(metrics["model-bytes-sent"]),
                            "model_bytes_received": int(metrics["model-bytes-received"]),
                            "protobuf_bytes_received": train_out[node] + eval_out.get(node, 0),
                            "protobuf_bytes_sent": train_in[node] + eval_in.get(node, 0),
                            "node_id": str(node)})
                    round_records.append({"round": current_round,
                        "validation_macro_f1": _metric_from_record(server_metrics, early_stop_metric),
                        "model_sha256": hashlib.sha256(raw_model).hexdigest(),
                        "tree_count": int(tree_model["gbtree_model_param"]["num_trees"]),
                        "clients": clients})
                    if round_sink is not None:
                        round_sink(round_records[-1])
                result.evaluate_metrics_serverapp[current_round] = server_metrics
                score = _metric_from_record(server_metrics, early_stop_metric)
                if score is not None:
                    if parity_mode:
                        if score > best_score + min_delta:
                            best_score = score
                            best_arrays = _clone_arrays(arrays)
                            best_round = current_round
                            no_improve = 0
                        else:
                            no_improve += 1
                        if current_round >= min_rounds and no_improve >= patience:
                            stopped_early = True
                            break
                        continue
                    accuracy = _metric_from_record(server_metrics, "val_accuracy")
                    accuracy = float("-inf") if accuracy is None else accuracy
                    if score > best_score or (score == best_score and accuracy > best_accuracy):
                        best_score = score
                        best_accuracy = accuracy
                        best_arrays = _clone_arrays(arrays)
                        best_round = current_round
                    if score > stopping_reference + min_delta:
                        stopping_reference = score
                        no_improve = 0
                    elif evaluation_count >= min_rounds:
                        no_improve += 1
                    if evaluation_count >= min_rounds and no_improve >= patience:
                        stopped_early = True
                        break

    if best_round == 0:
        raise ValueError("Federated training produced no validation Macro-F1 for any trained round")
    result.arrays = best_arrays
    return result, best_arrays, best_round, stopped_early


def make_central_eval(
    params: dict,
    history: list[dict[str, float | int]],
    partition_type: str,
    active_agencies: str,
    agency_test_scope: str,
    agency_data_mode: str,
    scenario: str = "legacy",
    scenario_a_artifact_root: str = "",
    scenario_b_artifact_root: str = "",
    common_history: list[dict] | None = None,
):
    if scenario == SCENARIO_NAME:
        if not scenario_a_artifact_root:
            raise ValueError("Scenario A requires scenario-a-artifact-root")
        dval = load_scenario_a_validation(Path(scenario_a_artifact_root))
    elif scenario == SCENARIO_B_NAME:
        if not scenario_b_artifact_root: raise ValueError("Scenario B requires scenario-b-artifact-root")
        dval = load_scenario_b_validation(Path(scenario_b_artifact_root))
    else:
        dval = load_global_validation(
            partition_type=partition_type, active_agencies=active_agencies,
            agency_test_scope=agency_test_scope, agency_data_mode=agency_data_mode,
        )
    if scenario in {SCENARIO_NAME, SCENARIO_B_NAME}:
        if int(params.get("num_class", 3)) != 3:
            raise ValueError("Scenario A requires params.num_class=3")
        params["num_class"] = num_class = 3
    else:
        num_class = ensure_num_class(params, partition_type=partition_type, agency_data_mode=agency_data_mode)

    def _evaluate(server_round: int, arrays: ArrayRecord) -> MetricRecord | None:
        raw = arrays["0"].numpy().tobytes()
        if not raw:
            return None
        bst = xgb.Booster(params=params)
        bst.load_model(bytearray(raw))
        if scenario in {SCENARIO_NAME, SCENARIO_B_NAME}:
            common = (evaluate_scenario_a_booster(bst, dval) if scenario == SCENARIO_NAME
                else evaluate_scenario_b_booster(bst, dval))
            if common_history is not None:
                common_history.append({"round": server_round, "evaluation": common})
            scores = {"accuracy": common["metrics"]["accuracy"],
                "f1_macro": common["metrics"]["macro_f1"],
                "f1_weighted": common["metrics"]["weighted_f1"]}
        else:
            scores = evaluate_booster(bst, dval, num_class=num_class)
        history.append(
            {
                "round": server_round,
                "val_accuracy": scores["accuracy"],
                "val_f1_macro": scores["f1_macro"],
                "val_f1_weighted": scores["f1_weighted"],
            }
        )
        return MetricRecord(
            {
                "val_accuracy": scores["accuracy"],
                "val_f1_macro": scores["f1_macro"],
                "val_f1_weighted": scores["f1_weighted"],
            }
        )

    return _evaluate


@app.main()
def main(grid: Grid, context: Context) -> None:
    requested_num_rounds = int(context.run_config["num-server-rounds"])
    fraction_train = float(context.run_config["fraction-train"])
    fraction_evaluate = float(context.run_config["fraction-evaluate"])
    partition_type = str(context.run_config.get("partition-type", "iid"))
    active_agencies = str(context.run_config.get("active-agencies", "all"))
    agency_test_scope = str(context.run_config.get("agency-test-scope", "selected"))
    agency_data_mode = str(context.run_config.get("agency-data-mode", "default"))
    agency_nodes_per_agency = _to_int(context.run_config.get("agency-nodes-per-agency"), 1)
    scenario = str(context.run_config.get("scenario", "legacy")).strip().lower()
    scenario_a_artifact_root = str(context.run_config.get("scenario-a-artifact-root", "")).strip()
    scenario_b_artifact_root = str(context.run_config.get("scenario-b-artifact-root", "")).strip()
    strategy_name = normalize_strategy_name(context.run_config.get("federated-strategy", "fedxgb_bagging"))
    local_boosting_rounds = _to_int(context.run_config.get("local-epochs"), 3)
    comparison_cycles = _to_int(context.run_config.get("strategy-comparison-cycles"), requested_num_rounds)
    if comparison_cycles == 0:
        comparison_cycles = requested_num_rounds
    fair_plans = validate_fair_strategy_pair(local_boosting_rounds=local_boosting_rounds,
        comparison_cycles=comparison_cycles)
    strategy_plan = fair_plans[strategy_name]
    num_rounds = int(strategy_plan["server_rounds"])
    if scenario in {SCENARIO_NAME, SCENARIO_B_NAME}:
        partition_type = "agency"
        active_agencies = "calyx,bezero,sylvera"
        agency_test_scope = "all"
        agency_nodes_per_agency = 1

    cfg = replace_keys(unflatten_dict(dict(context.run_config)))
    params = cfg["params"]
    if _as_bool(context.run_config.get("emulation-parity"), False):
        raw_params = str(context.run_config.get("parity-params-json", ""))
        if not raw_params:
            raise ValueError("Parity mode requires explicitly resolved XGBoost parameters")
        params = json.loads(raw_params)
    if scenario in {SCENARIO_NAME, SCENARIO_B_NAME}:
        if int(params.get("num_class", 3)) != 3:
            raise ValueError("Scenario A requires params.num_class=3")
        params["num_class"] = 3
    else:
        ensure_num_class(params, partition_type=partition_type, agency_data_mode=agency_data_mode)

    arrays = ArrayRecord([np.frombuffer(b"", dtype=np.uint8)])
    history: list[dict[str, float | int]] = []

    early_stop_enabled = _as_bool(context.run_config.get("early-stop-enabled"), True)
    early_stop_metric = str(context.run_config.get("early-stop-metric", "val_f1_macro"))
    early_stop_patience = _to_int(context.run_config.get("early-stop-patience"), 10)
    early_stop_min_delta = _to_float(context.run_config.get("early-stop-min-delta"), 1e-3)
    early_stop_min_rounds = _to_int(context.run_config.get("early-stop-min-rounds"), 10)
    min_train_nodes = _to_int(context.run_config.get("min-train-nodes"), 3)
    min_evaluate_nodes = _to_int(context.run_config.get("min-evaluate-nodes"), 3)
    min_available_nodes = _to_int(context.run_config.get("min-available-nodes"), 3)
    agency_auto_min_nodes = _as_bool(context.run_config.get("agency-auto-min-nodes"), True)

    if scenario in {SCENARIO_NAME, SCENARIO_B_NAME}:
        min_train_nodes = min_evaluate_nodes = min_available_nodes = 3
    elif _normalize_partition_type(partition_type) == "agency" and agency_auto_min_nodes:
        active_agency_count = len(resolve_active_agencies(active_agencies, agency_data_mode=agency_data_mode))
        total_required_nodes = active_agency_count * max(1, agency_nodes_per_agency)
        min_train_nodes = total_required_nodes
        min_evaluate_nodes = total_required_nodes
        min_available_nodes = total_required_nodes

    strategy = build_federated_strategy(strategy_name,
        fraction_train=fraction_train,
        fraction_evaluate=fraction_evaluate,
        min_train_nodes=min_train_nodes,
        min_evaluate_nodes=min_evaluate_nodes,
        min_available_nodes=min_available_nodes,
    )
    parity_mode = _as_bool(context.run_config.get("emulation-parity"), False)
    if parity_mode:
        if not isinstance(strategy, MulticlassFedXgbBagging):
            raise ValueError("Parity mode supports multiclass FedXgbBagging only")
        strategy.parity_order = True
        strategy.parity_partition_order = tuple(int(value) for value in
            str(context.run_config.get("parity-partition-order", "0,1,2")).split(","))
        if sorted(strategy.parity_partition_order) != [0, 1, 2]:
            raise ValueError("parity-partition-order must be a permutation of 0,1,2")

    common_history: list[dict] = []
    round_records: list[dict] = []
    project_root = Path(__file__).resolve().parents[1]
    experiment_id = MODEL_NAME if scenario == SCENARIO_B_NAME else partition_type
    out_dir = configured_run_directory(project_root, experiment_id=experiment_id) if parity_mode else None
    round_sink = None
    round_model_directory = None
    if out_dir is not None:
        telemetry_jsonl = out_dir / "round_telemetry.jsonl"
        require_absent(telemetry_jsonl, out_dir / "round_telemetry.json", out_dir / "run_summary.json")
        with telemetry_jsonl.open("x", encoding="utf-8"):
            pass
        round_model_directory = out_dir / "round_models"
        round_model_directory.mkdir(exist_ok=False)

        def round_sink(record: dict) -> None:
            with telemetry_jsonl.open("a", encoding="utf-8") as handle:
                handle.write(json.dumps(record, sort_keys=True, allow_nan=False) + "\n")
    evaluate_fn = make_central_eval(
        params,
        history,
        partition_type=partition_type,
        active_agencies=active_agencies,
        agency_test_scope=agency_test_scope,
        agency_data_mode=agency_data_mode,
        scenario=scenario,
        scenario_a_artifact_root=scenario_a_artifact_root,
        scenario_b_artifact_root=scenario_b_artifact_root,
        common_history=common_history,
    )

    result, final_arrays, best_round, stopped_early = run_fed_with_early_stopping(
        strategy=strategy, grid=grid, initial_arrays=arrays, num_rounds=num_rounds,
        evaluate_fn=evaluate_fn, early_stop_metric=early_stop_metric,
        patience=early_stop_patience if early_stop_enabled else num_rounds + 1,
        min_delta=early_stop_min_delta,
        min_rounds=early_stop_min_rounds if early_stop_enabled else num_rounds + 1,
        central_evaluation_interval=int(strategy_plan["central_validation_interval_server_rounds"]),
        parity_mode=parity_mode,
        round_records=round_records if parity_mode else None,
        round_sink=round_sink,
        round_model_directory=round_model_directory,
    )
    final_rounds = max((int(row["round"]) for row in history), default=0)
    strategy_plan = dict(strategy_plan)
    strategy_plan["resolved_cyclic_node_order"] = getattr(strategy, "deterministic_node_order", None)

    bst = xgb.Booster(params=params)
    final_bytes = final_arrays["0"].numpy().tobytes() if isinstance(final_arrays, ArrayRecord) else np.asarray(final_arrays).tobytes()
    bst.load_model(bytearray(final_bytes))
    if out_dir is None:
        out_dir = configured_run_directory(project_root, experiment_id=experiment_id)
    run_summary_path = out_dir / "run_summary.json"
    require_absent(run_summary_path)
    if parity_mode:
        telemetry_path = out_dir / "round_telemetry.json"
        require_absent(telemetry_path)
        telemetry_path.write_text(json.dumps(round_records, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    resolved_run_config = dict(context.run_config)
    resolved_run_config.update({"federated-strategy": strategy_name,
        "seed": int(context.run_config.get("partition-seed", 42)),
        "requested-num-server-rounds": requested_num_rounds, "effective-num-server-rounds": num_rounds,
        "strategy-comparison-cycles": comparison_cycles, "strategy-budget": strategy_plan})
    persist_and_freeze_federated_run(
        run_directory=out_dir, best_booster=bst, history=history,
        resolved_run_config=resolved_run_config, best_round=best_round,
        scenario=scenario, repo_root=project_root.parent,
        common_history=common_history if scenario in {SCENARIO_NAME, SCENARIO_B_NAME} else None,
        strict_improvement_delta=early_stop_min_delta if parity_mode else None,
    )
    if parity_mode:
        validation = (load_scenario_b_validation(Path(scenario_b_artifact_root))
                      if scenario == SCENARIO_B_NAME else load_scenario_a_validation(Path(scenario_a_artifact_root)))
        probability_path = out_dir / "validation_probabilities.npy"
        require_absent(probability_path)
        with probability_path.open("xb") as handle:
            np.save(handle, np.asarray(bst.predict(validation)), allow_pickle=False)
    selected = (next(row for row in history if int(row["round"]) == best_round)
                if parity_mode else select_best_validation_round(history))

    run_summary = {
        "workflow_stage": "tune",
        "federated_strategy": strategy_name,
        "strategy_budget": strategy_plan,
        "requested_num_server_rounds": requested_num_rounds,
        "effective_num_server_rounds": num_rounds,
        "partition_type": partition_type,
        "active_agencies": active_agencies,
        "agency_test_scope": agency_test_scope,
        "agency_data_mode": agency_data_mode,
        "agency_nodes_per_agency": int(agency_nodes_per_agency),
        "best_round": int(best_round),
        "rounds_completed": int(final_rounds),
        "stopped_early": bool(stopped_early),
        "early_stop_metric": early_stop_metric,
        "best_val_f1_macro": float(selected["val_f1_macro"]),
        "best_val_accuracy": float(selected["val_accuracy"]),
        "locked_test_data_accessed": False,
        "scenario": scenario,
        "model_name": MODEL_NAME if scenario == SCENARIO_B_NAME else "federated_xgboost",
        "cadt_policy": "scenario_b_configured" if scenario == SCENARIO_B_NAME else ("none" if scenario == SCENARIO_NAME else "legacy_configured_mode"),
    }
    run_summary_path.write_text(json.dumps(run_summary, indent=2), encoding="utf-8")

    print(f"Saved and froze best-round candidate model (round {best_round}; completed {final_rounds} rounds)")
