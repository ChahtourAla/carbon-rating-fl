"""Flower client app for local training and evaluation."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import xgboost as xgb
from flwr.client import ClientApp
from flwr.common import ArrayRecord, Context, Message, MetricRecord, RecordDict

from .task import (
    evaluate_booster,
    load_data,
    local_boost_and_slice,
    local_boost_full_model,
    ensure_num_class,
    replace_keys,
    unflatten_dict,
)
from .scenario_a import SCENARIO_NAME, load_scenario_a_data
from .scenario_b import SCENARIO_NAME as SCENARIO_B_NAME, load_scenario_b_data

app = ClientApp()


@app.train()
def train(msg: Message, context: Context) -> Message:
    """Train locally and return the model update for aggregation."""
    partition_id = int(context.node_config["partition-id"])
    num_partitions = int(context.node_config["num-partitions"])
    partition_type = str(context.run_config.get("partition-type", "iid"))
    partition_label_column = str(context.run_config.get("partition-label-column", "label"))
    partition_alpha = float(context.run_config.get("partition-alpha", 0.5))
    partition_min_size = int(context.run_config.get("partition-min-size", 10))
    partition_seed = int(context.run_config.get("partition-seed", 42))
    active_agencies = str(context.run_config.get("active-agencies", "all"))
    agency_data_mode = str(context.run_config.get("agency-data-mode", "default"))
    agency_nodes_per_agency = int(context.run_config.get("agency-nodes-per-agency", 1))
    client_valid_fraction = float(context.run_config.get("client-valid-fraction", 0.0))

    scenario = str(context.run_config.get("scenario", "legacy")).strip().lower()
    if scenario == SCENARIO_NAME:
        artifact_root = str(context.run_config.get("scenario-a-artifact-root", "")).strip()
        if not artifact_root:
            raise ValueError("Scenario A requires scenario-a-artifact-root")
        dtrain, _dvalid, num_train, _ = load_scenario_a_data(Path(artifact_root), partition_id)
    elif scenario == SCENARIO_B_NAME:
        artifact_root = str(context.run_config.get("scenario-b-artifact-root", "")).strip()
        if not artifact_root: raise ValueError("Scenario B requires scenario-b-artifact-root")
        dtrain, _dvalid, num_train, _ = load_scenario_b_data(Path(artifact_root), partition_id)
    else:
        dtrain, _dvalid, num_train, _ = load_data(
            partition_id, num_partitions, valid_fraction=client_valid_fraction, seed=partition_seed,
            partition_type=partition_type, partition_label_column=partition_label_column,
            partition_alpha=partition_alpha, partition_min_size=partition_min_size,
            active_agencies=active_agencies, agency_data_mode=agency_data_mode,
            agency_nodes_per_agency=agency_nodes_per_agency,
        )

    num_local_round = int(context.run_config["local-epochs"])
    cfg = replace_keys(unflatten_dict(dict(context.run_config)))
    params = cfg["params"]
    if scenario in {SCENARIO_NAME, SCENARIO_B_NAME}:
        if int(params.get("num_class", 3)) != 3:
            raise ValueError("Scenario A requires params.num_class=3")
        params["num_class"] = 3
    else:
        ensure_num_class(params, partition_type=partition_type, agency_data_mode=agency_data_mode)

    global_round = int(msg.content["config"]["server-round"])
    federated_strategy = str(context.run_config.get("federated-strategy", "fedxgb_bagging")).strip().lower().replace("-", "_")

    if global_round == 1:
        # First round: initialize a new booster on local data.
        bst = xgb.train(params, dtrain, num_boost_round=num_local_round)
    else:
        # Later rounds: load the global model and continue boosting locally.
        bst_global = xgb.Booster(params=params)
        global_model = bytearray(msg.content["arrays"]["0"].numpy().tobytes())
        bst_global.load_model(global_model)
        if federated_strategy in {"fedxgb_cyclic", "fedxgbcyclic", "cyclic"}:
            bst = local_boost_full_model(bst_global, num_local_round, dtrain)
        elif federated_strategy in {"fedxgb_bagging", "fedxgbbagging", "bagging"}:
            bst = local_boost_and_slice(bst_global, num_local_round, dtrain)
        else:
            raise ValueError(f"Unsupported federated-strategy: {federated_strategy!r}")

    local_model = bst.save_raw("json")
    model_np = np.frombuffer(local_model, dtype=np.uint8)

    model_record = ArrayRecord([model_np])
    metrics = MetricRecord({"num-examples": float(num_train)})
    content = RecordDict({"arrays": model_record, "metrics": metrics})
    return Message(content=content, reply_to=msg)


@app.evaluate()
def evaluate(msg: Message, context: Context) -> Message:
    """Evaluate the received global model on local validation data."""
    partition_id = int(context.node_config["partition-id"])
    num_partitions = int(context.node_config["num-partitions"])
    partition_type = str(context.run_config.get("partition-type", "iid"))
    partition_label_column = str(context.run_config.get("partition-label-column", "label"))
    partition_alpha = float(context.run_config.get("partition-alpha", 0.5))
    partition_min_size = int(context.run_config.get("partition-min-size", 10))
    partition_seed = int(context.run_config.get("partition-seed", 42))
    active_agencies = str(context.run_config.get("active-agencies", "all"))
    agency_data_mode = str(context.run_config.get("agency-data-mode", "default"))
    agency_nodes_per_agency = int(context.run_config.get("agency-nodes-per-agency", 1))
    client_valid_fraction = float(context.run_config.get("client-valid-fraction", 0.0))

    scenario = str(context.run_config.get("scenario", "legacy")).strip().lower()
    if scenario == SCENARIO_NAME:
        artifact_root = str(context.run_config.get("scenario-a-artifact-root", "")).strip()
        if not artifact_root:
            raise ValueError("Scenario A requires scenario-a-artifact-root")
        _dtrain, dvalid, _num_train, num_val = load_scenario_a_data(Path(artifact_root), partition_id)
    elif scenario == SCENARIO_B_NAME:
        artifact_root = str(context.run_config.get("scenario-b-artifact-root", "")).strip()
        if not artifact_root: raise ValueError("Scenario B requires scenario-b-artifact-root")
        _dtrain, dvalid, _num_train, num_val = load_scenario_b_data(Path(artifact_root), partition_id)
    else:
        _dtrain, dvalid, _num_train, num_val = load_data(
            partition_id, num_partitions, valid_fraction=client_valid_fraction, seed=partition_seed,
            partition_type=partition_type, partition_label_column=partition_label_column,
            partition_alpha=partition_alpha, partition_min_size=partition_min_size,
            active_agencies=active_agencies, agency_data_mode=agency_data_mode,
            agency_nodes_per_agency=agency_nodes_per_agency,
        )

    cfg = replace_keys(unflatten_dict(dict(context.run_config)))
    params = cfg["params"]
    if scenario in {SCENARIO_NAME, SCENARIO_B_NAME}:
        if int(params.get("num_class", 3)) != 3:
            raise ValueError("Scenario A requires params.num_class=3")
        params["num_class"] = num_class = 3
    else:
        num_class = ensure_num_class(params, partition_type=partition_type, agency_data_mode=agency_data_mode)

    bst = xgb.Booster(params=params)
    global_model = bytearray(msg.content["arrays"]["0"].numpy().tobytes())
    bst.load_model(global_model)

    scores = evaluate_booster(bst, dvalid, num_class=num_class)
    scores["num-examples"] = float(num_val)

    metric_record = MetricRecord(scores)
    content = RecordDict({"metrics": metric_record})
    return Message(content=content, reply_to=msg)
