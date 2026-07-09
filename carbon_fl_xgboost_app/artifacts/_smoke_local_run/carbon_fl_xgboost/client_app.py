"""Flower client app for local training and evaluation."""

from __future__ import annotations

import numpy as np
import xgboost as xgb
from flwr.client import ClientApp
from flwr.common import ArrayRecord, Context, Message, MetricRecord, RecordDict

from .task import (
    evaluate_booster,
    load_data,
    local_boost_and_slice,
    ensure_num_class,
    replace_keys,
    unflatten_dict,
)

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

    dtrain, _dvalid, num_train, _ = load_data(
        partition_id,
        num_partitions,
        valid_fraction=client_valid_fraction,
        seed=partition_seed,
        partition_type=partition_type,
        partition_label_column=partition_label_column,
        partition_alpha=partition_alpha,
        partition_min_size=partition_min_size,
        active_agencies=active_agencies,
        agency_data_mode=agency_data_mode,
        agency_nodes_per_agency=agency_nodes_per_agency,
    )

    num_local_round = int(context.run_config["local-epochs"])
    cfg = replace_keys(unflatten_dict(dict(context.run_config)))
    params = cfg["params"]
    ensure_num_class(params, partition_type=partition_type, agency_data_mode=agency_data_mode)

    global_round = int(msg.content["config"]["server-round"])

    if global_round == 1:
        # First round: initialize a new booster on local data.
        bst = xgb.train(params, dtrain, num_boost_round=num_local_round)
    else:
        # Later rounds: load the global model and continue boosting locally.
        bst_global = xgb.Booster(params=params)
        global_model = bytearray(msg.content["arrays"]["0"].numpy().tobytes())
        bst_global.load_model(global_model)
        bst = local_boost_and_slice(bst_global, num_local_round, dtrain)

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

    _dtrain, dvalid, _num_train, num_val = load_data(
        partition_id,
        num_partitions,
        valid_fraction=client_valid_fraction,
        seed=partition_seed,
        partition_type=partition_type,
        partition_label_column=partition_label_column,
        partition_alpha=partition_alpha,
        partition_min_size=partition_min_size,
        active_agencies=active_agencies,
        agency_data_mode=agency_data_mode,
        agency_nodes_per_agency=agency_nodes_per_agency,
    )

    cfg = replace_keys(unflatten_dict(dict(context.run_config)))
    params = cfg["params"]
    num_class = ensure_num_class(params, partition_type=partition_type, agency_data_mode=agency_data_mode)

    bst = xgb.Booster(params=params)
    global_model = bytearray(msg.content["arrays"]["0"].numpy().tobytes())
    bst.load_model(global_model)

    scores = evaluate_booster(bst, dvalid, num_class=num_class)
    scores["num-examples"] = float(num_val)

    metric_record = MetricRecord(scores)
    content = RecordDict({"metrics": metric_record})
    return Message(content=content, reply_to=msg)
