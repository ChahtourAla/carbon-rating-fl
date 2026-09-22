"""Rizemind-backed Flower client for carbon FL XGBoost training."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

from eth_account import Account
from flwr.client import ClientApp, NumPyClient
from flwr.common import Context, NDArrays
from rizemind.authentication.authentication_mod import authentication_mod
from rizemind.authentication.config import ACCOUNT_CONFIG_STATE_KEY
from rizemind.authentication.notary.model.mod import model_notary_mod
from rizemind.strategies.contribution.shapley.decentralized.shapley_value_client import (
    DecentralShapleyValueClient,
)
from rizemind.web3.config import WEB3_CONFIG_STATE_KEY, Web3Config

from src.runtime_config import build_client_account_config, load_runtime_toml_config

if TYPE_CHECKING:
    import xgboost as xgb


class FlowerClient(NumPyClient):
    """NumPyClient wrapper around the carbon XGBoost local training logic."""

    def __init__(
        self,
        *,
        partition_id: int,
        num_partitions: int,
        run_config: dict[str, bool | float | int | str],
    ) -> None:
        self.partition_id = partition_id
        self.num_partitions = num_partitions
        self.run_config = run_config
        self._loaded = False
        self._np: Any | None = None
        self._xgb: Any | None = None
        self.dtrain: xgb.DMatrix | None = None
        self.dvalid: xgb.DMatrix | None = None
        self.params: dict[str, object] | None = None
        self.num_local_round = 0
        self.num_class = 0

    def _ensure_loaded(self) -> None:
        if self._loaded:
            return

        import numpy as np
        import xgboost as xgb

        from src.task import (
            compress_model_bytes,
            decompress_model_bytes,
            ensure_num_class,
            load_data,
            model_payload_to_ndarray,
            ndarray_to_model_payload,
            replace_keys,
            unflatten_dict,
        )

        partition_type = str(self.run_config.get("partition-type", "iid"))
        partition_label_column = str(
            self.run_config.get("partition-label-column", "label")
        )
        partition_alpha = float(self.run_config.get("partition-alpha", 0.5))
        partition_min_size = int(self.run_config.get("partition-min-size", 10))
        partition_seed = int(self.run_config.get("partition-seed", 42))
        active_agencies = str(self.run_config.get("active-agencies", "all"))
        agency_data_mode = str(self.run_config.get("agency-data-mode", "default"))
        agency_nodes_per_agency = int(
            self.run_config.get("agency-nodes-per-agency", 1)
        )
        client_valid_fraction = float(
            self.run_config.get("client-valid-fraction", 0.0)
        )
        self.num_local_round = int(self.run_config["local-epochs"])

        self.dtrain, self.dvalid, _num_train, _num_val = load_data(
            partition_id=self.partition_id,
            num_partitions=self.num_partitions,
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

        cfg = replace_keys(unflatten_dict(dict(self.run_config)))
        self.params = dict(cfg["params"])
        self.num_class = ensure_num_class(
            self.params,
            partition_type=partition_type,
            agency_data_mode=agency_data_mode,
        )
        self._np = np
        self._xgb = xgb
        self._compress_model_bytes = compress_model_bytes
        self._decompress_model_bytes = decompress_model_bytes
        self._model_payload_to_ndarray = model_payload_to_ndarray
        self._ndarray_to_model_payload = ndarray_to_model_payload
        self._loaded = True

    def fit(
        self,
        parameters: NDArrays,
        config: dict[str, bool | bytes | float | int | str],
    ) -> tuple[NDArrays, int, dict[str, bool | bytes | float | int | str]]:
        self._ensure_loaded()
        assert self.dtrain is not None
        assert self.params is not None
        assert self._np is not None
        assert self._xgb is not None

        from src.task import local_boost_and_slice

        if not parameters or len(parameters[0]) == 0:
            bst = self._xgb.train(
                self.params,
                self.dtrain,
                num_boost_round=self.num_local_round,
            )
        else:
            bst_global = self._xgb.Booster(params=self.params)
            global_payload = self._ndarray_to_model_payload(parameters[0])
            global_model = self._decompress_model_bytes(global_payload)
            bst_global.load_model(bytearray(global_model))
            bst = local_boost_and_slice(
                bst_global,
                self.num_local_round,
                self.dtrain,
            )

        local_model = bst.save_raw("json")
        model_payload = self._compress_model_bytes(local_model)
        model_np = self._model_payload_to_ndarray(model_payload)
        return [model_np], int(self.dtrain.num_row()), {}

    def evaluate(
        self,
        parameters: NDArrays,
        config: dict[str, bool | bytes | float | int | str],
    ) -> tuple[float, int, dict[str, bool | bytes | float | int | str]]:
        self._ensure_loaded()
        assert self.dvalid is not None
        assert self.params is not None
        assert self._xgb is not None

        from src.task import evaluate_booster

        if not parameters or len(parameters[0]) == 0:
            return 1.0, int(self.dvalid.num_row()), {
                "accuracy": 0.0,
                "f1_macro": 0.0,
                "f1_weighted": 0.0,
            }

        bst = self._xgb.Booster(params=self.params)
        model_payload = self._ndarray_to_model_payload(parameters[0])
        model_bytes = self._decompress_model_bytes(model_payload)
        bst.load_model(bytearray(model_bytes))
        scores = evaluate_booster(bst, self.dvalid, num_class=self.num_class)
        loss = 1.0 - float(scores["f1_macro"])
        return loss, int(self.dvalid.num_row()), scores


def client_fn(context: Context):
    partition_id = int(context.node_config["partition-id"])
    num_partitions = int(context.node_config["num-partitions"])

    toml_config = load_runtime_toml_config(run_config=context.run_config)
    account_config = build_client_account_config(
        toml_config,
        partition_id=partition_id,
    )
    context.state.config_records[ACCOUNT_CONFIG_STATE_KEY] = (
        account_config.to_config_record()
    )
    web3_config = Web3Config(**toml_config.get("tool.web3"))
    context.state.config_records[WEB3_CONFIG_STATE_KEY] = web3_config.to_config_record()

    flwr_client = FlowerClient(
        partition_id=partition_id,
        num_partitions=num_partitions,
        run_config=dict(context.run_config),
    )
    shapley_client = DecentralShapleyValueClient(flwr_client)
    return shapley_client.to_client()


Account.enable_unaudited_hdwallet_features()
app = ClientApp(
    client_fn=client_fn,
    mods=[
        authentication_mod,
        model_notary_mod,
    ],
)
