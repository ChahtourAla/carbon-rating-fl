"""FedXgbBagging variant that correctly appends multiclass XGBoost updates.

Flower's built-in FedXgbBagging assumes each client update contains one tree
block per boosting iteration. For multiclass objectives such as
``multi:softprob``, one boosting iteration contains ``num_class`` trees, so the
default aggregation ends up appending only part of the update. This degrades the
global model and can lead to unstable runs.
"""

from __future__ import annotations

import json
from collections.abc import Iterable
from typing import cast

import numpy as np
from flwr.common import ArrayRecord, ConfigRecord, Message, MetricRecord
from flwr.server import Grid
from flwr.serverapp.strategy import FedXgbBagging

from flwr.serverapp.exception import InconsistentMessageReplies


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

    prev_model["gbtree_model_param"]["num_trees"] = str(prev_num_trees + curr_num_trees)
    return bytes(json.dumps(bst_prev), "utf-8")


class MulticlassFedXgbBagging(FedXgbBagging):
    """FedXgbBagging with correct multiclass update aggregation."""

    current_bst: bytes | None = None

    def _ensure_single_array(self, arrays: ArrayRecord) -> None:
        n = len(arrays)
        if n != 1:
            raise InconsistentMessageReplies(
                reason="Expected exactly one Array in ArrayRecord. Skipping aggregation."
            )

    def configure_train(
        self, server_round: int, arrays: ArrayRecord, config: ConfigRecord, grid: Grid
    ) -> Iterable[Message]:
        self._ensure_single_array(arrays)
        self.current_bst = arrays["0"].numpy().tobytes()
        return super().configure_train(server_round, arrays, config, grid)

    def aggregate_train(
        self,
        server_round: int,
        replies: Iterable[Message],
    ) -> tuple[ArrayRecord | None, MetricRecord | None]:
        valid_replies, _ = self._check_and_log_replies(replies, is_train=True)

        arrays, metrics = None, None
        if valid_replies:
            reply_contents = [msg.content for msg in valid_replies]
            array_record_key = next(iter(reply_contents[0].array_records.keys()))

            for content in reply_contents:
                self._ensure_single_array(cast(ArrayRecord, content[array_record_key]))
                bst = content[array_record_key]["0"].numpy().tobytes()  # type: ignore[union-attr]
                self.current_bst = _aggregate_multiclass_bagging(self.current_bst, bst)

            if self.current_bst is not None:
                arrays = ArrayRecord([np.frombuffer(self.current_bst, dtype=np.uint8)])

            metrics = self.train_metrics_aggr_fn(
                reply_contents,
                self.weighted_by_key,
            )
        return arrays, metrics
