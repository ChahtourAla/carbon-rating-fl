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


class AggregationValidationError(ValueError):
    """Raised when an XGBoost client update cannot be aggregated safely."""


def _parse_and_validate_model(raw: bytes, *, role: str) -> tuple[dict, dict[str, object]]:
    if not isinstance(raw, (bytes, bytearray)) or not raw:
        raise AggregationValidationError(f"{role} model update must be non-empty JSON bytes")
    try:
        document = json.loads(bytearray(raw))
        learner = document["learner"]
        model = learner["gradient_booster"]["model"]
        params = learner["learner_model_param"]
        objective = learner["objective"]["name"]
        booster_name = learner["gradient_booster"]["name"]
        num_class = int(params["num_class"])
        num_feature = int(params["num_feature"])
        num_target = int(params["num_target"])
        num_trees = int(model["gbtree_model_param"]["num_trees"])
        trees = model["trees"]
        tree_info = model["tree_info"]
        pointers = [int(value) for value in model["iteration_indptr"]]
    except (json.JSONDecodeError, KeyError, TypeError, ValueError) as exc:
        raise AggregationValidationError(f"Malformed {role} XGBoost JSON model: {exc}") from exc
    if objective not in {"multi:softprob", "multi:softmax"} or num_class < 2:
        raise AggregationValidationError(
            f"{role} update is not a multiclass model: objective={objective!r}, num_class={num_class}"
        )
    try:
        objective_num_class = int(learner["objective"]["softmax_multiclass_param"]["num_class"])
    except (KeyError, TypeError, ValueError) as exc:
        raise AggregationValidationError(f"Malformed {role} multiclass objective metadata: {exc}") from exc
    if objective_num_class != num_class:
        raise AggregationValidationError(
            f"{role} objective num_class={objective_num_class} disagrees with learner num_class={num_class}"
        )
    if booster_name != "gbtree":
        raise AggregationValidationError(f"{role} update requires gbtree, received {booster_name!r}")
    if len(trees) != num_trees or len(tree_info) != num_trees:
        raise AggregationValidationError(
            f"Inconsistent {role} tree arrays: declared={num_trees}, trees={len(trees)}, tree_info={len(tree_info)}"
        )
    try:
        tree_ids = [int(tree["id"]) for tree in trees]
        class_ids = [int(value) for value in tree_info]
    except (KeyError, TypeError, ValueError) as exc:
        raise AggregationValidationError(f"Invalid {role} tree IDs or class metadata: {exc}") from exc
    if len(set(tree_ids)) != len(tree_ids) or tree_ids != list(range(num_trees)):
        raise AggregationValidationError(f"{role} tree IDs must be unique and contiguous from zero")
    if not pointers or pointers[0] != 0 or pointers[-1] != num_trees:
        raise AggregationValidationError(
            f"Invalid {role} iteration pointers: must start at 0 and end at {num_trees}, received {pointers}"
        )
    if any(right <= left for left, right in zip(pointers, pointers[1:])):
        raise AggregationValidationError(f"{role} iteration pointers must be strictly increasing")
    for start, end in zip(pointers, pointers[1:]):
        round_classes = class_ids[start:end]
        if round_classes != list(range(num_class)):
            raise AggregationValidationError(
                f"Invalid {role} class metadata for trees {start}:{end}; expected one ordered tree "
                f"for each class 0..{num_class - 1}, received {round_classes}"
            )
    metadata: dict[str, object] = {
        "objective": objective, "booster": booster_name, "num_class": num_class,
        "num_feature": num_feature, "num_target": num_target,
    }
    return document, metadata


def _assert_compatible(previous: dict[str, object], current: dict[str, object]) -> None:
    mismatches = {
        key: (previous[key], current[key])
        for key in ("objective", "booster", "num_class", "num_feature", "num_target")
        if previous[key] != current[key]
    }
    if mismatches:
        raise AggregationValidationError(f"Incompatible multiclass client update metadata: {mismatches}")


def _aggregate_multiclass_bagging(
    bst_prev_org: bytes | None,
    bst_curr_org: bytes,
) -> bytes:
    """Append all trees and iteration pointers from a client XGBoost update."""
    bst_curr, curr_metadata = _parse_and_validate_model(bst_curr_org, role="client")
    if not bst_prev_org:
        return bst_curr_org

    bst_prev, prev_metadata = _parse_and_validate_model(bst_prev_org, role="global")
    _assert_compatible(prev_metadata, curr_metadata)

    prev_model = bst_prev["learner"]["gradient_booster"]["model"]
    curr_model = bst_curr["learner"]["gradient_booster"]["model"]

    prev_num_trees = int(prev_model["gbtree_model_param"]["num_trees"])
    curr_num_trees = int(curr_model["gbtree_model_param"]["num_trees"])

    curr_trees = curr_model["trees"]
    curr_tree_info = curr_model["tree_info"]
    curr_indptr = curr_model["iteration_indptr"]

    for offset, tree in enumerate(curr_trees):
        tree["id"] = prev_num_trees + offset
        prev_model["trees"].append(tree)

    prev_model["tree_info"].extend(curr_tree_info)

    prev_last = int(prev_model["iteration_indptr"][-1])
    for curr_ptr in curr_indptr[1:]:
        prev_model["iteration_indptr"].append(prev_last + int(curr_ptr))

    prev_model["gbtree_model_param"]["num_trees"] = str(prev_num_trees + curr_num_trees)
    aggregated = bytes(json.dumps(bst_prev, separators=(",", ":")), "utf-8")
    _parse_and_validate_model(aggregated, role="aggregated")
    return aggregated


class MulticlassFedXgbBagging(FedXgbBagging):
    """FedXgbBagging with correct multiclass update aggregation."""

    current_bst: bytes | None = None
    parity_order: bool = False
    parity_partition_order: tuple[int, ...] = (0, 1, 2)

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

        if self.parity_order:
            valid_replies = _ordered_partition_replies(valid_replies, self.parity_partition_order)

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


def _ordered_partition_replies(replies: Iterable[Message], order: tuple[int, ...] = (0, 1, 2)) -> list[Message]:
    """Require one successful reply from each fixed agency before aggregation."""
    if sorted(order) != [0, 1, 2]:
        raise ValueError("Parity partition order must be a permutation of 0, 1 and 2")
    ordered = []
    for reply in replies:
        records = reply.content.metric_records
        if "metrics" not in records or "partition-id" not in records["metrics"]:
            raise ValueError("Parity aggregation requires a partition-id in every reply")
        value = records["metrics"]["partition-id"]
        if isinstance(value, bool) or not isinstance(value, int) or value not in (0, 1, 2):
            raise ValueError("Invalid parity partition-id")
        ordered.append((value, reply))
    if sorted(partition for partition, _ in ordered) != [0, 1, 2]:
        raise ValueError("Parity aggregation requires exactly one reply for each partition 0, 1 and 2")
    position = {partition: index for index, partition in enumerate(order)}
    return [reply for _, reply in sorted(ordered, key=lambda item: position[item[0]])]
