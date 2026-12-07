"""Model transport and local training shared by V7 Flower and audit helpers."""

from __future__ import annotations

import zlib

import numpy as np
import xgboost as xgb
from sklearn.metrics import accuracy_score, f1_score


def _pred_to_labels(pred: np.ndarray, num_class: int) -> np.ndarray:
    if pred.ndim == 1:
        if num_class > 1 and pred.size % num_class == 0:
            reshaped = pred.reshape(-1, num_class)
            if np.allclose(reshaped.sum(axis=1), 1.0, atol=1e-3):
                return reshaped.argmax(axis=1)
        if num_class <= 2:
            if np.issubdtype(pred.dtype, np.integer):
                return pred.astype(int)
            return (pred >= 0.5).astype(int)
        return pred.astype(int)
    return pred.argmax(axis=1)


def evaluate_booster(
    bst: xgb.Booster, dmat: xgb.DMatrix, num_class: int
) -> dict[str, float]:
    pred = bst.predict(dmat)
    y_true = dmat.get_label().astype(int)
    y_pred = _pred_to_labels(pred, num_class=num_class)
    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "f1_macro": float(f1_score(y_true, y_pred, average="macro")),
        "f1_weighted": float(f1_score(y_true, y_pred, average="weighted")),
    }


def compress_model_bytes(raw_model: bytes) -> bytes:
    if not raw_model:
        return raw_model
    return zlib.compress(raw_model, level=6)


def decompress_model_bytes(model_payload: bytes) -> bytes:
    if not model_payload:
        return model_payload
    try:
        return zlib.decompress(model_payload)
    except zlib.error:
        return model_payload


def model_payload_to_ndarray(model_payload: bytes) -> np.ndarray:
    return np.frombuffer(model_payload, dtype=np.uint8).copy()


def ndarray_to_model_payload(array: np.ndarray) -> bytes:
    return np.asarray(array, dtype=np.uint8).tobytes()


def local_boost_and_slice(
    bst_input: xgb.Booster, num_local_round: int, dtrain: xgb.DMatrix
) -> xgb.Booster:
    for _ in range(num_local_round):
        bst_input.update(dtrain, bst_input.num_boosted_rounds())
    start = bst_input.num_boosted_rounds() - num_local_round
    end = bst_input.num_boosted_rounds()
    return bst_input[start:end]
