"""Fixed-policy diagnostic training, reusing the validated tree-update primitives."""
from __future__ import annotations

import hashlib
import warnings

import numpy as np
import pandas as pd
import xgboost as xgb
from scipy import sparse
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from ..multiclass_fedxgb_bagging import _aggregate_multiclass_bagging
from ..task import local_boost_and_slice, local_boost_full_model
from .common import metrics


class FixedHashEncoder:
    """Per-field stable hash blocks; no fitted category vocabulary or scaling.

    Sparse missing numeric entries represent missing values to XGBoost. Explicit
    numeric zero is stored, preserving its distinct meaning. Evaluation uses a
    declared pooled imputer or a fixed zero fallback in the local condition.
    """
    def __init__(self, numeric, categorical, bins=128, medians=None):
        self.numeric = list(numeric)
        self.categorical = list(categorical)
        self.bins = bins
        self.medians = np.asarray(medians if medians is not None else np.zeros(len(numeric)), dtype=float)

    def transform(self, frame):
        vals = frame[self.numeric].apply(pd.to_numeric, errors="coerce").to_numpy(float)
        vals = np.where(np.isfinite(vals), vals, self.medians)
        rows = np.repeat(np.arange(len(frame)), len(self.numeric)).tolist()
        cols = np.tile(np.arange(len(self.numeric)), len(frame)).tolist()
        data = vals.ravel().tolist()
        for j, name in enumerate(self.categorical):
            for i, value in enumerate(frame[name]):
                token = "__MISSING__" if pd.isna(value) else str(value).strip()
                h = int.from_bytes(hashlib.sha256(token.encode()).digest()[:8], "big") % self.bins
                rows.append(i); cols.append(len(self.numeric)+j*self.bins+h); data.append(1.0)
        return sparse.csr_matrix((data, (rows, cols)), shape=(len(frame), len(self.numeric)+len(self.categorical)*self.bins))


def median_values(frame, numeric):
    # All-missing training fields have a fixed 0 fallback, never evaluation-derived.
    return frame[numeric].apply(pd.to_numeric, errors="coerce").replace([np.inf, -np.inf], np.nan).median().fillna(0).to_numpy()


def encoders(clients, reference, numeric, categorical, policy, bins=128):
    if policy == "onehot":
        prep = ColumnTransformer([
            ("numeric", Pipeline([("imputer", SimpleImputer(strategy="median", keep_empty_features=True)),
                                  ("scale", StandardScaler())]), numeric),
            ("categorical", Pipeline([("imputer", SimpleImputer(strategy="most_frequent", keep_empty_features=True)),
                                      ("onehot", OneHotEncoder(handle_unknown="ignore"))]), categorical)])
        prep.fit(reference[numeric+categorical])
        return {k: prep for k in clients}, prep
    if policy not in {"hash_pooled", "hash_local"}:
        raise ValueError(f"Unknown encoder policy {policy}")
    medians = median_values(reference, numeric) if policy == "hash_pooled" else np.zeros(len(numeric))
    evaluation = FixedHashEncoder(numeric, categorical, bins, medians)
    local = {k: FixedHashEncoder(numeric, categorical, bins,
             median_values(f, numeric) if policy == "hash_local" else medians) for k, f in clients.items()}
    return local, evaluation


def balanced(frame):
    counts = frame.y_encoded.value_counts()
    return frame.y_encoded.map({c: len(frame)/(len(counts)*n) for c, n in counts.items()}).to_numpy(float)


def assert_isolation(clients, validation, locked_ids):
    val = set(validation.project_group_id.astype(str))
    locked = set(map(str, locked_ids))
    if val & locked or validation.project_group_id.duplicated().any():
        raise ValueError("Validation overlap or duplicates")
    for name, frame in clients.items():
        if frame.empty or set(frame.split) != {"train"}:
            raise ValueError(f"Client {name} is empty or not train-only")
        if set(frame.project_group_id.astype(str)) & (val | locked):
            raise ValueError("Client contains evaluation project")


def train(clients, validation, client_encoders, evaluation_encoder, policy, seed, strategy, classes):
    params = dict(policy["parameters"], seed=seed, num_class=classes, objective="multi:softprob")
    matrices = {k: xgb.DMatrix(client_encoders[k].transform(f), label=f.y_encoded,
                              weight=f.sample_weight) for k, f in clients.items()}
    val = xgb.DMatrix(evaluation_encoder.transform(validation))
    history, raw, best, best_score, stale = [], None, None, -1.0, 0
    for cycle in range(1, policy["cycles"]+1):
        if strategy == "central":
            if len(matrices) != 1:
                raise ValueError("Central training requires exactly one matrix")
            raw = bytes(xgb.train(params, next(iter(matrices.values())), num_boost_round=policy["local_rounds"],
                                  xgb_model=bytearray(raw) if raw else None).save_raw("json"))
        elif strategy == "bagging":
            next_raw = raw
            for key in sorted(matrices):
                if raw is None:
                    update = xgb.train(params, matrices[key], num_boost_round=policy["local_rounds"])
                else:
                    base = xgb.Booster(params=params); base.load_model(bytearray(raw)); base.set_param(params)
                    update = local_boost_and_slice(base, policy["local_rounds"], matrices[key])
                next_raw = _aggregate_multiclass_bagging(next_raw, bytes(update.save_raw("json")))
            raw = next_raw
        elif strategy == "cyclic":
            keys = sorted(matrices); offset = (seed+cycle-1) % len(keys)
            for key in keys[offset:]+keys[:offset]:
                if raw is None:
                    model = xgb.train(params, matrices[key], num_boost_round=policy["local_rounds"])
                else:
                    model = xgb.Booster(params=params); model.load_model(bytearray(raw)); model.set_param(params)
                    model = local_boost_full_model(model, policy["local_rounds"], matrices[key])
                raw = bytes(model.save_raw("json"))
        else:
            raise ValueError(strategy)
        model = xgb.Booster(); model.load_model(bytearray(raw))
        prob = model.predict(val)
        score = metrics(validation.y_encoded, prob.argmax(1), classes)["macro_f1"]
        history.append({"cycle": cycle, "validation_macro_f1": score, "boosted_rounds": model.num_boosted_rounds()})
        if score > best_score + 1e-12:
            best, best_score, stale = raw, score, 0
        else:
            stale += 1
        if cycle >= policy["minimum_cycles"] and stale >= policy["patience"]:
            break
    model = xgb.Booster(); model.load_model(bytearray(best))
    return model, history
