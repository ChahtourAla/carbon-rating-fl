from __future__ import annotations

import hashlib
import json
import os
import time
import traceback
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import confusion_matrix, precision_recall_fscore_support

ROOT = Path(__file__).resolve().parents[3]
APP = ROOT / "carbon_fl_xgboost_app"
NOTE = ("Exploratory follow-up on an already examined project pool. +/- is sample SD across "
        "overlapping splits, not a confidence interval. Bootstrap intervals are conditional on "
        "fitted predictions and do not include retraining uncertainty. No equivalence or causal claim.")


def read(path):
    return json.loads(Path(path).read_text(encoding="utf-8-sig"))


def digest(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def fingerprint(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, default=str).encode()).hexdigest()


def write(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(value, indent=2, sort_keys=True, allow_nan=False, default=str) + "\n", encoding="utf-8")
    os.replace(tmp, path)


def now():
    return datetime.now(timezone.utc).isoformat()


def metrics(y, pred, classes):
    y, pred = np.asarray(y, dtype=int), np.asarray(pred, dtype=int)
    if not len(y) or not set(y).issubset(range(classes)) or not set(pred).issubset(range(classes)):
        raise ValueError("Empty evaluation or invalid class labels")
    p, r, f, n = precision_recall_fscore_support(y, pred, labels=list(range(classes)), zero_division=0)
    result = {"macro_f1": float(f.mean()), "accuracy": float((y == pred).mean()),
              "weighted_f1": float(np.dot(f, n) / n.sum()), "rows": len(y),
              "balanced_accuracy": float(r[n > 0].mean()),
              "confusion_matrix": confusion_matrix(y, pred, labels=list(range(classes))).tolist()}
    for c in range(classes):
        result.update({f"tier_{c+1}_f1": float(f[c]), f"tier_{c+1}_precision": float(p[c]),
                       f"tier_{c+1}_recall": float(r[c]), f"tier_{c+1}_support": int(n[c])})
    return result


def predictions(frame, probabilities, *, seed, experiment, split, lineage, target_policy="three"):
    prob = np.asarray(probabilities, dtype=float)
    if prob.ndim != 2 or len(prob) != len(frame) or prob.shape[1] not in (2, 3):
        raise ValueError("Probability shape does not match frame/classes")
    if not np.isfinite(prob).all() or (prob < 0).any() or (prob > 1).any() or not np.allclose(prob.sum(1), 1, atol=1e-5):
        raise ValueError("Invalid probability values")
    out = pd.DataFrame({"project_id": frame.project_group_id.astype(str).to_numpy(),
                        "seed": seed, "split": split, "experiment": experiment,
                        "true_label": frame.y_encoded.astype(int).to_numpy(),
                        "predicted_label": prob.argmax(1), "lineage": lineage,
                        "target_policy": target_policy})
    for c in range(prob.shape[1]):
        out[f"probability_{c}"] = prob[:, c]
    validate_predictions(out)
    return out


def validate_predictions(frame):
    required = {"project_id", "seed", "split", "experiment", "true_label", "predicted_label", "target_policy"}
    if not required <= set(frame) or frame.empty or frame.project_id.isna().any():
        raise ValueError("Incomplete prediction schema")
    if frame.duplicated(["seed", "split", "project_id"]).any():
        raise ValueError("Duplicate evaluation project")
    cols = sorted(c for c in frame if c.startswith("probability_"))
    if cols != [f"probability_{i}" for i in range(len(cols))] or len(cols) not in (2, 3):
        raise ValueError("Invalid probability class order")
    p = frame[cols].to_numpy(float)
    if not np.isfinite(p).all() or (p < 0).any() or (p > 1).any() or not np.allclose(p.sum(1), 1, atol=1e-5):
        raise ValueError("Invalid probabilities")
    if not np.array_equal(p.argmax(1), frame.predicted_label.to_numpy()):
        raise ValueError("Prediction/probability mismatch")
    if not set(frame.true_label).issubset(range(len(cols))):
        raise ValueError("Target outside probability class order")
    return len(cols)


def aligned(left, right):
    if validate_predictions(left) != validate_predictions(right):
        raise ValueError("Different prediction tasks")
    keys = ["seed", "split", "project_id"]
    a, b = (f.sort_values(keys).reset_index(drop=True) for f in (left, right))
    if not a[keys + ["true_label", "target_policy"]].equals(b[keys + ["true_label", "target_policy"]]):
        raise ValueError("Paired predictions must have identical projects, splits and targets")
    return a, b


def verify_task(path):
    record = read(path)
    if record["status"] != "complete":
        return False
    for name, sha in record["outputs"].items():
        p = Path(path).parent / name
        if not p.is_file() or digest(p) != sha:
            raise ValueError(f"Completed artifact changed: {p}")
    return True


@contextmanager
def task(directory, signature):
    """Never reuse partial results. Preserve failed attempts; validate completed ones."""
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    status = directory / "status.json"
    if status.exists():
        old = read(status)
        if old["signature"] != signature:
            raise ValueError(f"Incompatible resume: {directory}")
        if verify_task(status):
            yield None
            return
    attempts = directory / "attempts"
    attempts.mkdir(exist_ok=True)
    work = attempts / f"{time.time_ns()}"
    work.mkdir()
    record = {"signature": signature, "status": "running", "started_utc": now(), "attempt": str(work)}
    write(status, record)
    start = time.monotonic()
    try:
        yield work
        record.update(status="complete", elapsed_seconds=time.monotonic()-start,
                      outputs={str(p.relative_to(directory)): digest(p) for p in work.rglob("*") if p.is_file()})
        write(status, record)
    except BaseException as exc:
        record.update(status="failed", error=str(exc), traceback=traceback.format_exc(), elapsed_seconds=time.monotonic()-start)
        write(status, record)
        raise


def completed(directory):
    path = Path(directory) / "status.json"
    if not path.exists() or not verify_task(path):
        raise ValueError(f"Dependency incomplete: {directory}")
    return Path(read(path)["attempt"])
