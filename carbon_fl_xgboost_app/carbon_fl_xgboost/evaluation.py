"""Common fixed-order multiclass evaluation for every experiment family."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Iterable

import numpy as np
from sklearn.metrics import accuracy_score, balanced_accuracy_score, confusion_matrix, precision_recall_fscore_support

from .feature_schema import REPO_ROOT

DEFAULT_CONFIG = REPO_ROOT / "configs" / "evaluation_v1.json"


class EvaluationError(ValueError):
    pass


def load_evaluation_config(path: Path = DEFAULT_CONFIG) -> dict[str, Any]:
    from .embedded_deployment_config import enabled
    if enabled() and path == DEFAULT_CONFIG and not path.is_file():
        from .embedded_deployment_config import CONFIGS
        config = CONFIGS["evaluation_v1"]
    else:
        config = json.loads(path.read_text(encoding="utf-8"))
    if config.get("schema_version") != "1.0":
        raise EvaluationError("Evaluation configuration schema_version must be 1.0")
    if config.get("class_order") != ["Tier 1", "Tier 2", "Tier 3"]:
        raise EvaluationError("Class order must be exactly Tier 1, Tier 2, Tier 3")
    formats = config.get("label_formats", {})
    if set(formats) != {"encoded", "tier_name", "tier_number"}:
        raise EvaluationError("Evaluation label formats are incomplete")
    return config


def _to_list(values: Iterable[Any]) -> list[Any]:
    if isinstance(values, np.ndarray):
        return values.reshape(-1).tolist()
    return list(values)


def _normalize_labels(values: Iterable[Any], label_format: str, config: dict[str, Any]) -> np.ndarray:
    if label_format not in config["label_formats"]:
        raise EvaluationError(f"Unknown label_format {label_format!r}; choose encoded, tier_name, or tier_number")
    class_order = config["class_order"]
    declared = config["label_formats"][label_format]
    reverse = {declared[name]: index for index, name in enumerate(class_order)}
    normalized = []
    unknown = []
    for value in _to_list(values):
        scalar = value.item() if isinstance(value, np.generic) else value
        if scalar not in reverse:
            unknown.append(scalar)
        else:
            normalized.append(reverse[scalar])
    if unknown:
        raise EvaluationError(f"Labels are invalid for format {label_format!r}: {sorted({str(x) for x in unknown})}")
    return np.asarray(normalized, dtype=int)


def evaluate_multiclass(
    y_true: Iterable[Any],
    y_pred: Iterable[Any],
    *,
    label_format: str = "encoded",
    config: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Evaluate predictions in fixed Tier 1/Tier 2/Tier 3 order."""
    policy = config or load_evaluation_config()
    true = _normalize_labels(y_true, label_format, policy)
    pred = _normalize_labels(y_pred, label_format, policy)
    if true.size == 0:
        raise EvaluationError("Cannot evaluate an empty target array")
    if true.shape != pred.shape:
        raise EvaluationError(f"y_true and y_pred lengths differ: {true.size} != {pred.size}")

    labels = np.arange(3, dtype=int)
    names = list(policy["class_order"])
    zero_division = int(policy["zero_division"])
    precision, recall, f1, support = precision_recall_fscore_support(
        true, pred, labels=labels, average=None, zero_division=zero_division
    )
    macro_precision, macro_recall, macro_f1, _ = precision_recall_fscore_support(
        true, pred, labels=labels, average="macro", zero_division=zero_division
    )
    _, _, weighted_f1, _ = precision_recall_fscore_support(
        true, pred, labels=labels, average="weighted", zero_division=zero_division
    )
    true_present = set(np.unique(true).tolist())
    pred_present = set(np.unique(pred).tolist())
    absent_true = [names[index] for index in labels if index not in true_present]
    absent_predicted = [names[index] for index in labels if index not in pred_present]
    warnings = []
    if absent_true:
        warnings.append("No true samples for: " + ", ".join(absent_true))
    if absent_predicted:
        warnings.append("No predictions for: " + ", ".join(absent_predicted))

    per_tier = {
        names[index]: {
            "precision": float(precision[index]),
            "recall": float(recall[index]),
            "f1": float(f1[index]),
            "support": int(support[index]),
        }
        for index in labels
    }
    return {
        "evaluation_version": policy["evaluation_version"],
        "label_order": names,
        "input_label_format": label_format,
        "sample_count": int(true.size),
        "metrics": {
            "accuracy": float(accuracy_score(true, pred)),
            "balanced_accuracy": float(balanced_accuracy_score(true, pred)),
            "macro_precision": float(macro_precision),
            "macro_recall": float(macro_recall),
            "macro_f1": float(macro_f1),
            "weighted_f1": float(weighted_f1),
        },
        "per_tier": per_tier,
        "confusion_matrix": {
            "labels": names,
            "matrix": confusion_matrix(true, pred, labels=labels).astype(int).tolist(),
        },
        "conditions": {
            "absent_true_classes": absent_true,
            "absent_predicted_classes": absent_predicted,
            "zero_division": zero_division,
            "warnings": warnings,
        },
    }


def flatten_evaluation_metrics(result: dict[str, Any]) -> dict[str, Any]:
    """Flatten one structured result into a single CSV-compatible row."""
    flat: dict[str, Any] = {
        "evaluation_version": result["evaluation_version"],
        "input_label_format": result["input_label_format"],
        "sample_count": int(result["sample_count"]),
        **{name: float(value) for name, value in result["metrics"].items()},
    }
    for tier_name, values in result["per_tier"].items():
        prefix = tier_name.lower().replace(" ", "_")
        for metric, value in values.items():
            flat[f"{prefix}_{metric}"] = int(value) if metric == "support" else float(value)
    flat["confusion_matrix"] = json.dumps(result["confusion_matrix"]["matrix"], separators=(",", ":"))
    flat["absent_true_classes"] = json.dumps(result["conditions"]["absent_true_classes"], separators=(",", ":"))
    flat["absent_predicted_classes"] = json.dumps(result["conditions"]["absent_predicted_classes"], separators=(",", ":"))
    flat["evaluation_warnings"] = json.dumps(result["conditions"]["warnings"], separators=(",", ":"))
    return flat
