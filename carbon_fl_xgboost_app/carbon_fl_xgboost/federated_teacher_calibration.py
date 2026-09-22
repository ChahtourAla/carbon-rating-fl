"""Validation-selected class-aware calibration for federated CADT teachers."""
from __future__ import annotations

from typing import Any

import numpy as np
from sklearn.metrics import accuracy_score, f1_score, precision_recall_fscore_support


class TeacherCalibrationError(ValueError):
    pass


def apply_class_scaling(probabilities: np.ndarray, factors: list[float]) -> np.ndarray:
    values = np.asarray(probabilities, dtype=float)
    scale = np.asarray(factors, dtype=float)
    if values.ndim != 2 or values.shape[1] != 3 or scale.shape != (3,):
        raise TeacherCalibrationError("Class scaling requires N x 3 probabilities and three factors")
    if not np.isfinite(values).all() or not np.isfinite(scale).all() or (scale <= 0).any():
        raise TeacherCalibrationError("Probabilities and class-scaling factors must be finite and positive")
    adjusted = values * scale
    totals = adjusted.sum(axis=1, keepdims=True)
    if (totals <= 0).any():
        raise TeacherCalibrationError("Adjusted probability rows must have positive mass")
    return adjusted / totals


def select_calibration(
    validation_probabilities: np.ndarray,
    validation_labels: np.ndarray,
    cadt_probabilities: np.ndarray,
    policy: dict[str, Any],
) -> tuple[np.ndarray, dict[str, Any]]:
    """Select by validation quality subject to a declared CADT coverage gate.

    CADT labels are never inspected because they do not exist. CADT predictions
    are used only to enforce the declared operational requirement that the
    output contains every tier and is not completely dominated by one tier.
    """
    labels = np.asarray(validation_labels, dtype=int)
    if set(np.unique(labels)) != {0, 1, 2}:
        raise TeacherCalibrationError("Calibration validation data must contain all three tiers")
    candidates = policy.get("candidates", [])
    if not candidates:
        raise TeacherCalibrationError("Calibration requires predefined candidates")
    rows: list[dict[str, Any]] = []
    calibrated_by_id: dict[str, np.ndarray] = {}
    for candidate in candidates:
        candidate_id = str(candidate.get("candidate_id", "")).strip()
        if not candidate_id or candidate_id in calibrated_by_id:
            raise TeacherCalibrationError("Calibration candidate IDs must be non-empty and unique")
        factors = candidate.get("class_factors")
        validation_adjusted = apply_class_scaling(validation_probabilities, factors)
        cadt_adjusted = apply_class_scaling(cadt_probabilities, factors)
        validation_prediction = validation_adjusted.argmax(axis=1)
        cadt_prediction = cadt_adjusted.argmax(axis=1)
        precision, recall, tier_f1, support = precision_recall_fscore_support(
            labels, validation_prediction, labels=[0, 1, 2], zero_division=0
        )
        counts = np.bincount(cadt_prediction, minlength=3)
        row = {
            "candidate_id": candidate_id, "class_factors": [float(x) for x in factors],
            "validation_macro_f1": float(f1_score(labels, validation_prediction, average="macro", zero_division=0)),
            "validation_accuracy": float(accuracy_score(labels, validation_prediction)),
            "validation_per_tier": {
                f"Tier {i + 1}": {"precision": float(precision[i]), "recall": float(recall[i]),
                                  "f1": float(tier_f1[i]), "support": int(support[i])}
                for i in range(3)
            },
            "cadt_tier_counts": {f"Tier {i + 1}": int(counts[i]) for i in range(3)},
            "cadt_dominant_rate": float(counts.max() / counts.sum()),
        }
        rows.append(row); calibrated_by_id[candidate_id] = cadt_adjusted
    best_f1 = max(row["validation_macro_f1"] for row in rows)
    maximum_drop = float(policy["maximum_macro_f1_drop_from_best"])
    minimum_count = int(policy["minimum_cadt_count_per_tier"])
    maximum_dominance = float(policy["maximum_cadt_dominant_tier_rate"])
    minimum_tier_f1 = float(policy.get("minimum_validation_f1_per_tier", 0.0))
    for row in rows:
        row["quality_eligible"] = bool(
            row["validation_macro_f1"] >= best_f1 - maximum_drop
            and min(item["f1"] for item in row["validation_per_tier"].values()) >= minimum_tier_f1
        )
        row["coverage_eligible"] = bool(
            min(row["cadt_tier_counts"].values()) >= minimum_count
            and row["cadt_dominant_rate"] <= maximum_dominance
        )
        row["eligible"] = row["quality_eligible"] and row["coverage_eligible"]
    eligible = [row for row in rows if row["eligible"]]
    if not eligible:
        raise TeacherCalibrationError(
            "No validation-supported calibration candidate satisfies the declared all-tier CADT coverage gate"
        )
    selected = sorted(eligible, key=lambda row: (
        -row["validation_macro_f1"], -row["validation_accuracy"], row["candidate_id"]
    ))[0]
    report = {
        "selection_source": "human_validation_quality_with_unlabeled_cadt_coverage_gate",
        "legacy_labels_used": False, "final_test_accessed": False,
        "best_validation_macro_f1_across_candidates": best_f1,
        "constraints": {"maximum_macro_f1_drop_from_best": maximum_drop,
                        "minimum_validation_f1_per_tier": minimum_tier_f1,
                        "minimum_cadt_count_per_tier": minimum_count,
                        "maximum_cadt_dominant_tier_rate": maximum_dominance},
        "selected_candidate": selected, "candidates": rows,
    }
    return calibrated_by_id[selected["candidate_id"]], report
