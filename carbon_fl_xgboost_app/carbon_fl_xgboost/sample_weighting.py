"""Explicit, auditable human and pseudo-labeled CADT training weights."""
from __future__ import annotations
import json
import copy
from pathlib import Path
from typing import Any
import numpy as np
import pandas as pd
from .feature_schema import REPO_ROOT

DEFAULT_CONFIG = REPO_ROOT / "configs" / "cadt_sample_weighting_v1.json"


class SampleWeightError(ValueError): pass


def load_sample_weight_config(path: Path = DEFAULT_CONFIG) -> dict[str, Any]:
    config = json.loads(path.read_text(encoding="utf-8"))
    if config.get("schema_version") != "1.0" or not config.get("policy_id"):
        raise SampleWeightError("Unsupported sample-weight configuration")
    cadt = config.get("cadt", {})
    global_factor = cadt.get("global_influence_factor")
    if not isinstance(global_factor, (int, float)) or not 0 < global_factor <= 1:
        raise SampleWeightError("global_influence_factor must be in (0,1]")
    domain = cadt.get("domain_similarity", {})
    if not isinstance(domain.get("enabled"), bool) or not 0 < domain.get("floor", -1) <= 1:
        raise SampleWeightError("Domain factor requires a floor in (0,1]")
    adjustment = cadt.get("class_distribution_adjustment", {})
    if (not isinstance(adjustment.get("enabled"), bool) or not 0 < adjustment.get("minimum", -1)
            <= adjustment.get("maximum", -1)):
        raise SampleWeightError("Invalid class-distribution adjustment bounds")
    maximum = cadt.get("maximum_relative_to_human_class_weight")
    if not isinstance(maximum, (int, float)) or maximum <= 0:
        raise SampleWeightError("maximum_relative_to_human_class_weight must be positive")
    for name in ("teacher_confidence", "reliability"):
        item = cadt.get(name, {})
        if not isinstance(item.get("enabled"), bool) or not isinstance(item.get("column"), str):
            raise SampleWeightError(f"Invalid {name} factor configuration")
    expected_audit = {"human_class_weight", "global_cadt_influence", "teacher_confidence",
        "domain_similarity_factor", "reliability", "class_distribution_adjustment",
        "relative_cadt_factor", "final_weight", "configuration_version"}
    if set(config.get("audit_columns", {})) != expected_audit:
        raise SampleWeightError("Sample-weight audit columns are incomplete")
    return config


def compute_human_class_weights(human_training_labels: pd.Series) -> dict[int, float]:
    labels = pd.to_numeric(human_training_labels, errors="raise").astype(int)
    if labels.empty: raise SampleWeightError("Human training labels cannot be empty")
    counts = labels.value_counts().sort_index(); class_count = len(counts); total = len(labels)
    weights = {int(label): float(total / (class_count * count)) for label, count in counts.items()}
    if any(not np.isfinite(value) or value <= 0 for value in weights.values()):
        raise SampleWeightError("Human class weights must be finite and positive")
    return weights


def compute_class_distribution_adjustment(human_labels: pd.Series, cadt_labels: pd.Series,
                                          minimum: float, maximum: float) -> dict[int, float]:
    human = pd.to_numeric(human_labels, errors="raise").astype(int)
    cadt = pd.to_numeric(cadt_labels, errors="raise").astype(int)
    human_props, cadt_props = human.value_counts(normalize=True), cadt.value_counts(normalize=True)
    result: dict[int, float] = {}
    for label in sorted(set(human) | set(cadt)):
        cadt_prop = float(cadt_props.get(label, 0.0))
        result[int(label)] = 1.0 if cadt_prop <= 0 else float(np.clip(float(human_props.get(label, 0.0)) / cadt_prop, minimum, maximum))
    return result


def _factor(frame: pd.DataFrame, column: str, *, name: str) -> pd.Series:
    if column not in frame: raise SampleWeightError(f"Enabled {name} factor requires column: {column}")
    values = pd.to_numeric(frame[column], errors="coerce")
    if values.isna().any() or not np.isfinite(values).all() or values.lt(0).any() or values.gt(1).any():
        raise SampleWeightError(f"{name} factor values must be finite and within [0,1]")
    return values.astype(float)


def apply_explicit_sample_weights(training_frame: pd.DataFrame, *, human_mask: pd.Series, cadt_mask: pd.Series,
                                  config: dict[str, Any] | None = None) -> tuple[pd.DataFrame, dict[int, float]]:
    policy = config or load_sample_weight_config(); frame = training_frame.copy()
    human_mask = human_mask.reindex(frame.index, fill_value=False).astype(bool)
    cadt_mask = cadt_mask.reindex(frame.index, fill_value=False).astype(bool)
    if (human_mask & cadt_mask).any() or (~(human_mask | cadt_mask)).any():
        raise SampleWeightError("Every weighted training row must be exactly human or CADT")
    label_column = policy["label_column"]
    if label_column not in frame: raise SampleWeightError(f"Training frame lacks label column: {label_column}")
    human_labels = frame.loc[human_mask, label_column]; cadt_labels = frame.loc[cadt_mask, label_column]
    class_weights = compute_human_class_weights(human_labels)
    columns = policy["audit_columns"]; cadt_policy = policy["cadt"]
    for column in columns.values():
        if column != columns["configuration_version"]: frame[column] = 1.0
    frame[columns["configuration_version"]] = policy["policy_id"]
    all_labels = pd.to_numeric(frame[label_column], errors="raise").astype(int)
    mapped = all_labels.map(class_weights)
    if mapped.isna().any(): raise SampleWeightError("CADT contains a class absent from human training labels")
    frame[columns["human_class_weight"]] = mapped.astype(float)
    if cadt_mask.any():
        cadt = frame.loc[cadt_mask]
        frame.loc[cadt_mask, columns["global_cadt_influence"]] = float(cadt_policy["global_influence_factor"])
        confidence = (_factor(cadt, cadt_policy["teacher_confidence"]["column"], name="teacher confidence")
            if cadt_policy["teacher_confidence"]["enabled"] else pd.Series(1.0, index=cadt.index))
        domain_raw = (_factor(cadt, cadt_policy["domain_similarity"]["column"], name="domain similarity")
            if cadt_policy["domain_similarity"]["enabled"] else pd.Series(1.0, index=cadt.index))
        domain = float(cadt_policy["domain_similarity"]["floor"]) + (1 - float(cadt_policy["domain_similarity"]["floor"])) * domain_raw
        reliability = (_factor(cadt, cadt_policy["reliability"]["column"], name="reliability")
            if cadt_policy["reliability"]["enabled"] else pd.Series(1.0, index=cadt.index))
        adjust_policy = cadt_policy["class_distribution_adjustment"]
        adjust_map = (compute_class_distribution_adjustment(human_labels, cadt_labels,
            float(adjust_policy["minimum"]), float(adjust_policy["maximum"])) if adjust_policy["enabled"]
            else {int(label): 1.0 for label in cadt_labels.unique()})
        adjustment = pd.to_numeric(cadt_labels, errors="raise").astype(int).map(adjust_map).astype(float)
        factors = {"teacher_confidence": confidence, "domain_similarity_factor": domain,
            "reliability": reliability, "class_distribution_adjustment": adjustment}
        for name, values in factors.items(): frame.loc[cadt_mask, columns[name]] = values.to_numpy()
        relative = (float(cadt_policy["global_influence_factor"]) * confidence * domain * reliability * adjustment)
        if (relative > float(cadt_policy["maximum_relative_to_human_class_weight"]) + 1e-12).any():
            raise SampleWeightError("CADT relative weight exceeds maximum_relative_to_human_class_weight")
        frame.loc[cadt_mask, columns["relative_cadt_factor"]] = relative.to_numpy()
    frame[columns["final_weight"]] = frame[columns["human_class_weight"]] * frame[columns["relative_cadt_factor"]]
    weights = pd.to_numeric(frame[columns["final_weight"]], errors="coerce")
    if weights.isna().any() or not np.isfinite(weights).all() or weights.le(0).any():
        raise SampleWeightError("Final sample weights must be finite and positive")
    return frame, class_weights


def assert_training_weight_scope(frame: pd.DataFrame) -> None:
    if "split" in frame and not frame["split"].fillna("").astype(str).str.lower().eq("train").all():
        raise SampleWeightError("Row weights may be used for fitting only on split=train records")


def legacy_compatible_weight_config(*, global_cadt_influence: float, domain_factor_floor: float) -> dict[str, Any]:
    """Resolve legacy function arguments into the versioned explicit policy."""
    policy = copy.deepcopy(load_sample_weight_config())
    policy["cadt"]["global_influence_factor"] = float(global_cadt_influence)
    policy["cadt"]["domain_similarity"]["floor"] = float(domain_factor_floor)
    return policy
