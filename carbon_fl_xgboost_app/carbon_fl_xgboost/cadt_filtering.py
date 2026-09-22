"""Deterministic, fully auditable filtering of pseudo-labeled CADT rows."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from .feature_schema import REPO_ROOT

DEFAULT_CONFIG = REPO_ROOT / "configs" / "cadt_filtering_v1.json"
THRESHOLD_KEYS = ("minimum_teacher_confidence", "minimum_prediction_margin",
    "minimum_domain_similarity", "minimum_reliability")
VALUE_NAMES = ("teacher_confidence", "prediction_margin", "domain_similarity", "reliability")


class CadtFilteringError(ValueError):
    pass


def load_cadt_filtering_config(path: Path = DEFAULT_CONFIG) -> dict[str, Any]:
    config = json.loads(path.read_text(encoding="utf-8"))
    if config.get("schema_version") != "1.0" or not str(config.get("policy_id", "")).strip():
        raise CadtFilteringError("Unsupported CADT filtering configuration")
    columns = config.get("columns", {})
    required_columns = {"record_id", "pseudo_label", *VALUE_NAMES}
    if set(columns) != required_columns or any(not isinstance(value, str) or not value.strip() for value in columns.values()):
        raise CadtFilteringError(f"Filtering columns must define exactly {sorted(required_columns)}")
    thresholds = config.get("thresholds", {})
    if set(thresholds) != set(THRESHOLD_KEYS):
        raise CadtFilteringError(f"Filtering thresholds must define exactly {list(THRESHOLD_KEYS)}")
    for name, value in thresholds.items():
        if value is not None and (not isinstance(value, (int, float)) or not 0 <= value <= 1):
            raise CadtFilteringError(f"{name} must be null or in [0,1]")
    selection = config.get("selection", {})
    maximum = selection.get("maximum_cadt_rows")
    if maximum is not None and (not isinstance(maximum, int) or isinstance(maximum, bool) or maximum < 0):
        raise CadtFilteringError("maximum_cadt_rows must be null or a non-negative integer")
    rate = selection.get("participation_rate")
    if not isinstance(rate, (int, float)) or not 0 <= rate <= 1:
        raise CadtFilteringError("participation_rate must be in [0,1]")
    if not isinstance(selection.get("seed"), int) or isinstance(selection.get("seed"), bool):
        raise CadtFilteringError("Filtering seed must be an integer")
    if not isinstance(selection.get("pseudo_label_class_balancing"), bool):
        raise CadtFilteringError("pseudo_label_class_balancing must be boolean")
    expected_order = ["thresholds", "maximum_row_count_with_optional_class_balancing", "participation_rate"]
    if selection.get("threshold_boundary") != "inclusive" or selection.get("operation_order") != expected_order:
        raise CadtFilteringError("Filtering order/boundary differs from the supported deterministic policy")
    if config.get("outputs", {}).get("overwrite_allowed") is not False:
        raise CadtFilteringError("CADT filter outputs must prohibit overwrites")
    return config


def _reject(audit: pd.DataFrame, mask: pd.Series, reason: str, *, eligible_only: bool = True) -> None:
    selected = mask & audit["_retained"] if eligible_only else mask
    audit.loc[selected, "_retained"] = False
    audit.loc[selected, "_reasons"] = audit.loc[selected, "_reasons"].map(lambda current: reason if not current else f"{current};{reason}")


def _balanced_cap_indices(eligible: pd.DataFrame, maximum: int, label_column: str, seed: int) -> list[Any]:
    if maximum <= 0 or eligible.empty: return []
    if label_column not in eligible or eligible[label_column].isna().any():
        raise CadtFilteringError("Class-balanced filtering requires a non-missing pseudo-label for every eligible row")
    rng = np.random.default_rng(seed)
    labels = sorted(eligible[label_column].astype(str).unique())
    shuffled = {label: rng.permutation(eligible.index[eligible[label_column].astype(str) == label]).tolist() for label in labels}
    selected: list[Any] = []
    while len(selected) < maximum and any(shuffled.values()):
        for label in labels:
            if shuffled[label] and len(selected) < maximum: selected.append(shuffled[label].pop())
    return selected


def filter_cadt_rows(cadt_rows: pd.DataFrame, config: dict[str, Any] | None = None) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, Any]]:
    """Return retained rows, a decision for every input row, and a generated summary."""
    policy = config or load_cadt_filtering_config()
    # Validate supplied in-memory policies as strictly as file policies.
    if config is not None:
        import tempfile
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "config.json"; path.write_text(json.dumps(config), encoding="utf-8")
            policy = load_cadt_filtering_config(path)
    columns, thresholds, selection, outputs = policy["columns"], policy["thresholds"], policy["selection"], policy["outputs"]
    frame = cadt_rows.copy().reset_index(drop=True)
    record_column = columns["record_id"]
    if record_column in frame:
        if frame[record_column].isna().any() or frame[record_column].astype(str).str.strip().eq("").any() or frame[record_column].duplicated().any():
            raise CadtFilteringError("CADT record IDs must be present, non-empty, and unique")
    else:
        frame[record_column] = [f"cadt_filter_row_{index:09d}" for index in range(len(frame))]
    audit = frame.copy(); audit["_retained"] = True; audit["_reasons"] = ""
    threshold_to_value = dict(zip(THRESHOLD_KEYS, VALUE_NAMES, strict=True))
    for threshold_name, value_name in threshold_to_value.items():
        source = columns[value_name]
        numeric = pd.to_numeric(frame[source], errors="coerce") if source in frame else pd.Series(np.nan, index=frame.index)
        audit[f"cadt_filter_value_{value_name}"] = numeric
        threshold = thresholds[threshold_name]
        if threshold is not None:
            _reject(audit, numeric.isna(), f"missing_or_invalid_{value_name}", eligible_only=False)
            _reject(audit, numeric.notna() & numeric.lt(float(threshold)), f"below_{threshold_name}", eligible_only=False)
    eligible = audit.index[audit["_retained"]].tolist()
    maximum = selection["maximum_cadt_rows"]
    if maximum is not None and len(eligible) > maximum:
        candidates = audit.loc[eligible]
        if selection["pseudo_label_class_balancing"]:
            selected = _balanced_cap_indices(candidates, maximum, columns["pseudo_label"], selection["seed"])
        else:
            rng = np.random.default_rng(selection["seed"]); selected = rng.choice(eligible, size=maximum, replace=False).tolist()
        _reject(audit, audit.index.to_series().isin(set(eligible) - set(selected)), "maximum_cadt_rows")
    eligible = audit.index[audit["_retained"]].tolist()
    rate = float(selection["participation_rate"])
    keep_count = len(eligible) if rate >= 1 else (0 if rate <= 0 else int(np.ceil(len(eligible) * rate)))
    if keep_count < len(eligible):
        rng = np.random.default_rng(selection["seed"])
        selected = set(rng.choice(eligible, size=keep_count, replace=False).tolist()) if keep_count else set()
        _reject(audit, audit.index.to_series().isin(set(eligible) - selected), "participation_rate")
    audit[outputs["status_column"]] = np.where(audit["_retained"], "retained", "rejected")
    audit[outputs["reason_column"]] = np.where(audit["_retained"], "", audit["_reasons"])
    audit[outputs["configuration_version_column"]] = policy["policy_id"]
    audit["cadt_filter_seed"] = int(selection["seed"])
    retained = frame.loc[audit["_retained"].to_numpy()].copy().reset_index(drop=True)
    for column in [name for name in audit if name.startswith("cadt_filter_")]:
        retained[column] = audit.loc[audit["_retained"], column].reset_index(drop=True)
    audit = audit.drop(columns=["_retained", "_reasons"])
    reason_counts = audit.loc[audit[outputs["status_column"]] == "rejected", outputs["reason_column"]].value_counts().to_dict()
    summary = {"filter_configuration_version": policy["policy_id"], "seed": int(selection["seed"]),
        "input_rows": int(len(frame)), "retained_rows": int(len(retained)), "rejected_rows": int(len(frame) - len(retained)),
        "rejection_reason_counts": {str(key): int(value) for key, value in reason_counts.items()},
        "resolved_configuration": policy}
    return retained, audit, summary


def write_cadt_filter_outputs(cadt_rows: pd.DataFrame, output_directory: Path,
                              config: dict[str, Any] | None = None) -> dict[str, Path]:
    policy = config or load_cadt_filtering_config()
    if output_directory.exists(): raise FileExistsError(f"Refusing to overwrite CADT filter output: {output_directory}")
    retained, audit, summary = filter_cadt_rows(cadt_rows, policy)
    output_directory.mkdir(parents=True, exist_ok=False)
    paths = {name: output_directory / filename for name, filename in policy["outputs"].items() if name in {"retained_rows", "audit_rows", "summary"}}
    retained.to_csv(paths["retained_rows"], index=False, lineterminator="\n")
    audit.to_csv(paths["audit_rows"], index=False, lineterminator="\n")
    paths["summary"].write_text(json.dumps(summary, indent=2, sort_keys=True, allow_nan=False) + "\n", encoding="utf-8")
    return paths
