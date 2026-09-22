"""Reliability-component policies and validation-only comparison tables."""
from __future__ import annotations
import copy
import json
from pathlib import Path
from typing import Any
import numpy as np
import pandas as pd

from .cadt_fl_data import load_cadt_reliability_config
from .development_workflow import reject_test_metrics
from .feature_schema import REPO_ROOT

DEFAULT_CONFIG = REPO_ROOT / "configs" / "cadt_reliability_component_ablations_v1.json"
COMPONENTS = ["domain_similarity", "metadata_completeness", "registry_recognition",
    "methodology_availability_recognition", "date_availability_validity"]
EXPECTED_VARIANTS = [f"remove_{name}" for name in COMPONENTS] + ["equal_coefficients", "existing_coefficients"]


class ReliabilityComponentAblationError(ValueError):
    pass


def validate_frozen_base_cadt_policy(payload: dict[str, Any]) -> dict[str, Any]:
    """Require a Step-34 policy frozen from human validation, never final test."""
    if payload.get("selection_source") not in {"human_validation_only", "shared_human_only_validation"}:
        raise ReliabilityComponentAblationError("Base CADT policy must be selected using human validation only")
    if payload.get("final_test_accessed") is not False:
        raise ReliabilityComponentAblationError("Base CADT policy must explicitly record final_test_accessed=false")
    if not isinstance(payload.get("filtering_config"), dict) or not isinstance(payload.get("weighting_config"), dict):
        raise ReliabilityComponentAblationError("Frozen base CADT policy lacks filtering or weighting configuration")
    return payload


def load_reliability_component_ablation_catalog(path: Path = DEFAULT_CONFIG) -> dict[str, Any]:
    config = json.loads(path.read_text(encoding="utf-8"))
    if config.get("schema_version") != "1.0" or config.get("catalog_id") != "cadt_reliability_component_ablations_v1":
        raise ReliabilityComponentAblationError("Unsupported reliability-component ablation catalog")
    common = config.get("common_experiment", {})
    if common.get("selection_source") != "shared_human_only_validation" or common.get("selection_metric") != "macro_f1":
        raise ReliabilityComponentAblationError("Reliability ablations must select using human-validation Macro-F1")
    if common.get("final_test_access") is not False:
        raise ReliabilityComponentAblationError("Reliability ablations must prohibit final-test access")
    variants = config.get("variants", [])
    if [row.get("variant_id") for row in variants] != EXPECTED_VARIANTS:
        raise ReliabilityComponentAblationError(f"Expected ordered variants: {EXPECTED_VARIANTS}")
    if config.get("outputs", {}).get("overwrite_allowed") is not False:
        raise ReliabilityComponentAblationError("Reliability-ablation outputs must prohibit overwrites")
    return config


def resolve_reliability_component_policy(variant_id: str, *, catalog: dict[str, Any] | None = None,
                                         base_policy: dict[str, Any] | None = None) -> dict[str, Any]:
    catalog = catalog or load_reliability_component_ablation_catalog()
    matches = [row for row in catalog["variants"] if row["variant_id"] == variant_id]
    if len(matches) != 1:
        raise ReliabilityComponentAblationError(f"Unknown reliability-component variant: {variant_id}")
    variant = matches[0]; policy = copy.deepcopy(base_policy or load_cadt_reliability_config())
    operation, removed = variant["operation"], variant["component"]
    original = {name: float(policy["components"][name]["coefficient"]) for name in COMPONENTS}
    if operation == "remove":
        denominator = 1.0 - original[removed]
        if denominator <= 0:
            raise ReliabilityComponentAblationError("Cannot renormalize after removing the only weighted component")
        coefficients = {name: (0.0 if name == removed else original[name] / denominator) for name in COMPONENTS}
    elif operation == "equal":
        coefficients = {name: 1.0 / len(COMPONENTS) for name in COMPONENTS}
    elif operation == "existing":
        coefficients = original
    else:
        raise ReliabilityComponentAblationError(f"Unsupported operation: {operation}")
    for name, coefficient in coefficients.items():
        policy["components"][name]["coefficient"] = float(coefficient)
    if not np.isclose(sum(coefficients.values()), 1.0) or any(value < 0 for value in coefficients.values()):
        raise ReliabilityComponentAblationError("Resolved coefficients must be non-negative and sum to one")
    policy["policy_id"] = f"{catalog['catalog_id']}::{variant_id}"
    policy["ablation"] = {"variant_id": variant_id, "operation": operation,
        "removed_component": removed, "renormalization_rule": catalog["renormalization_rule"],
        "original_coefficients": original, "resolved_coefficients": coefficients}
    return policy


def build_validation_comparison(records: list[dict[str, Any]], *, catalog: dict[str, Any] | None = None) -> pd.DataFrame:
    catalog = catalog or load_reliability_component_ablation_catalog()
    if not records:
        raise ReliabilityComponentAblationError("No reliability-ablation validation results were supplied")
    rows = []
    for record in records:
        reject_test_metrics([str(key) for key in record if key != "final_test_accessed"])
        if record.get("selection_source") != "shared_human_only_validation" or record.get("final_test_accessed") is not False:
            raise ReliabilityComponentAblationError("Each result must come only from shared human validation")
        variant_id = record.get("variant_id")
        policy = resolve_reliability_component_policy(str(variant_id), catalog=catalog)
        metrics = record.get("validation_metrics", {})
        reject_test_metrics([str(key) for key in metrics])
        macro_f1 = metrics.get("macro_f1")
        if not isinstance(macro_f1, (int, float)) or not np.isfinite(float(macro_f1)):
            raise ReliabilityComponentAblationError(f"{variant_id} lacks finite validation Macro-F1")
        rows.append({"variant_id": variant_id, "removed_component": policy["ablation"]["removed_component"],
            **{f"coefficient_{name}": policy["components"][name]["coefficient"] for name in COMPONENTS},
            "cadt_rows_available": int(record["cadt_rows_available"]),
            "cadt_rows_retained": int(record["cadt_rows_retained"]),
            "retained_fraction": (float(record["cadt_rows_retained"]) / float(record["cadt_rows_available"]) if record["cadt_rows_available"] else 0.0),
            "validation_macro_f1": float(macro_f1),
            "validation_accuracy": float(metrics["accuracy"]) if metrics.get("accuracy") is not None else None,
            "selection_source": "shared_human_only_validation", "final_test_accessed": False})
    frame = pd.DataFrame(rows)
    duplicates = frame["variant_id"].duplicated(keep=False)
    if duplicates.any():
        raise ReliabilityComponentAblationError(f"Duplicate variant results: {sorted(frame.loc[duplicates, 'variant_id'].unique())}")
    supplied = set(frame["variant_id"])
    if supplied != set(EXPECTED_VARIANTS):
        raise ReliabilityComponentAblationError(
            f"Comparison requires all seven variants; missing={sorted(set(EXPECTED_VARIANTS) - supplied)}, "
            f"unexpected={sorted(supplied - set(EXPECTED_VARIANTS))}")
    frame = frame.sort_values(["validation_macro_f1", "variant_id"], ascending=[False, True], kind="stable").reset_index(drop=True)
    frame.insert(0, "validation_macro_f1_rank", np.arange(1, len(frame) + 1))
    reference = frame.loc[frame["variant_id"].eq("existing_coefficients"), "validation_macro_f1"]
    baseline = float(reference.iloc[0]) if len(reference) == 1 else None
    frame["validation_macro_f1_delta_vs_existing"] = frame["validation_macro_f1"].map(
        lambda value: float(value - baseline) if baseline is not None else None)
    return frame


def write_validation_comparison(frame: pd.DataFrame, output_directory: Path,
                                *, catalog: dict[str, Any] | None = None) -> dict[str, Path]:
    catalog = catalog or load_reliability_component_ablation_catalog()
    if output_directory.exists():
        raise FileExistsError(f"Refusing to overwrite reliability-ablation output: {output_directory}")
    output_directory.mkdir(parents=True, exist_ok=False); outputs = catalog["outputs"]
    paths = {kind: output_directory / outputs[kind] for kind in ("json", "csv", "markdown")}
    payload = {"catalog_id": catalog["catalog_id"], "selection_source": "shared_human_only_validation",
        "selection_metric": "macro_f1", "final_test_accessed": False,
        "renormalization_rule": catalog["renormalization_rule"], "rows": frame.to_dict(orient="records")}
    paths["json"].write_text(json.dumps(payload, indent=2, sort_keys=True, allow_nan=False) + "\n", encoding="utf-8")
    frame.to_csv(paths["csv"], index=False, lineterminator="\n")
    columns = list(frame.columns)
    markdown = "| " + " | ".join(columns) + " |\n| " + " | ".join(["---"] * len(columns)) + " |\n"
    for row in frame.itertuples(index=False, name=None):
        markdown += "| " + " | ".join(str(value) for value in row) + " |\n"
    paths["markdown"].write_text("# Reliability-component ablations\n\n"
        "Selection uses shared human-only validation Macro-F1. The final test was not accessed.\n\n"
        + markdown, encoding="utf-8")
    return paths
