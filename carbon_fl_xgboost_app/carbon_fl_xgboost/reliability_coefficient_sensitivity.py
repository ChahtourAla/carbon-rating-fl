"""Small, predefined validation-only sensitivity study for reliability coefficients."""
from __future__ import annotations
import copy
import json
import re
from pathlib import Path
from typing import Any
import numpy as np
import pandas as pd

from .cadt_fl_data import load_cadt_reliability_config
from .development_workflow import reject_test_metrics
from .feature_schema import REPO_ROOT
from .reliability_component_ablations import COMPONENTS, validate_frozen_base_cadt_policy

DEFAULT_CONFIG = REPO_ROOT / "configs" / "cadt_reliability_coefficient_sensitivity_v1.json"
EXPECTED_CANDIDATES = ["current_coefficients", "equal_coefficients", "higher_domain_emphasis",
    "higher_completeness_emphasis", "reduced_metadata_indicator_emphasis"]
CONTROL_FIELDS = ["training_data_sha256", "cadt_predictions_sha256", "model_settings_sha256",
    "validation_ids_sha256", "seed"]


class ReliabilityCoefficientSensitivityError(ValueError):
    pass


def load_coefficient_sensitivity_catalog(path: Path = DEFAULT_CONFIG) -> dict[str, Any]:
    config = json.loads(path.read_text(encoding="utf-8"))
    if config.get("schema_version") != "1.0" or config.get("study_id") != "cadt_reliability_coefficient_sensitivity_v1":
        raise ReliabilityCoefficientSensitivityError("Unsupported coefficient-sensitivity catalog")
    if config.get("study_type") != "predefined_interpretable_candidates_not_an_unrestricted_search":
        raise ReliabilityCoefficientSensitivityError("Coefficient study must remain a predefined finite study")
    common = config.get("common_experiment", {})
    if common.get("selection_metric") != "macro_f1" or common.get("final_test_access") is not False:
        raise ReliabilityCoefficientSensitivityError("Sensitivity selection must use validation Macro-F1 without final-test access")
    if [row.get("candidate_id") for row in config.get("candidates", [])] != EXPECTED_CANDIDATES:
        raise ReliabilityCoefficientSensitivityError(f"Expected candidates: {EXPECTED_CANDIDATES}")
    if config.get("outputs", {}).get("overwrite_allowed") is not False:
        raise ReliabilityCoefficientSensitivityError("Sensitivity outputs must prohibit overwrites")
    return config


def _proportionally_set_target(base: dict[str, float], component: str, target: float) -> dict[str, float]:
    if component not in base or not 0 < target < 1:
        raise ReliabilityCoefficientSensitivityError("Invalid emphasized component or target")
    remaining_old = 1.0 - base[component]
    if remaining_old <= 0:
        raise ReliabilityCoefficientSensitivityError("Cannot proportionally redistribute remaining weight")
    scale = (1.0 - target) / remaining_old
    return {name: (target if name == component else value * scale) for name, value in base.items()}


def resolve_coefficient_candidate(candidate_id: str, *, catalog: dict[str, Any] | None = None,
                                  base_policy: dict[str, Any] | None = None) -> dict[str, Any]:
    catalog = catalog or load_coefficient_sensitivity_catalog()
    matches = [row for row in catalog["candidates"] if row["candidate_id"] == candidate_id]
    if len(matches) != 1:
        raise ReliabilityCoefficientSensitivityError(f"Unknown coefficient candidate: {candidate_id}")
    candidate = matches[0]; policy = copy.deepcopy(base_policy or load_cadt_reliability_config())
    base = {name: float(policy["components"][name]["coefficient"]) for name in COMPONENTS}
    operation = candidate["operation"]
    if operation == "current":
        coefficients = base
    elif operation == "equal":
        coefficients = {name: 1.0 / len(COMPONENTS) for name in COMPONENTS}
    elif operation == "emphasize":
        coefficients = _proportionally_set_target(base, candidate["component"], float(candidate["target_coefficient"]))
    elif operation == "reduce_group":
        reduced = set(candidate["components"]); recipients = list(candidate["redistribute_to"]); factor = float(candidate["factor"])
        if not reduced or reduced & set(recipients) or not 0 <= factor < 1:
            raise ReliabilityCoefficientSensitivityError("Invalid reduced-indicator candidate")
        coefficients = dict(base); released = 0.0
        for name in reduced:
            released += base[name] * (1.0 - factor); coefficients[name] = base[name] * factor
        recipient_total = sum(base[name] for name in recipients)
        for name in recipients:
            coefficients[name] += released * base[name] / recipient_total
    else:
        raise ReliabilityCoefficientSensitivityError(f"Unsupported candidate operation: {operation}")
    if set(coefficients) != set(COMPONENTS) or any(value < 0 for value in coefficients.values()) or not np.isclose(sum(coefficients.values()), 1.0):
        raise ReliabilityCoefficientSensitivityError("Candidate coefficients must be non-negative and sum to one")
    for name in COMPONENTS:
        policy["components"][name]["coefficient"] = float(coefficients[name])
    policy["policy_id"] = f"{catalog['study_id']}::{candidate_id}"
    policy["sensitivity_candidate"] = {"candidate_id": candidate_id, "operation": operation,
        "rationale": candidate["rationale"], "resolved_coefficients": coefficients}
    return policy


def save_candidate_configurations(output_directory: Path, *, catalog: dict[str, Any] | None = None) -> dict[str, Path]:
    catalog = catalog or load_coefficient_sensitivity_catalog()
    if output_directory.exists():
        raise FileExistsError(f"Refusing to overwrite candidate configurations: {output_directory}")
    output_directory.mkdir(parents=True, exist_ok=False); paths = {}
    for candidate_id in EXPECTED_CANDIDATES:
        path = output_directory / f"{candidate_id}.json"
        path.write_text(json.dumps(resolve_coefficient_candidate(candidate_id, catalog=catalog),
            indent=2, sort_keys=True, allow_nan=False) + "\n", encoding="utf-8")
        paths[candidate_id] = path
    return paths


def build_sensitivity_validation_table(records: list[dict[str, Any]], *, catalog: dict[str, Any] | None = None) -> pd.DataFrame:
    catalog = catalog or load_coefficient_sensitivity_catalog()
    if not records:
        raise ReliabilityCoefficientSensitivityError("No sensitivity validation records supplied")
    rows = []; reference_controls = None
    for record in records:
        reject_test_metrics([str(key) for key in record if key != "final_test_accessed"])
        if record.get("selection_source") != "shared_human_only_validation" or record.get("final_test_accessed") is not False:
            raise ReliabilityCoefficientSensitivityError("Sensitivity records must use shared human-only validation")
        controls = record.get("control_fingerprint", {})
        if set(controls) != set(CONTROL_FIELDS) or any(controls[name] in (None, "") for name in CONTROL_FIELDS):
            raise ReliabilityCoefficientSensitivityError(f"control_fingerprint must contain exactly {CONTROL_FIELDS}")
        for name in CONTROL_FIELDS[:-1]:
            if not isinstance(controls[name], str) or re.fullmatch(r"[0-9a-fA-F]{64}", controls[name]) is None:
                raise ReliabilityCoefficientSensitivityError(f"{name} must be a 64-character SHA-256 digest")
        if not isinstance(controls["seed"], int) or isinstance(controls["seed"], bool):
            raise ReliabilityCoefficientSensitivityError("control_fingerprint seed must be an integer")
        if reference_controls is None: reference_controls = controls
        elif controls != reference_controls:
            raise ReliabilityCoefficientSensitivityError("Training data, CADT predictions, model settings, validation IDs, and seed must match")
        candidate_id = str(record.get("candidate_id")); policy = resolve_coefficient_candidate(candidate_id, catalog=catalog)
        metrics = record.get("validation_metrics", {}); reject_test_metrics([str(key) for key in metrics])
        macro_f1 = metrics.get("macro_f1")
        if not isinstance(macro_f1, (int, float)) or not np.isfinite(float(macro_f1)):
            raise ReliabilityCoefficientSensitivityError(f"{candidate_id} lacks finite validation Macro-F1")
        rows.append({"candidate_id": candidate_id, "rationale": policy["sensitivity_candidate"]["rationale"],
            **{f"coefficient_{name}": policy["components"][name]["coefficient"] for name in COMPONENTS},
            "cadt_rows_available": int(record["cadt_rows_available"]), "cadt_rows_retained": int(record["cadt_rows_retained"]),
            "validation_macro_f1": float(macro_f1), "validation_accuracy": float(metrics["accuracy"]) if metrics.get("accuracy") is not None else None,
            "selection_source": "shared_human_only_validation", "final_test_accessed": False})
    frame = pd.DataFrame(rows)
    if frame["candidate_id"].duplicated().any() or set(frame["candidate_id"]) != set(EXPECTED_CANDIDATES):
        raise ReliabilityCoefficientSensitivityError("Exactly one result for every predefined candidate is required")
    frame = frame.sort_values(["validation_macro_f1", "candidate_id"], ascending=[False, True], kind="stable").reset_index(drop=True)
    frame.insert(0, "validation_macro_f1_rank", np.arange(1, len(frame) + 1))
    reference = float(frame.loc[frame["candidate_id"].eq("current_coefficients"), "validation_macro_f1"].iloc[0])
    frame["validation_macro_f1_delta_vs_current"] = frame["validation_macro_f1"] - reference
    frame.attrs["control_fingerprint"] = reference_controls
    return frame


def write_sensitivity_validation_results(frame: pd.DataFrame, output_directory: Path,
                                         *, catalog: dict[str, Any] | None = None) -> dict[str, Path]:
    catalog = catalog or load_coefficient_sensitivity_catalog()
    if output_directory.exists(): raise FileExistsError(f"Refusing to overwrite sensitivity results: {output_directory}")
    output_directory.mkdir(parents=True, exist_ok=False); outputs = catalog["outputs"]
    paths = {kind: output_directory / outputs[kind] for kind in ("json", "csv", "markdown")}
    payload = {"study_id": catalog["study_id"], "study_type": catalog["study_type"],
        "selection_metric": "macro_f1", "selection_source": "shared_human_only_validation",
        "final_test_accessed": False, "control_fingerprint": frame.attrs.get("control_fingerprint"),
        "rows": frame.to_dict(orient="records")}
    paths["json"].write_text(json.dumps(payload, indent=2, sort_keys=True, allow_nan=False) + "\n", encoding="utf-8")
    frame.to_csv(paths["csv"], index=False, lineterminator="\n")
    cols = list(frame.columns); md = "| " + " | ".join(cols) + " |\n| " + " | ".join(["---"] * len(cols)) + " |\n"
    md += "".join("| " + " | ".join(str(value) for value in row) + " |\n" for row in frame.itertuples(index=False, name=None))
    paths["markdown"].write_text("# Reliability coefficient sensitivity\n\nValidation Macro-F1 only; final test not accessed.\n\n" + md, encoding="utf-8")
    return paths
