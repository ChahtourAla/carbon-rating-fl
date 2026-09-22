"""Controlled CADT ablation policies and generated descriptive summaries."""
from __future__ import annotations
import copy
import json
from pathlib import Path
from typing import Any
import numpy as np
import pandas as pd
from .cadt_filtering import load_cadt_filtering_config
from .feature_schema import REPO_ROOT
from .sample_weighting import load_sample_weight_config

DEFAULT_CONFIG = REPO_ROOT / "configs" / "cadt_ablation_variants_v1.json"
EXPECTED_VARIANTS = ["human_only", "human_raw_cadt", "human_filtered_cadt", "human_weighted_cadt",
    "human_filtered_weighted_cadt", "final_confidence_reliability_aware"]


class CadtAblationError(ValueError): pass


def load_cadt_ablation_catalog(path: Path = DEFAULT_CONFIG) -> dict[str, Any]:
    config = json.loads(path.read_text(encoding="utf-8"))
    if config.get("schema_version") != "1.0" or config.get("catalog_id") != "cadt_ablation_variants_v1":
        raise CadtAblationError("Unsupported CADT ablation catalog")
    common = config.get("common_experiment", {})
    if common.get("clients") != ["calyx", "bezero", "sylvera"] or common.get("client_count") != 3:
        raise CadtAblationError("All CADT ablations must preserve the same three agency clients")
    if common.get("development_evaluation") != "shared_human_only_validation" or common.get("final_test_access_during_comparison") is not False:
        raise CadtAblationError("CADT ablation development comparison must be human-validation-only")
    variants = config.get("variants", [])
    if [item.get("variant_id") for item in variants] != EXPECTED_VARIANTS:
        raise CadtAblationError(f"CADT ablation catalog must define ordered variants: {EXPECTED_VARIANTS}")
    if any(set(item) != {"variant_id", "display_name", "cadt_policy"} for item in variants):
        raise CadtAblationError("Variants may differ only through their declared cadt_policy and labels")
    final = variants[-1]["cadt_policy"]
    if final.get("status") != "validation_selection_required" or not final.get("unresolved_thresholds"):
        raise CadtAblationError("Final CADT method must require validation-only threshold selection")
    if config.get("overwrite_allowed") is not False: raise CadtAblationError("Ablation outputs must prohibit overwrites")
    return config


def _variant(catalog: dict[str, Any], variant_id: str) -> dict[str, Any]:
    matches = [item for item in catalog["variants"] if item["variant_id"] == variant_id]
    if len(matches) != 1: raise CadtAblationError(f"Unknown CADT ablation variant: {variant_id}")
    return matches[0]


def resolve_cadt_ablation_policy(variant_id: str, *, catalog: dict[str, Any] | None = None,
                                 selected_thresholds: dict[str, float] | None = None,
                                 selection_source: str | None = None) -> dict[str, Any]:
    catalog = catalog or load_cadt_ablation_catalog(); variant = _variant(catalog, variant_id); declared = variant["cadt_policy"]
    filtering = copy.deepcopy(load_cadt_filtering_config()); weighting = copy.deepcopy(load_sample_weight_config())
    filtering["policy_id"] = f"{catalog['catalog_id']}::{variant_id}"
    weighting["policy_id"] = f"{catalog['catalog_id']}::{variant_id}"
    if declared["filtering"] == "existing_domain_threshold_0_25": filtering["thresholds"]["minimum_domain_similarity"] = 0.25
    elif declared["filtering"] == "validation_selected_confidence_margin_domain_reliability":
        required = set(declared["unresolved_thresholds"])
        if selected_thresholds is None or set(selected_thresholds) != required or selection_source != "human_validation_only":
            raise CadtAblationError("Final CADT thresholds require exact values selected from human validation only")
        if any(not isinstance(value, (int, float)) or not 0 <= value <= 1 for value in selected_thresholds.values()):
            raise CadtAblationError("Selected CADT thresholds must be within [0,1]")
        filtering["thresholds"].update(selected_thresholds)
        filtering["thresholds"]["minimum_domain_similarity"] = 0.25
    elif declared["filtering"] not in {"none", "not_applicable"}: raise CadtAblationError("Unsupported filtering declaration")
    if declared["weighting"] in {"raw_unit_relative_factor", "not_applicable"}:
        cadt = weighting["cadt"]; cadt["global_influence_factor"] = 1.0
        cadt["teacher_confidence"]["enabled"] = False; cadt["domain_similarity"]["enabled"] = False
        cadt["reliability"]["enabled"] = False; cadt["class_distribution_adjustment"]["enabled"] = False
        cadt["maximum_relative_to_human_class_weight"] = 1.0
    elif declared["weighting"] == "configured_confidence_and_reliability_weighting":
        weighting["cadt"]["teacher_confidence"]["enabled"] = True
    elif declared["weighting"] != "configured_reliability_weighting": raise CadtAblationError("Unsupported weighting declaration")
    return {"catalog_id": catalog["catalog_id"], "variant_id": variant_id, "display_name": variant["display_name"],
        "common_experiment": copy.deepcopy(catalog["common_experiment"]), "cadt_policy": copy.deepcopy(declared),
        "cadt_enabled": bool(declared["cadt_enabled"]), "filtering_config": filtering,
        "weighting_config": weighting, "selection_source": selection_source}


def _numeric_distribution(values: pd.Series) -> dict[str, float | int | None]:
    numeric = pd.to_numeric(values, errors="coerce").dropna()
    if numeric.empty: return {"count": 0, "minimum": None, "mean": None, "standard_deviation": None,
        "median": None, "maximum": None}
    return {"count": int(len(numeric)), "minimum": float(numeric.min()), "mean": float(numeric.mean()),
        "standard_deviation": float(numeric.std(ddof=0)), "median": float(numeric.median()), "maximum": float(numeric.max())}


def build_cadt_ablation_summary(*, resolved_policy: dict[str, Any], available_cadt: pd.DataFrame,
                                retained_cadt: pd.DataFrame, client_frames: dict[int, pd.DataFrame]) -> dict[str, Any]:
    cadt_weight_rows = []
    for frame in client_frames.values():
        if "has_cadt_predicted" in frame: cadt_weight_rows.append(frame.loc[pd.to_numeric(frame["has_cadt_predicted"], errors="coerce").eq(1)])
    weighted = pd.concat(cadt_weight_rows, ignore_index=True) if cadt_weight_rows else pd.DataFrame()
    def distribution(frame: pd.DataFrame, column: str) -> dict[str, Any]:
        return _numeric_distribution(frame[column] if column in frame else pd.Series(dtype=float))
    labels = retained_cadt["pseudo_label"].value_counts().sort_index().to_dict() if "pseudo_label" in retained_cadt else {}
    available_labels = available_cadt["pseudo_label"].value_counts().sort_index().to_dict() if "pseudo_label" in available_cadt else {}
    return {"catalog_id": resolved_policy["catalog_id"], "variant_id": resolved_policy["variant_id"],
        "display_name": resolved_policy["display_name"], "cadt_policy": resolved_policy["cadt_policy"],
        "development_evaluation": "shared_human_only_validation", "final_test_accessed": False,
        "cadt_rows_available": int(len(available_cadt)), "cadt_rows_retained": int(len(retained_cadt)),
        "pseudo_label_distribution_available": {str(k): int(v) for k, v in available_labels.items()},
        "pseudo_label_distribution_retained": {str(k): int(v) for k, v in labels.items()},
        "confidence_distribution_available": distribution(available_cadt, "pseudo_label_confidence"),
        "confidence_distribution_retained": distribution(retained_cadt, "pseudo_label_confidence"),
        "reliability_distribution_available": distribution(available_cadt, "cadt_reliability_score"),
        "reliability_distribution_retained": distribution(retained_cadt, "cadt_reliability_score"),
        "sample_weight_distribution": distribution(weighted, "sample_weight")}


def write_cadt_ablation_summary(summary: dict[str, Any], output_directory: Path) -> Path:
    if output_directory.exists(): raise FileExistsError(f"Refusing to overwrite CADT ablation output: {output_directory}")
    output_directory.mkdir(parents=True, exist_ok=False); path = output_directory / "cadt_ablation_summary.json"
    path.write_text(json.dumps(summary, indent=2, sort_keys=True, allow_nan=False) + "\n", encoding="utf-8"); return path


def build_cadt_ablation_frames(*, variant_id: str, scenario_a_bundle: Path,
                               cadt_predictions: pd.DataFrame, teacher_lineage_path: Path,
                               frozen_teacher_artifact: Path, repo_root: Path = REPO_ROOT,
                               selected_thresholds: dict[str, float] | None = None,
                               selection_source: str | None = None,
                               scenario_config: dict[str, Any] | None = None):
    """Prepare one policy-controlled variant; never reads the final human test set."""
    from .scenario_b import build_scenario_b_frames
    resolved = resolve_cadt_ablation_policy(variant_id, selected_thresholds=selected_thresholds,
        selection_source=selection_source)
    clients, validation, manifest, audit = build_scenario_b_frames(
        scenario_a_bundle=scenario_a_bundle, cadt_predictions=cadt_predictions,
        teacher_lineage_path=teacher_lineage_path, frozen_teacher_artifact=frozen_teacher_artifact,
        repo_root=repo_root, filtering_config=resolved["filtering_config"],
        weighting_config=resolved["weighting_config"], cadt_enabled=resolved["cadt_enabled"],
        scenario_config=scenario_config)
    ablation_summary = build_cadt_ablation_summary(resolved_policy=resolved,
        available_cadt=audit["available_cadt"], retained_cadt=audit["retained_cadt"],
        client_frames=clients)
    audit["summary"].update({"ablation_catalog_id": resolved["catalog_id"],
        "ablation_variant_id": variant_id, "cadt_policy": resolved["cadt_policy"],
        "development_evaluation": "shared_human_only_validation", "final_test_accessed": False,
        "ablation_descriptive_summary": ablation_summary})
    return clients, validation, manifest, audit, resolved
