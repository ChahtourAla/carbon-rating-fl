"""Validation-only, multi-seed selection of declared CADT thresholds."""
from __future__ import annotations
import json
from pathlib import Path
from typing import Any
import numpy as np
from .development_workflow import validate_frozen_artifact

class CadtThresholdSelectionError(ValueError): pass

REQUIRED = {"minimum_teacher_confidence", "minimum_prediction_margin", "minimum_reliability"}
APPROVED_SEEDS = [42, 123, 2026, 777, 1001]

def _valid_thresholds(thresholds: dict[str, Any]) -> bool:
    return set(thresholds) == REQUIRED and all(
        not isinstance(value, bool) and isinstance(value, (int, float)) and 0 <= value <= 1
        for value in thresholds.values())

def load_approved_threshold_catalog(path: Path) -> dict[str, Any]:
    catalog = json.loads(path.read_text(encoding="utf-8"))
    if catalog.get("schema_version") != "1.0" or catalog.get("catalog_id") != "cadt_threshold_candidates_v1":
        raise CadtThresholdSelectionError("Unsupported CADT threshold catalog")
    if catalog.get("approval_status") != "approved":
        raise CadtThresholdSelectionError("Threshold catalog requires explicit research-team approval")
    if [int(seed) for seed in catalog.get("seeds", [])] != APPROVED_SEEDS:
        raise CadtThresholdSelectionError("Threshold catalog must use all five approved seeds")
    candidates = catalog.get("candidates", [])
    if len(candidates) < 2: raise CadtThresholdSelectionError("Declare at least two approved threshold candidates")
    identifiers = []
    for item in candidates:
        candidate_id = item.get("candidate_id")
        if not candidate_id or not str(candidate_id).replace("_", "").replace("-", "").isalnum():
            raise CadtThresholdSelectionError("Candidate IDs must be filesystem-safe labels")
        identifiers.append(candidate_id)
        if not _valid_thresholds(item.get("thresholds", {})):
            raise CadtThresholdSelectionError(f"Invalid thresholds for {candidate_id}")
        if not str(item.get("rationale", "")).strip():
            raise CadtThresholdSelectionError(f"Candidate {candidate_id} requires a rationale")
    if len(identifiers) != len(set(identifiers)):
        raise CadtThresholdSelectionError("Threshold candidate IDs must be unique")
    return catalog

def select_threshold_candidate(repo_root: Path, manifest_path: Path, output_path: Path) -> dict[str, Any]:
    if output_path.exists(): raise FileExistsError(output_path)
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if manifest.get("selection_source") != "human_validation_only" or manifest.get("final_test_accessed") is not False:
        raise CadtThresholdSelectionError("Candidate manifest must prove validation-only selection")
    seeds = [int(seed) for seed in manifest.get("seeds", [])]
    if seeds != APPROVED_SEEDS:
        raise CadtThresholdSelectionError("Candidate manifest must cover all five approved seeds")
    candidates = manifest.get("candidates", [])
    if len(candidates) < 2: raise CadtThresholdSelectionError("Declare at least two threshold candidates")
    rows = []
    for item in candidates:
        thresholds = item.get("thresholds", {})
        if not _valid_thresholds(thresholds):
            raise CadtThresholdSelectionError(f"Invalid thresholds for {item.get('candidate_id')}")
        artifacts = item.get("frozen_artifacts", {})
        if set(map(str, seeds)) != set(map(str, artifacts)):
            raise CadtThresholdSelectionError(f"Candidate {item.get('candidate_id')} lacks seed artifacts")
        seed_rows = []
        for seed in seeds:
            artifact_path = Path(artifacts[str(seed)])
            if not artifact_path.is_absolute(): artifact_path = repo_root / artifact_path
            artifact = validate_frozen_artifact(artifact_path, repo_root=repo_root)
            run_config = artifact.get("trial_config", {}).get("run_config", {})
            if artifact.get("scenario") != "cadt_augmented_federated" or artifact.get("final_test_evaluated") is not False:
                raise CadtThresholdSelectionError("Candidates must be validation-only Scenario B artifacts")
            if int(run_config.get("seed", -1)) != seed:
                raise CadtThresholdSelectionError("Candidate artifact seed does not match manifest")
            metrics = artifact["selected_validation_metrics"]
            score = metrics.get("val_f1_macro", metrics.get("macro_f1"))
            accuracy = metrics.get("val_accuracy", metrics.get("accuracy", 0.0))
            if score is None: raise CadtThresholdSelectionError("Candidate lacks validation Macro-F1")
            seed_rows.append({"seed": seed, "validation_macro_f1": float(score),
                "validation_accuracy": float(accuracy), "frozen_artifact": str(artifact_path.resolve())})
        scores = [row["validation_macro_f1"] for row in seed_rows]
        accuracies = [row["validation_accuracy"] for row in seed_rows]
        rows.append({"candidate_id": item["candidate_id"], "thresholds": thresholds,
            "validation_macro_f1_mean": float(np.mean(scores)),
            "validation_macro_f1_std": float(np.std(scores, ddof=1)),
            "validation_accuracy_mean": float(np.mean(accuracies)), "seed_results": seed_rows})
    rows.sort(key=lambda x: (-x["validation_macro_f1_mean"], -x["validation_accuracy_mean"], x["candidate_id"]))
    selected = rows[0]
    payload = {"schema_version": "cadt_threshold_selection_v2", "selection_source": "human_validation_only",
        "selection_metric": "mean_validation_macro_f1_across_five_seeds",
        "tie_breakers": ["mean_validation_accuracy", "candidate_id"], "final_test_accessed": False,
        "seeds": seeds, "selected_candidate_id": selected["candidate_id"],
        "selected_thresholds": selected["thresholds"], "candidates": rows}
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(payload, indent=2, sort_keys=True, allow_nan=False) + "\n", encoding="utf-8")
    return payload
