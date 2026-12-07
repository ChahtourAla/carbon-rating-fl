"""Scenario B: Scenario A's three agency clients augmented with audited CADT rows."""
from __future__ import annotations
import hashlib
import json
from pathlib import Path
from typing import Any
import joblib
import numpy as np
import pandas as pd
import xgboost as xgb

from .cadt_federated_teacher import build_cadt_feature_frame
from .cadt_filtering import filter_cadt_rows, load_cadt_filtering_config
from .cadt_fl_data import (MISSING_TOKEN, REGISTRY_ALIASES, build_domain_reference_sets,
    compute_cadt_reliability_audit, load_domain_similarity_config, normalize_country,
    load_cadt_reliability_config,
    normalize_methodology, normalize_project_label, normalize_registry, normalize_status,
    score_domain_similarity_field)
from .development_workflow import sha256_file, validate_frozen_artifact
from .evaluation import evaluate_multiclass
from .feature_schema import REPO_ROOT, select_predictive_features
from .leakage_detector import assert_preprocessor_safe
from .sample_weighting import apply_explicit_sample_weights, load_sample_weight_config
from .scenario_a import SCENARIO_NAME as SCENARIO_A_NAME, assert_human_only, load_scenario_a_config_from_dict

SCENARIO_NAME = "cadt_augmented_federated"
MODEL_NAME = "federated_xgboost_cadt_augmented"
DEFAULT_CONFIG = REPO_ROOT / "configs" / "scenario_b_cadt_augmented_v1.json"


class ScenarioBError(ValueError): pass


def load_scenario_b_config(path: Path = DEFAULT_CONFIG) -> dict[str, Any]:
    config = json.loads(path.read_text(encoding="utf-8"))
    expected = [(0, "calyx"), (1, "bezero"), (2, "sylvera")]
    if config.get("schema_version") != "1.0" or config.get("scenario") != SCENARIO_NAME or config.get("model_name") != MODEL_NAME:
        raise ScenarioBError("Unsupported Scenario B configuration")
    if [(item.get("partition_id"), item.get("agency")) for item in config.get("clients", [])] != expected or config.get("client_count") != 3:
        raise ScenarioBError("Scenario B must preserve Scenario A's three agency clients")
    allocation = config.get("cadt_allocation", {})
    if allocation.get("policy") != "class_compatible_balanced_by_stable_record_id" or any(
        allocation.get(key) is not False for key in ("replication_allowed", "dedicated_cadt_client_allowed")):
        raise ScenarioBError("Scenario B CADT allocation policy changed")
    evaluation = config.get("evaluation_policy", {})
    if evaluation.get("cadt_in_validation_or_test") is not False:
        raise ScenarioBError("Scenario B must prohibit CADT evaluation records")
    if config.get("overwrite_allowed") is not False: raise ScenarioBError("Scenario B must prohibit overwrites")
    return config


def _load_scenario_a_bundle(directory: Path) -> tuple[dict[str, Any], dict[int, pd.DataFrame], pd.DataFrame, pd.DataFrame]:
    snapshot_path, manifest_path = directory / "scenario_a_config_snapshot.json", directory / "client_manifest.csv"
    if not snapshot_path.is_file() or not manifest_path.is_file(): raise FileNotFoundError("Incomplete Scenario A bundle")
    snapshot = json.loads(snapshot_path.read_text(encoding="utf-8")); load_scenario_a_config_from_dict(snapshot)
    clients = {}
    for item in snapshot["clients"]:
        partition, agency = int(item["partition_id"]), item["agency"]
        frame = pd.read_csv(directory / "clients" / f"{partition}_{agency}_train.csv", low_memory=False)
        assert_human_only(frame, role=f"scenario_b_base:{agency}"); clients[partition] = frame
    validation = pd.read_csv(directory / "shared_human_validation.csv", low_memory=False)
    assert_human_only(validation, role="validation")
    return snapshot, clients, validation, pd.read_csv(manifest_path)


def _domain_audit_from_model_features(human: pd.DataFrame, cadt: pd.DataFrame) -> pd.DataFrame:
    policy = load_domain_similarity_config(); normalizers = {"registry_name": normalize_registry, "country": normalize_country,
        "project_type": normalize_project_label, "project_subtype": normalize_project_label, "status": normalize_status}
    human_norm = pd.DataFrame({name: human[name].map(normalizer) for name, normalizer in normalizers.items()})
    cadt_norm = pd.DataFrame({name: cadt[name].map(normalizer) for name, normalizer in normalizers.items()})
    references = build_domain_reference_sets(human_norm, policy)
    missing = {str(value).strip().lower() for value in policy["missing_tokens"]}
    audit = pd.DataFrame(index=cadt.index); total = np.zeros(len(cadt))
    for field in policy["compared_fields"]:
        name = field["name"]; component = score_domain_similarity_field(cadt_norm[name], references[name], missing_tokens=missing)
        audit[f"{policy['component_column_prefix']}{name}"] = component.to_numpy(); total += component.to_numpy() * float(field["weight"])
    audit[policy["score_column"]] = total
    return audit


def _verify_teacher_lineage(lineage_path: Path, frozen_teacher_artifact: Path, scenario_a_bundle: Path, repo_root: Path) -> dict[str, Any]:
    lineage = json.loads(lineage_path.read_text(encoding="utf-8"))
    frozen = validate_frozen_artifact(frozen_teacher_artifact, repo_root=repo_root)
    if lineage.get("teacher_type") != "scenario_a_federated_global" or lineage.get("scenario") != SCENARIO_A_NAME:
        raise ScenarioBError("Scenario B requires the Scenario A federated global teacher")
    if lineage.get("model_sha256") != frozen.get("model_sha256") or frozen.get("scenario") != SCENARIO_A_NAME:
        raise ScenarioBError("Pseudo-label lineage does not match the supplied frozen federated teacher")
    configured_bundle = frozen.get("trial_config", {}).get("run_config", {}).get("scenario-a-artifact-root")
    if not configured_bundle or Path(configured_bundle).resolve() != scenario_a_bundle.resolve():
        raise ScenarioBError("Frozen teacher was not trained from the Scenario A bundle used by Scenario B")
    if lineage.get("validation_or_test_records_used_for_fitting") is not False:
        raise ScenarioBError("Teacher lineage permits validation/test fitting records")
    scenario_a_snapshot = json.loads((scenario_a_bundle / "scenario_a_config_snapshot.json").read_text(encoding="utf-8"))
    if lineage.get("preprocessor_sha256") != scenario_a_snapshot.get("preprocessor_sha256"):
        raise ScenarioBError("Pseudo-label preprocessor differs from Scenario A's training-fitted preprocessor")
    return lineage


def build_scenario_b_frames(*, scenario_a_bundle: Path, cadt_predictions: pd.DataFrame,
                            teacher_lineage_path: Path, frozen_teacher_artifact: Path,
                            repo_root: Path = REPO_ROOT, filtering_config: dict[str, Any] | None = None,
                            weighting_config: dict[str, Any] | None = None,
                            cadt_enabled: bool = True,
                            reliability_config: dict[str, Any] | None = None,
                            scenario_config: dict[str, Any] | None = None) -> tuple[dict[int, pd.DataFrame], pd.DataFrame, pd.DataFrame, dict[str, Any]]:
    config = scenario_config or load_scenario_b_config()
    load_scenario_b_config_from_dict(config)
    snapshot, human_clients, validation, base_manifest = _load_scenario_a_bundle(scenario_a_bundle)
    lineage = _verify_teacher_lineage(teacher_lineage_path, frozen_teacher_artifact, scenario_a_bundle, repo_root)
    seed = int(snapshot["resolved_seed"])
    required = {"cadt_record_id", "pseudo_label", "pseudo_label_confidence", "pseudo_label_margin"}
    if missing := required - set(cadt_predictions): raise ScenarioBError(f"CADT predictions lack fields: {sorted(missing)}")
    cadt = build_cadt_feature_frame(cadt_predictions).reset_index(drop=True)
    for column in cadt_predictions:
        if column not in cadt: cadt[column] = cadt_predictions[column].reset_index(drop=True)
    pooled_human = pd.concat(human_clients.values(), ignore_index=True)
    domain = _domain_audit_from_model_features(pooled_human, cadt)
    for column in domain: cadt[column] = domain[column].to_numpy()
    human_methodologies = {normalize_methodology(value) for value in pooled_human["methodology"]}
    human_methodologies.discard(MISSING_TOKEN)
    normalized_methodology = cadt["methodology"].map(normalize_methodology)
    cadt["methodology_ordinal"] = np.where(normalized_methodology.eq(MISSING_TOKEN), 0,
        np.where(normalized_methodology.isin(human_methodologies), 1, -1))
    reliability_policy = reliability_config or load_cadt_reliability_config()
    reliability = compute_cadt_reliability_audit(cadt, config=reliability_policy)
    for column in reliability: cadt[column] = reliability[column].to_numpy()
    retained, filter_audit, filter_summary = filter_cadt_rows(cadt, filtering_config or load_cadt_filtering_config())
    if not cadt_enabled:
        retained = retained.iloc[0:0].copy()
        filter_audit = filter_audit.copy()
        filter_audit["retained"] = False
        filter_audit["rejection_reason"] = "cadt_disabled_for_human_only_ablation"
        filter_summary = dict(filter_summary)
        filter_summary.update({"retained_rows": 0, "rejected_rows": int(len(cadt)),
            "cadt_disabled_for_human_only_ablation": True})
    label_map = {"Tier 1": 0, "Tier 2": 1, "Tier 3": 2}
    retained["y_encoded"] = retained["pseudo_label"].map(label_map)
    if retained["y_encoded"].isna().any(): raise ScenarioBError("CADT pseudo-labels must be Tier 1/2/3")
    retained["final_tier"] = retained["y_encoded"] + 1; retained["label"] = retained["y_encoded"]
    retained["has_human_rating"] = 0; retained["has_cadt_predicted"] = 1
    retained["label_source_type"] = "federated_teacher_pseudo_label"; retained["source_group"] = "cadt"
    retained["split"] = "train"; retained["project_group_id"] = "cadt::" + retained["cadt_record_id"].astype(str)
    retained["project_key_primary"] = retained["project_group_id"]
    agencies = {int(item["partition_id"]): item["agency"] for item in config["clients"]}
    loads = {partition: 0 for partition in agencies}; assignments: dict[int, list[int]] = {partition: [] for partition in agencies}
    human_classes = {partition: set(frame["y_encoded"].astype(int)) for partition, frame in human_clients.items()}
    for row_index in retained.sort_values("cadt_record_id", kind="stable").index:
        label = int(retained.loc[row_index, "y_encoded"]); eligible = [p for p in agencies if label in human_classes[p]]
        if not eligible: raise ScenarioBError(f"No agency client has human training examples for CADT class {label}")
        chosen = min(eligible, key=lambda partition: (loads[partition], partition)); assignments[chosen].append(row_index); loads[chosen] += 1
    clients: dict[int, pd.DataFrame] = {}; manifest_rows = []
    weight_policy = weighting_config or load_sample_weight_config()
    for partition, agency in agencies.items():
        human = human_clients[partition].copy(); auxiliary = retained.loc[assignments[partition]].copy()
        auxiliary["agency_name"] = agency
        combined = pd.concat([human, auxiliary], ignore_index=True, sort=False)
        human_mask = combined["has_human_rating"].eq(1); cadt_mask = combined["has_cadt_predicted"].eq(1) & ~human_mask
        weighted, _ = apply_explicit_sample_weights(combined, human_mask=human_mask, cadt_mask=cadt_mask, config=weight_policy)
        select_predictive_features(weighted); clients[partition] = weighted
        counts = weighted["y_encoded"].value_counts().to_dict()
        manifest_rows.append({"partition_id": partition, "agency": agency, "sample_count": len(weighted),
            "human_count": int(human_mask.sum()), "cadt_count": int(cadt_mask.sum()),
            **{f"tier_{tier+1}_count": int(counts.get(tier, 0)) for tier in range(3)}})
    if sum(len(value) for value in assignments.values()) != len(retained): raise ScenarioBError("Not every retained CADT row was assigned exactly once")
    summary = {"scenario": SCENARIO_NAME, "model_name": MODEL_NAME, "seed": seed,
        "teacher_model_sha256": lineage["model_sha256"], "base_scenario_a_bundle": str(scenario_a_bundle.resolve()),
        "cadt_input_rows": len(cadt), "cadt_retained_rows": len(retained), "cadt_assignment_counts": loads,
        "filter_summary": filter_summary, "validation_rows": len(validation), "validation_human_only": True,
        "final_test_loaded": False, "reliability_policy_id": reliability_policy["policy_id"],
        "reliability_coefficients": {name: item["coefficient"] for name, item in reliability_policy["components"].items()}}
    return clients, validation, pd.DataFrame(manifest_rows), {"summary": summary, "filter_audit": filter_audit,
        "available_cadt": cadt.copy(), "retained_cadt": retained.copy()}


def write_scenario_b_bundle(*, clients: dict[int, pd.DataFrame], validation: pd.DataFrame, manifest: pd.DataFrame,
                            build_audit: dict[str, Any], scenario_a_bundle: Path, preprocessor_path: Path,
                            output_directory: Path, config: dict[str, Any] | None = None) -> dict[str, Path]:
    policy = config or load_scenario_b_config()
    if output_directory.exists(): raise FileExistsError(f"Refusing to overwrite Scenario B bundle: {output_directory}")
    assert_human_only(validation, role="validation")
    scenario_a_snapshot = json.loads((scenario_a_bundle / "scenario_a_config_snapshot.json").read_text(encoding="utf-8"))
    if sha256_file(preprocessor_path) != scenario_a_snapshot.get("preprocessor_sha256"):
        raise ScenarioBError("Scenario B must reuse Scenario A's exact training-fitted preprocessor")
    preprocessor = joblib.load(preprocessor_path); assert_preprocessor_safe(preprocessor)
    output_directory.mkdir(parents=True, exist_ok=False); client_dir = output_directory / "clients"; client_dir.mkdir()
    paths = {}
    for item in policy["clients"]:
        partition, agency = int(item["partition_id"]), item["agency"]
        frame = clients[partition]; preprocessor.transform(select_predictive_features(frame))
        path = client_dir / f"{partition}_{agency}_train.csv"; frame.to_csv(path, index=False, lineterminator="\n"); paths[f"client_{partition}"] = path
    paths["validation"] = output_directory / "shared_human_validation.csv"; validation.to_csv(paths["validation"], index=False, lineterminator="\n")
    paths["manifest"] = output_directory / "client_manifest.csv"; manifest.to_csv(paths["manifest"], index=False, lineterminator="\n")
    paths["filter_audit"] = output_directory / "cadt_filter_audit.csv"; build_audit["filter_audit"].to_csv(paths["filter_audit"], index=False, lineterminator="\n")
    summary = build_audit["summary"]; paths["summary"] = output_directory / "scenario_b_summary.json"
    paths["summary"].write_text(json.dumps(summary, indent=2, sort_keys=True, allow_nan=False) + "\n", encoding="utf-8")
    snapshot = dict(policy); snapshot.update({"resolved_seed": summary["seed"], "scenario_a_bundle": str(scenario_a_bundle.resolve()),
        "preprocessor_path": str(preprocessor_path.resolve()), "preprocessor_sha256": sha256_file(preprocessor_path)})
    paths["config"] = output_directory / "scenario_b_config_snapshot.json"
    paths["config"].write_text(json.dumps(snapshot, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    paths["locked_test_reference"] = output_directory / "locked_test_reference.json"
    paths["locked_test_reference"].write_text(json.dumps({"loaded_into_scenario_b_bundle": False,
        "source": str((scenario_a_bundle / "locked_test_reference.json").resolve()),
        "access_policy": "final_evaluation_only_after_frozen_configuration"}, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return paths


def _load_bundle(directory: Path) -> tuple[dict[str, Any], pd.DataFrame]:
    snapshot = json.loads((directory / "scenario_b_config_snapshot.json").read_text(encoding="utf-8")); load_scenario_b_config_from_dict(snapshot)
    return snapshot, pd.read_csv(directory / "client_manifest.csv")


def load_scenario_b_config_from_dict(config: dict[str, Any]) -> dict[str, Any]:
    if config.get("scenario") != SCENARIO_NAME or config.get("model_name") != MODEL_NAME or config.get("client_count") != 3:
        raise ScenarioBError("Invalid Scenario B bundle configuration")
    return config


def _to_dmatrix(frame: pd.DataFrame, preprocessor, *, use_weights: bool) -> xgb.DMatrix:
    labels = pd.to_numeric(frame["y_encoded"], errors="raise").astype(int).to_numpy()
    weights = pd.to_numeric(frame["sample_weight"], errors="raise").to_numpy() if use_weights else None
    if use_weights and (not np.isfinite(weights).all() or (weights <= 0).any()): raise ScenarioBError("Scenario B weights must be finite and positive")
    return xgb.DMatrix(preprocessor.transform(select_predictive_features(frame)), label=labels, weight=weights)


def load_scenario_b_data(bundle_directory: Path, partition_id: int, *, local_preprocessor_path: str | None = None,
                         isolated: bool = False) -> tuple[xgb.DMatrix, xgb.DMatrix, int, int]:
    from .deployment_bundle import assert_isolated_client, verified_preprocessor
    snapshot, manifest = _load_bundle(bundle_directory); row = manifest.loc[pd.to_numeric(manifest["partition_id"]).eq(partition_id)]
    if len(row) != 1: raise ScenarioBError(f"Scenario B requires one manifest row for partition {partition_id}")
    agency = row.iloc[0]["agency"]
    if isolated:
        assert_isolated_client(bundle_directory, partition_id, str(agency))
    train = pd.read_csv(bundle_directory / "clients" / f"{partition_id}_{agency}_train.csv", low_memory=False)
    validation = pd.read_csv(bundle_directory / "shared_human_validation.csv", low_memory=False); assert_human_only(validation, role="validation")
    preprocessor = joblib.load(verified_preprocessor(snapshot, local_preprocessor_path)); assert_preprocessor_safe(preprocessor)
    return _to_dmatrix(train, preprocessor, use_weights=True), _to_dmatrix(validation, preprocessor, use_weights=False), len(train), len(validation)


def load_scenario_b_validation(bundle_directory: Path) -> xgb.DMatrix:
    snapshot, _ = _load_bundle(bundle_directory); validation = pd.read_csv(bundle_directory / "shared_human_validation.csv", low_memory=False)
    assert_human_only(validation, role="validation"); return _to_dmatrix(validation, joblib.load(snapshot["preprocessor_path"]), use_weights=False)


def evaluate_scenario_b_booster(booster: xgb.Booster, validation: xgb.DMatrix) -> dict[str, Any]:
    probabilities = np.asarray(booster.predict(validation)); predictions = probabilities.argmax(axis=1) if probabilities.ndim == 2 else probabilities.astype(int)
    return evaluate_multiclass(validation.get_label().astype(int), predictions, label_format="encoded")
