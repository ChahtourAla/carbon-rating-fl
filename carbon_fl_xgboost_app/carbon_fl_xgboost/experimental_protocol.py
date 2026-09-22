"""Strict validation for the versioned experimental protocol."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any


class ProtocolError(ValueError):
    """Raised when an experimental protocol is incomplete or unsafe."""


TOP_LEVEL_FIELDS = {
    "protocol_id", "protocol_schema_version", "status", "study_definition", "dataset",
    "duplicate_resolution", "label_harmonization", "feature_schema", "preprocessing", "splits",
    "cadt", "randomness", "evaluation", "federation", "hyperparameter_selection",
    "final_test_access", "outputs",
}
REQUIRED_METRICS = {
    "accuracy", "balanced_accuracy", "macro_precision", "macro_recall", "macro_f1", "weighted_f1",
    "tier_1_precision", "tier_1_recall", "tier_1_f1", "tier_2_precision", "tier_2_recall",
    "tier_1_support", "tier_2_f1", "tier_2_support", "tier_3_precision", "tier_3_recall", "tier_3_f1",
    "tier_3_support", "confusion_matrix",
}
EXPECTED_SEEDS = [42, 123, 2026, 777, 1001]
EXPECTED_DIRICHLET = [1.0, 0.5, 0.1]


def _require_object(value: Any, name: str) -> dict[str, Any]:
    if not isinstance(value, dict):
        raise ProtocolError(f"{name} must be an object")
    return value


def _require_fields(obj: dict[str, Any], fields: set[str], name: str) -> None:
    missing = fields - set(obj)
    if missing:
        raise ProtocolError(f"{name} is missing required fields: {sorted(missing)}")


def _require_false(obj: dict[str, Any], field: str, name: str) -> None:
    if obj.get(field) is not False:
        raise ProtocolError(f"{name}.{field} must be false")


def validate_protocol(protocol: Any, repo_root: Path | None = None) -> dict[str, Any]:
    root = _require_object(protocol, "protocol")
    _require_fields(root, TOP_LEVEL_FIELDS, "protocol")
    if root["protocol_schema_version"] != "1.0":
        raise ProtocolError("protocol_schema_version must be '1.0'")

    dataset = _require_object(root["dataset"], "dataset")
    _require_fields(dataset, {"manifest_version", "manifest_path", "sources", "change_policy"}, "dataset")
    if not isinstance(dataset["sources"], list) or {item.get("id") for item in dataset["sources"] if isinstance(item, dict)} != {"calyx", "bezero", "sylvera", "cadt"}:
        raise ProtocolError("dataset.sources must define exactly Calyx, BeZero, Sylvera, and CADT")
    if repo_root is not None:
        manifest_path = repo_root / str(dataset["manifest_path"])
        if not manifest_path.is_file():
            raise ProtocolError(f"Referenced dataset manifest does not exist: {dataset['manifest_path']}")
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        if str(manifest.get("manifest_schema_version")) != str(dataset.get("manifest_schema_version")):
            raise ProtocolError("Referenced dataset manifest schema version does not match the protocol")
        names = {entry.get("dataset_name") for entry in manifest.get("datasets", [])}
        expected_names = {entry.get("dataset_name") for entry in dataset["sources"]}
        if names != expected_names:
            raise ProtocolError("Protocol dataset sources do not match the referenced manifest")

    preprocessing = _require_object(root["preprocessing"], "preprocessing")
    if preprocessing.get("fit_scope") != "human_training_only":
        raise ProtocolError("preprocessing.fit_scope must be human_training_only")
    _require_false(preprocessing, "validation_and_test_fit_allowed", "preprocessing")

    splits = _require_object(root["splits"], "splits")
    _require_fields(splits, {"human_training", "human_validation", "human_test", "split_seeds", "shared_across_all_models_and_partitions_within_seed", "shared_across_split_seeds"}, "splits")
    train = _require_object(splits["human_training"], "splits.human_training")
    validation = _require_object(splits["human_validation"], "splits.human_validation")
    test = _require_object(splits["human_test"], "splits.human_test")
    fractions = [train.get("fraction"), validation.get("fraction"), test.get("fraction")]
    if not all(isinstance(value, (int, float)) and 0 < value < 1 for value in fractions) or abs(sum(fractions) - 1.0) > 1e-9:
        raise ProtocolError("Human train/validation/test fractions must be positive and sum to 1")
    if validation.get("human_only") is not True or test.get("human_only") is not True or test.get("locked") is not True:
        raise ProtocolError("Validation and locked test sets must be human-only")
    for field in ("training_allowed", "teacher_training_allowed", "preprocessing_fit_allowed"):
        _require_false(validation, field, "splits.human_validation")
        _require_false(test, field, "splits.human_test")
    _require_false(test, "tuning_allowed", "splits.human_test")
    if splits.get("split_seeds") != EXPECTED_SEEDS:
        raise ProtocolError(f"split_seeds must be {EXPECTED_SEEDS}")
    if splits.get("shared_across_all_models_and_partitions_within_seed") is not True or splits.get("shared_across_split_seeds") is not False:
        raise ProtocolError("Each seeded split must be shared across models and partitions, but distinct split seeds are allowed")

    cadt = _require_object(root["cadt"], "cadt")
    for field in ("allowed_in_human_validation", "allowed_in_human_test", "validation_or_test_in_teacher_or_pseudo_labeling"):
        _require_false(cadt, field, "cadt")
    if cadt.get("primary_teacher") != "federated_human_training_only":
        raise ProtocolError("The primary CADT teacher must be federated and human-training-only")
    reliability = _require_object(cadt.get("reliability_formula"), "cadt.reliability_formula")
    if set(reliability) != {"domain_similarity", "metadata_completeness", "registry_recognition", "methodology_availability_recognition", "date_availability_validity"} or abs(sum(reliability.values()) - 1.0) > 1e-9:
        raise ProtocolError("CADT reliability components must be complete and sum to 1")

    randomness = _require_object(root["randomness"], "randomness")
    if randomness.get("experiment_seeds") != EXPECTED_SEEDS or randomness.get("split_seeds") != EXPECTED_SEEDS or randomness.get("split_seed_is_fixed_across_experiment_seeds") is not False:
        raise ProtocolError(f"experiment_seeds and split_seeds must both be {EXPECTED_SEEDS}")

    evaluation = _require_object(root["evaluation"], "evaluation")
    if evaluation.get("primary_metric") != "macro_f1" or set(evaluation.get("metrics", [])) != REQUIRED_METRICS:
        raise ProtocolError("Evaluation must define macro_f1 as primary and the complete required metric set")
    _require_false(evaluation, "manual_metric_copying_allowed", "evaluation")

    federation = _require_object(root["federation"], "federation")
    if federation.get("controlled_client_count") != 3:
        raise ProtocolError("Controlled IID/non-IID experiments must use three clients")
    partitions = federation.get("controlled_partitions")
    if not isinstance(partitions, list) or len(partitions) != 4 or any(item.get("client_count") != 3 for item in partitions if isinstance(item, dict)):
        raise ProtocolError("Controlled partitions must contain four three-client definitions")
    iid = [item for item in partitions if item.get("type") == "iid"]
    alphas = [item.get("alpha") for item in partitions if item.get("type") == "dirichlet"]
    if len(iid) != 1 or iid[0].get("alpha") is not None or alphas != EXPECTED_DIRICHLET:
        raise ProtocolError(f"Partitions must define IID and Dirichlet alphas {EXPECTED_DIRICHLET}")

    tuning = _require_object(root["hyperparameter_selection"], "hyperparameter_selection")
    if tuning.get("selection_data") != "human_validation_only":
        raise ProtocolError("Hyperparameter selection must use human validation only")
    _require_false(tuning, "final_test_allowed", "hyperparameter_selection")

    final_test = _require_object(root["final_test_access"], "final_test_access")
    if final_test.get("allowed_stage") != "final_evaluation" or final_test.get("access_must_be_logged") is not True:
        raise ProtocolError("Final-test access must be restricted to logged final evaluation")
    if final_test.get("frozen_configuration_required") is not True:
        raise ProtocolError("Final-test access requires a frozen configuration artifact")
    _require_false(final_test, "development_access_allowed", "final_test_access")
    _require_false(final_test, "selection_from_test_metrics_allowed", "final_test_access")

    outputs = _require_object(root["outputs"], "outputs")
    if outputs.get("reuse_nonempty_directory_allowed") is not False or "unique-suffix" not in str(outputs.get("run_directory_pattern", "")):
        raise ProtocolError("Outputs must use unique, non-overwriting run directories")
    if not isinstance(outputs.get("required_provenance"), list) or not outputs["required_provenance"]:
        raise ProtocolError("outputs.required_provenance must be a non-empty list")
    return root


def load_and_validate_protocol(path: Path, repo_root: Path | None = None) -> dict[str, Any]:
    try:
        protocol = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise ProtocolError(f"Cannot read protocol {path}: {exc}") from exc
    return validate_protocol(protocol, repo_root=repo_root)
