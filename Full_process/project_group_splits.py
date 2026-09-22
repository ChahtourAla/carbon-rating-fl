"""Deterministic, project-group-isolated human train/validation/test splits."""

from __future__ import annotations

import json
import hashlib
from pathlib import Path
from typing import Any

import pandas as pd
from sklearn.model_selection import train_test_split

from split_integrity import assert_split_integrity

REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CONFIG = REPO_ROOT / "configs" / "project_group_splits_v1.json"
EXPECTED_SEEDS = [42, 123, 2026, 777, 1001]


class SplitConfigurationError(ValueError):
    pass


def load_split_config(path: Path = DEFAULT_CONFIG) -> dict[str, Any]:
    try:
        config = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise SplitConfigurationError(f"Cannot read split configuration {path}: {exc}") from exc
    if config.get("schema_version") != "1.0" or not str(config.get("split_version", "")).startswith("project_group_splits_v"):
        raise SplitConfigurationError("Split configuration requires schema 1.0 and a versioned project_group_splits identifier")
    if config.get("seeds") != EXPECTED_SEEDS:
        raise SplitConfigurationError(f"Split seeds must be exactly {EXPECTED_SEEDS}")
    fractions = config.get("fractions", {})
    if set(fractions) != {"train", "validation", "test"} or any(not isinstance(value, (int, float)) or value <= 0 for value in fractions.values()) or abs(sum(fractions.values()) - 1.0) > 1e-9:
        raise SplitConfigurationError("Train, validation, and test fractions must be positive and sum to one")
    if config.get("human_only_required") is not True:
        raise SplitConfigurationError("Project splits must require human-only data")
    return config


def require_approved_target_policy(config: dict[str, Any]) -> str:
    policy = config.get("approved_conflict_resolution_policy")
    action = config.get("unresolved_target_action")
    if not policy or action not in {"exclude", "fail"}:
        raise SplitConfigurationError(config.get("blocked_reason", "An approved target policy is required"))
    return str(policy)


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _verify_source_manifest(repo_root: Path, config: dict[str, Any]) -> dict[str, Any]:
    relative = config.get("source_manifest")
    if not relative:
        raise SplitConfigurationError("Approved splits require a frozen source_manifest")
    path = repo_root / relative
    if not path.is_file():
        raise FileNotFoundError(f"Frozen source manifest is missing: {path}")
    manifest = json.loads(path.read_text(encoding="utf-8"))
    if manifest.get("dataset_version") != config.get("human_dataset_version"):
        raise SplitConfigurationError("Frozen manifest dataset version does not match split configuration")
    for artifact in manifest.get("artifacts", []):
        artifact_path = repo_root / artifact["path"]
        if not artifact_path.is_file() or _sha256(artifact_path) != artifact.get("sha256"):
            raise SplitConfigurationError(f"Frozen source artifact changed: {artifact['path']}")
    return manifest


def generate_split_assignments(
    projects: pd.DataFrame,
    *,
    seeds: list[int],
    fractions: dict[str, float],
    group_column: str = "project_group_id",
    target_column: str = "resolved_target_tier",
) -> pd.DataFrame:
    required = {group_column, target_column}
    if missing := required - set(projects.columns):
        raise SplitConfigurationError(f"Projects lack split columns: {sorted(missing)}")
    if projects[group_column].isna().any() or projects[group_column].duplicated().any():
        raise SplitConfigurationError("Each canonical project group must appear exactly once before splitting")
    tiers = pd.to_numeric(projects[target_column], errors="coerce")
    if tiers.isna().any() or not tiers.astype(int).isin([1, 2, 3]).all():
        raise SplitConfigurationError("Every included project requires one valid resolved tier")
    ordered = projects[[group_column]].copy()
    ordered[target_column] = tiers.astype(int)
    ordered = ordered.sort_values(group_column, kind="stable").reset_index(drop=True)
    registries: list[pd.DataFrame] = []
    validation_within_pool = fractions["validation"] / (fractions["train"] + fractions["validation"])
    for seed in seeds:
        train_pool, test = train_test_split(
            ordered,
            test_size=fractions["test"],
            random_state=seed,
            stratify=ordered[target_column],
        )
        train, validation = train_test_split(
            train_pool,
            test_size=validation_within_pool,
            random_state=seed,
            stratify=train_pool[target_column],
        )
        pieces = []
        for split_name, frame in (("train", train), ("validation", validation), ("test", test)):
            item = frame.copy()
            item["split"] = split_name
            item["split_seed"] = seed
            pieces.append(item)
        registry = pd.concat(pieces, ignore_index=True).sort_values(group_column, kind="stable")
        if len(registry) != len(ordered) or registry[group_column].duplicated().any():
            raise SplitConfigurationError(f"Project-group isolation failed for seed {seed}")
        registries.append(registry)
    return pd.concat(registries, ignore_index=True)[["split_seed", group_column, target_column, "split"]]


def build_distribution_report(registry: pd.DataFrame, target_column: str = "resolved_target_tier") -> pd.DataFrame:
    counts = registry.groupby(["split_seed", "split", target_column], sort=True).size().rename("count").reset_index()
    totals = counts.groupby(["split_seed", "split"])["count"].transform("sum")
    counts["proportion_within_split"] = counts["count"] / totals
    split_totals = registry.groupby(["split_seed", "split"], sort=True).size().rename("split_count").reset_index()
    seed_totals = split_totals.groupby("split_seed")["split_count"].transform("sum")
    split_totals["proportion_of_seed_dataset"] = split_totals["split_count"] / seed_totals
    return counts.merge(split_totals, on=["split_seed", "split"], validate="many_to_one")


def build_repository_splits(repo_root: Path = REPO_ROOT, config_path: Path = DEFAULT_CONFIG) -> dict[str, Any]:
    config = load_split_config(config_path)
    policy = require_approved_target_policy(config)
    manifest = _verify_source_manifest(repo_root, config) if config.get("source_manifest") else None
    root = repo_root / config["human_dataset_root"]
    projects = pd.read_csv(root / config["projects_file"], low_memory=False)
    if "dataset_kind" not in projects or set(projects["dataset_kind"].dropna()) != {"human_only"}:
        raise SplitConfigurationError("Split source must be explicitly human-only")
    if config.get("source_mode") == "approved_model_ready_projects":
        if set(projects["conflict_resolution_policy"].dropna()) != {policy}:
            raise SplitConfigurationError("Model-ready projects do not use the approved conflict policy")
        if "model_ready" not in projects or not projects["model_ready"].astype(bool).all():
            raise SplitConfigurationError("Split source contains non-model-ready projects")
        selected = projects[[config["group_column"], config["target_column"]]].copy()
        audit = pd.read_csv(root / config["audit_projects_file"], low_memory=False)
        unresolved_count = int((~audit["model_ready"].astype(bool)).sum())
    else:
        outcomes = pd.read_csv(root / config["policy_outcomes_file"], low_memory=False)
        selected = outcomes.loc[outcomes["conflict_resolution_policy"] == policy, [config["group_column"], config["target_column"]]].copy()
        if len(selected) != len(projects):
            raise SplitConfigurationError(f"Approved policy {policy!r} does not cover every project group")
        unresolved = selected[config["target_column"]].isna()
        if unresolved.any() and config["unresolved_target_action"] == "fail":
            raise SplitConfigurationError(f"Approved policy leaves {int(unresolved.sum())} project targets unresolved")
        unresolved_count = int(unresolved.sum())
        selected = selected.loc[~unresolved].copy()
    registry = generate_split_assignments(selected, seeds=config["seeds"], fractions=config["fractions"], group_column=config["group_column"], target_column=config["target_column"])
    audit_columns = [config["group_column"], "project_key_primary", "registry_name", "registry_project_id", "dataset_kind"]
    audit_source = projects[audit_columns].copy()
    for seed, seed_registry in registry.groupby("split_seed", sort=True):
        enriched = seed_registry.merge(audit_source, on=config["group_column"], how="left", validate="one_to_one")
        assert_split_integrity(
            {split_name: frame.copy() for split_name, frame in enriched.groupby("split", sort=False)},
            family_name=f"{config['split_version']}__seed-{seed}",
        )
    source_path = root / config["projects_file"]
    return {"config": config, "registry": registry, "distribution": build_distribution_report(registry, config["target_column"]), "summary": {"split_version": config["split_version"], "human_dataset_version": config["human_dataset_version"], "source_manifest_version": manifest.get("manifest_version") if manifest else None, "source_manifest_sha256": _sha256(repo_root / config["source_manifest"]) if manifest else None, "source_projects_sha256": _sha256(source_path), "conflict_resolution_policy": policy, "unresolved_target_action": config["unresolved_target_action"], "included_project_groups": len(selected), "excluded_unresolved_groups": unresolved_count, "seeds": config["seeds"], "fractions": config["fractions"], "common_within_seed_across": config["common_within_seed_across"]}}


def write_split_outputs(result: dict[str, Any], output_dir: Path) -> dict[str, Path]:
    if output_dir.exists():
        raise FileExistsError(f"Refusing to overwrite split registry directory: {output_dir}")
    output_dir.mkdir(parents=True, exist_ok=False)
    paths = {"registry": output_dir / "split_assignment_registry.csv", "distribution": output_dir / "split_tier_distributions.csv", "summary": output_dir / "split_summary.json", "config_snapshot": output_dir / "split_config_snapshot.json", "hashes": output_dir / "split_output_hashes.json"}
    result["registry"].to_csv(paths["registry"], index=False, lineterminator="\n")
    result["distribution"].to_csv(paths["distribution"], index=False, lineterminator="\n")
    paths["summary"].write_text(json.dumps(result["summary"], indent=2, sort_keys=True) + "\n", encoding="utf-8")
    paths["config_snapshot"].write_text(json.dumps(result["config"], indent=2, sort_keys=True) + "\n", encoding="utf-8")
    paths["hashes"].write_text(json.dumps({
        "algorithm": "sha256",
        "outputs": {name: {"path": path.name, "sha256": _sha256(path)} for name, path in paths.items() if name != "hashes"},
    }, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return paths
