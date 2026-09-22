"""Build an evidence-preserving, human-only project dataset without selecting a conflict policy."""

from __future__ import annotations

import json
import hashlib
from pathlib import Path
from typing import Any

import pandas as pd

from conflicting_rating_resolution import POLICY_NAMES, load_resolution_config, resolve_rating_group
from project_matching_v2 import consolidate_matched_rows, load_matching_policy, match_projects
from step1_prepare_human_sources_v1 import prepare_bezero, prepare_calyx, prepare_sylvera
from step2_merge_human_sources_v1 import enrich_step1_frame

REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CONFIG = REPO_ROOT / "configs" / "human_only_project_dataset_v1.json"


class HumanDatasetError(ValueError):
    pass


def load_dataset_config(path: Path = DEFAULT_CONFIG) -> dict[str, Any]:
    try:
        config = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise HumanDatasetError(f"Cannot read human-only dataset configuration {path}: {exc}") from exc
    if config.get("schema_version") != "1.0" or config.get("dataset_kind") != "human_only":
        raise HumanDatasetError("Human-only dataset configuration requires schema 1.0 and dataset_kind human_only")
    if config.get("allowed_agencies") != ["calyx", "bezero", "sylvera"]:
        raise HumanDatasetError("The human-only agency allowlist must be exactly Calyx, BeZero, and Sylvera")
    required_refs = {"label_harmonization_config", "project_matching_config", "conflict_resolution_config"}
    if missing := required_refs - set(config):
        raise HumanDatasetError(f"Dataset configuration lacks policy references: {sorted(missing)}")
    return config


def _voting_records(group: pd.DataFrame) -> tuple[pd.DataFrame | None, str, int]:
    """Return one tier per agency; preserve conflicts as unresolved instead of guessing."""
    rows: list[pd.Series] = []
    collapsed = 0
    for _, agency_rows in group.groupby("agency", sort=True):
        tiers = agency_rows["target_tier_num"].astype(int).unique()
        if len(tiers) != 1:
            return None, "same_agency_conflict_unresolved", collapsed
        ordered = agency_rows.sort_values(
            ["source_rating_field", "original_rating", "project_key"], kind="stable"
        )
        rows.append(ordered.iloc[0])
        collapsed += len(ordered) - 1
    return pd.DataFrame(rows).reset_index(drop=True), "ready", collapsed


def _validate_human_records(rows: pd.DataFrame, config: dict[str, Any]) -> None:
    required = {
        "agency", "source_agency", "source_file", "source_rating_field", "original_rating",
        "normalized_rating", "harmonized_tier", "target_tier", "target_tier_num",
        "mapping_rule_id", "match_group_id",
    }
    if missing := required - set(rows.columns):
        raise HumanDatasetError(f"Human rating records lack audit columns: {sorted(missing)}")
    agencies = set(rows["agency"].astype(str).str.lower())
    if agencies != set(config["allowed_agencies"]):
        raise HumanDatasetError(f"Unexpected or missing agencies: {sorted(agencies)}")
    source_columns = [column for column in ("agency", "source_agency", "source_file") if column in rows]
    source_text = rows[source_columns].fillna("").astype(str).agg(" ".join, axis=1).str.lower()
    for tag in config["forbidden_source_tags"]:
        if source_text.str.contains(tag.lower(), regex=False).any():
            raise HumanDatasetError(f"Forbidden source tag found in human-only records: {tag}")
    provenance = ["source_rating_field", "original_rating", "normalized_rating", "harmonized_tier", "mapping_rule_id"]
    if rows[provenance].isna().any().any() or rows[provenance].astype(str).apply(lambda column: column.str.strip().eq("")).any().any():
        raise HumanDatasetError("Every retained human rating must have complete original and harmonized provenance")
    if not rows["target_tier_num"].astype(int).isin([1, 2, 3]).all():
        raise HumanDatasetError("Human records contain an invalid harmonized tier")


def build_human_only_dataset(repo_root: Path = REPO_ROOT, config_path: Path = DEFAULT_CONFIG) -> dict[str, Any]:
    config = load_dataset_config(config_path)
    matching = load_matching_policy(repo_root / config["project_matching_config"])
    resolution = load_resolution_config(repo_root / config["conflict_resolution_config"])
    selected_policy = config.get("primary_conflict_resolution_policy")
    if selected_policy != resolution.get("primary_policy"):
        if selected_policy is not None or resolution.get("primary_policy") is not None:
            raise HumanDatasetError("Dataset and conflict-resolution configurations select different primary policies")
    preparers = {"calyx": prepare_calyx, "bezero": prepare_bezero, "sylvera": prepare_sylvera}
    frames: list[pd.DataFrame] = []
    reconciliation_rows: list[dict[str, Any]] = []
    for agency in config["allowed_agencies"]:
        path = repo_root / config["raw_inputs"][agency]
        if not path.is_file():
            raise FileNotFoundError(f"Missing raw human input: {path}")
        raw = pd.read_csv(path, low_memory=False)
        prepared = preparers[agency](raw)
        frames.append(enrich_step1_frame(prepared, path.name))
        reconciliation_rows.append({"agency": agency, "raw_rows": len(raw), "retained_harmonized_rows": len(prepared), "excluded_rows": len(raw) - len(prepared)})

    human = pd.concat(frames, ignore_index=True)
    matched, pair_evidence, review_rows = match_projects(human, matching)
    _validate_human_records(matched, config)
    legacy_projects, group_evidence = consolidate_matched_rows(matched, pair_evidence, review_rows, matching)
    legacy_label_columns = ["weighted_score", "final_resolution", "final_tier"]
    projects = legacy_projects.drop(columns=legacy_label_columns)

    rating_fields = [
        "agency", "source_agency", "source_file", "source_rating_field", "original_rating",
        "normalized_rating", "harmonized_tier", "target_tier_num", "mapping_rule_id",
        "mapping_explanation", "project_key",
    ]
    policy_rows: list[dict[str, Any]] = []
    project_audit: dict[str, dict[str, Any]] = {}
    primary_outcomes: dict[str, dict[str, Any]] = {}
    for group_id, group in matched.groupby("match_group_id", sort=True):
        ordered = group.sort_values(["agency", "source_rating_field", "original_rating"], kind="stable")
        records = ordered[rating_fields].where(pd.notna(ordered[rating_fields]), None).to_dict("records")
        project_audit[str(group_id)] = {
            "rating_records_json": json.dumps(records, sort_keys=True, ensure_ascii=False),
            "has_rating_disagreement": bool(group["target_tier_num"].astype(int).nunique() > 1),
        }
        voting, voting_status, collapsed = _voting_records(group)
        for policy_name in POLICY_NAMES:
            policy_input = voting if voting is not None else group
            outcome = resolve_rating_group(policy_input, policy_name, resolution)
            if policy_name == selected_policy and voting is None:
                outcome = {
                    "policy": policy_name, "resolved_tier": None,
                    "status": voting_status, "score": None,
                    "has_disagreement": True,
                }
            policy_rows.append({
                "project_group_id": group_id,
                "conflict_resolution_policy": policy_name,
                "resolved_target_tier": outcome["resolved_tier"],
                "resolution_status": outcome["status"],
                "resolution_score": outcome.get("score"),
                "has_rating_disagreement": outcome["has_disagreement"],
                "rating_count": len(group),
                "agency_count": group["agency"].nunique(),
                "voting_record_count": len(voting) if voting is not None else pd.NA,
                "same_tier_duplicate_records_collapsed_for_voting": collapsed,
            })
            if policy_name == selected_policy:
                primary_outcomes[str(group_id)] = outcome
    projects["rating_records_json"] = projects["project_group_id"].map(lambda value: project_audit[str(value)]["rating_records_json"])
    projects["has_rating_disagreement"] = projects["project_group_id"].map(lambda value: project_audit[str(value)]["has_rating_disagreement"])
    if selected_policy is None:
        projects["conflict_resolution_policy"] = "UNSELECTED"
        projects["resolution_status"] = "unselected"
        projects["resolved_target_tier"] = pd.Series(pd.NA, index=projects.index, dtype="Int64")
    else:
        projects["conflict_resolution_policy"] = selected_policy
        projects["resolution_status"] = projects["project_group_id"].map(
            lambda value: primary_outcomes[str(value)]["status"]
        )
        projects["resolved_target_tier"] = pd.array(
            projects["project_group_id"].map(
                lambda value: primary_outcomes[str(value)]["resolved_tier"]
            ), dtype="Int64"
        )
    projects["model_ready"] = projects["resolved_target_tier"].notna()
    projects["exclusion_reason"] = projects["resolution_status"].where(
        ~projects["model_ready"], pd.NA
    )
    projects["dataset_version"] = config["dataset_version"]
    projects["dataset_kind"] = config["dataset_kind"]
    outcomes = pd.DataFrame(policy_rows)

    distribution_rows: list[dict[str, Any]] = []
    for agency, group in matched.groupby("agency", sort=True):
        for tier, count in group["target_tier_num"].astype(int).value_counts().sort_index().items():
            distribution_rows.append({"scope": "agency_rating_records", "policy": "not_applicable", "agency": agency, "tier": int(tier), "count": int(count)})
    for tier, count in matched["target_tier_num"].astype(int).value_counts().sort_index().items():
        distribution_rows.append({"scope": "all_human_rating_records", "policy": "not_applicable", "agency": "all", "tier": int(tier), "count": int(count)})
    for policy_name, group in outcomes.dropna(subset=["resolved_target_tier"]).groupby("conflict_resolution_policy", sort=False):
        for tier, count in group["resolved_target_tier"].astype(int).value_counts().sort_index().items():
            distribution_rows.append({"scope": "resolved_projects", "policy": policy_name, "agency": "all", "tier": int(tier), "count": int(count)})

    reconciliation = pd.DataFrame(reconciliation_rows)
    reconciliation.loc[len(reconciliation)] = {"agency": "all", "raw_rows": int(reconciliation["raw_rows"].sum()), "retained_harmonized_rows": len(matched), "excluded_rows": int(reconciliation["excluded_rows"].sum())}
    primary_rows = outcomes[outcomes["conflict_resolution_policy"] == selected_policy] if selected_policy else pd.DataFrame()
    summary = {
        "dataset_version": config["dataset_version"],
        "dataset_kind": "human_only",
        "primary_conflict_resolution_policy": selected_policy,
        "selection_status": config["selection_status"],
        "raw_rows": int(reconciliation.iloc[-1]["raw_rows"]),
        "retained_human_rating_rows": len(matched),
        "project_groups": len(projects),
        "agreement_groups": int((~projects["has_rating_disagreement"]).sum()),
        "disagreement_groups": int(projects["has_rating_disagreement"].sum()),
        "manual_review_unmerged_rows": int((projects["match_status"] == "manual_review_unmerged").sum()),
        "agencies": sorted(matched["agency"].unique().tolist()),
        "mapped_rows": len(matched),
        "excluded_ratings": int(reconciliation.iloc[-1]["excluded_rows"]),
        "unique_canonical_projects": len(projects),
        "resolved_projects": int(projects["model_ready"].sum()),
        "unresolved_projects": int((~projects["model_ready"]).sum()),
        "resolved_tier_counts": {
            f"Tier {tier}": int((projects["resolved_target_tier"] == tier).sum())
            for tier in (1, 2, 3)
        },
        "counts_by_agency": {
            agency: int(count) for agency, count in matched["agency"].value_counts().sort_index().items()
        },
        "resolution_status_counts": (
            {str(status): int(count) for status, count in primary_rows["resolution_status"].value_counts().sort_index().items()}
            if selected_policy else {"unselected": len(projects)}
        ),
        "same_tier_duplicate_records_collapsed_for_voting": (
            int(primary_rows["same_tier_duplicate_records_collapsed_for_voting"].sum())
            if selected_policy else 0
        ),
    }
    return {"config": config, "rating_records": matched, "projects": projects, "policy_outcomes": outcomes, "group_evidence": group_evidence, "pair_evidence": pair_evidence, "manual_review": review_rows, "row_reconciliation": reconciliation, "class_distribution": pd.DataFrame(distribution_rows), "summary": summary}


def _write_records(path: Path, records: list[dict[str, Any]]) -> None:
    pd.DataFrame(records).to_csv(path, index=False, lineterminator="\n")


def write_human_only_dataset(result: dict[str, Any], output_dir: Path) -> dict[str, Path]:
    if output_dir.exists():
        raise FileExistsError(f"Refusing to overwrite human-only dataset directory: {output_dir}")
    output_dir.mkdir(parents=True, exist_ok=False)
    paths = {
        "rating_records": output_dir / "human_rating_records.csv",
        "projects": output_dir / "human_projects_audit.csv",
        "model_ready_projects": output_dir / "human_projects_model_ready.csv",
        "policy_outcomes": output_dir / "conflict_policy_outcomes.csv",
        "group_evidence": output_dir / "group_match_evidence.csv",
        "pair_evidence": output_dir / "pair_match_evidence.csv",
        "manual_review": output_dir / "manual_review.csv",
        "row_reconciliation": output_dir / "row_count_reconciliation.csv",
        "class_distribution": output_dir / "class_distribution_reconciliation.csv",
        "summary": output_dir / "dataset_summary.json",
        "config_snapshot": output_dir / "dataset_config_snapshot.json",
        "hashes": output_dir / "output_hashes.json",
    }
    for key in ("rating_records", "projects", "policy_outcomes", "group_evidence", "row_reconciliation", "class_distribution"):
        result[key].to_csv(paths[key], index=False, lineterminator="\n")
    _write_records(paths["pair_evidence"], result["pair_evidence"])
    _write_records(paths["manual_review"], result["manual_review"])
    paths["summary"].write_text(json.dumps(result["summary"], indent=2, sort_keys=True) + "\n", encoding="utf-8")
    paths["config_snapshot"].write_text(json.dumps(result["config"], indent=2, sort_keys=True) + "\n", encoding="utf-8")
    result["projects"].loc[result["projects"]["model_ready"]].to_csv(
        paths["model_ready_projects"], index=False, lineterminator="\n"
    )
    hashed = {}
    for name, path in sorted(paths.items()):
        if name == "hashes":
            continue
        hashed[name] = {
            "relative_path": path.relative_to(output_dir).as_posix(),
            "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
            "size_bytes": path.stat().st_size,
        }
    paths["hashes"].write_text(
        json.dumps({"algorithm": "sha256", "outputs": hashed}, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    return paths
