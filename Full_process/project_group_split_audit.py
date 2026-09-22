"""Read-only, fail-loud audit of approved project-group split registries."""
from __future__ import annotations

import json
from itertools import combinations
from pathlib import Path
from typing import Any

import pandas as pd

from project_matching_v2 import load_matching_policy
from split_integrity import _canonical_keys

REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CONFIG = REPO_ROOT / "configs/project_group_split_audit_v2.json"


class ProjectSplitAuditError(ValueError):
    pass


def load_audit_config(path: Path = DEFAULT_CONFIG) -> dict[str, Any]:
    config = json.loads(path.read_text(encoding="utf-8"))
    required = {
        "schema_version", "audit_version", "split_version", "assignment_registry",
        "model_ready_projects", "human_rating_records", "project_matching_config",
        "allowed_agencies", "seeds", "valid_tiers", "human_splits",
        "source_columns", "cadt_patterns", "pseudo_patterns", "output_root",
    }
    if missing := required - set(config):
        raise ProjectSplitAuditError(f"Audit configuration lacks: {sorted(missing)}")
    if config["schema_version"] != "1.0" or len(set(config["seeds"])) != len(config["seeds"]):
        raise ProjectSplitAuditError("Invalid audit schema or duplicate seeds")
    return config


def _finding(check: str, count: int, examples: list[str] | None = None) -> dict[str, Any]:
    return {
        "check": check, "status": "fail" if count else "pass", "count": int(count),
        "examples": ";".join((examples or [])[:10]),
    }


def _tag_mask(frame: pd.DataFrame, columns: list[str], patterns: list[str]) -> pd.Series:
    mask = pd.Series(False, index=frame.index)
    for column in columns:
        if column not in frame:
            continue
        values = frame[column].fillna("").astype(str).str.casefold()
        for pattern in patterns:
            mask |= values.str.contains(str(pattern).casefold(), regex=False)
    return mask


def audit_seed(
    assignments: pd.DataFrame,
    projects: pd.DataFrame,
    ratings: pd.DataFrame,
    *,
    seed: int,
    config: dict[str, Any],
    matching_policy: dict[str, Any],
) -> dict[str, Any]:
    rows = assignments.loc[pd.to_numeric(assignments["split_seed"], errors="coerce").eq(seed)].copy()
    findings: list[dict[str, Any]] = []
    required = {"project_group_id", "resolved_target_tier", "split"}
    missing_columns = sorted(required - set(rows))
    if missing_columns:
        raise ProjectSplitAuditError(f"Assignment registry lacks columns: {missing_columns}")

    invalid_splits = rows.loc[~rows["split"].isin(config["human_splits"]), "split"].astype(str).unique().tolist()
    findings.append(_finding("invalid_split_name", len(invalid_splits), invalid_splits))
    duplicate_groups = rows.loc[rows["project_group_id"].duplicated(keep=False), "project_group_id"].astype(str).unique().tolist()
    findings.append(_finding("canonical_project_groups_crossing_splits", len(duplicate_groups), duplicate_groups))
    unique_rows = rows.sort_values(["project_group_id", "split"], kind="stable").drop_duplicates("project_group_id", keep="first")

    expected = set(projects["project_group_id"].astype(str))
    actual = set(rows["project_group_id"].astype(str))
    absent = sorted(expected - actual)
    unexpected = sorted(actual - expected)
    findings.append(_finding("model_ready_projects_absent_from_assignment_registry", len(absent), absent))
    findings.append(_finding("unexpected_projects_in_assignment_registry", len(unexpected), unexpected))

    targets = pd.to_numeric(rows["resolved_target_tier"], errors="coerce")
    missing_targets = rows.loc[targets.isna(), "project_group_id"].astype(str).tolist()
    invalid_targets = rows.loc[targets.notna() & ~targets.isin(config["valid_tiers"]), "project_group_id"].astype(str).tolist()
    findings.append(_finding("missing_target_labels", len(missing_targets), missing_targets))
    findings.append(_finding("invalid_tiers", len(invalid_targets), invalid_targets))

    enriched = unique_rows.merge(
        projects[["project_group_id", "project_key_primary", "registry_name", "registry_project_id"]],
        on="project_group_id", how="left", validate="one_to_one",
    )
    for left, right in combinations(config["human_splits"], 2):
        left_rows, right_rows = enriched[enriched["split"].eq(left)], enriched[enriched["split"].eq(right)]
        direct = sorted(set(left_rows["project_group_id"].astype(str)) & set(right_rows["project_group_id"].astype(str)))
        findings.append(_finding(f"project_overlap__{left}__{right}", len(direct), direct))
        left_project, left_registry = _canonical_keys(left_rows, matching_policy)
        right_project, right_registry = _canonical_keys(right_rows, matching_policy)
        project_overlap = sorted((left_project or set()) & (right_project or set()))
        registry_overlap = sorted((left_registry or set()) & (right_registry or set()))
        findings.append(_finding(f"project_key_overlap__{left}__{right}", len(project_overlap), project_overlap))
        findings.append(_finding(f"registry_project_id_overlap__{left}__{right}", len(registry_overlap), registry_overlap))

    assigned_ratings = ratings.loc[ratings["match_group_id"].astype(str).isin(actual)].merge(
        unique_rows[["project_group_id", "split"]], left_on="match_group_id", right_on="project_group_id",
        how="left", validate="many_to_one",
    )
    expected_rating_rows = int(ratings["match_group_id"].astype(str).isin(expected).sum())
    absent_rating_count = expected_rating_rows - len(assigned_ratings)
    findings.append(_finding("human_records_absent_from_assignment_registry", absent_rating_count))
    agencies = assigned_ratings["agency"].astype(str).str.casefold()
    unknown = sorted(set(agencies) - set(config["allowed_agencies"]))
    findings.append(_finding("unknown_agencies", len(unknown), unknown))
    cadt = _tag_mask(assigned_ratings, config["source_columns"], config["cadt_patterns"])
    findings.append(_finding("cadt_in_human_splits", int(cadt.sum()), assigned_ratings.loc[cadt, "match_group_id"].astype(str).tolist()))
    holdout = assigned_ratings["split"].isin(["validation", "test"])
    pseudo = _tag_mask(assigned_ratings, config["source_columns"], config["pseudo_patterns"])
    findings.append(_finding("pseudo_labeled_rows_in_validation_or_test", int((holdout & pseudo).sum()), assigned_ratings.loc[holdout & pseudo, "match_group_id"].astype(str).tolist()))

    failed = sum(item["status"] == "fail" for item in findings)
    return {
        "audit_version": config["audit_version"], "split_version": config["split_version"],
        "seed": seed, "status": "fail" if failed else "pass",
        "counts": {
            "assignments": len(rows), "expected_projects": len(expected),
            "assigned_human_rating_records": len(assigned_ratings),
            "split_rows": {name: int(rows["split"].eq(name).sum()) for name in config["human_splits"]},
        },
        "findings": findings,
    }


def audit_repository_splits(repo_root: Path = REPO_ROOT, config_path: Path = DEFAULT_CONFIG) -> dict[str, Any]:
    config = load_audit_config(config_path)
    assignments = pd.read_csv(repo_root / config["assignment_registry"], low_memory=False)
    projects = pd.read_csv(repo_root / config["model_ready_projects"], low_memory=False)
    ratings = pd.read_csv(repo_root / config["human_rating_records"], low_memory=False)
    matching = load_matching_policy(repo_root / config["project_matching_config"])
    reports = [
        audit_seed(assignments, projects, ratings, seed=seed, config=config, matching_policy=matching)
        for seed in config["seeds"]
    ]
    return {
        "audit_version": config["audit_version"], "split_version": config["split_version"],
        "status": "fail" if any(report["status"] == "fail" for report in reports) else "pass",
        "seeds": config["seeds"], "reports": reports, "config": config,
    }


def _markdown(report: dict[str, Any]) -> str:
    lines = [
        f"# Split integrity audit — seed {report['seed']}", "",
        f"Status: **{report['status'].upper()}**", "",
        f"Assignments: {report['counts']['assignments']}; human rating records: {report['counts']['assigned_human_rating_records']}.", "",
        "| Check | Status | Count | Examples |", "|---|---|---:|---|",
    ]
    for item in report["findings"]:
        lines.append(f"| {item['check']} | {item['status']} | {item['count']} | {item['examples']} |")
    return "\n".join(lines) + "\n"


def write_audit_reports(result: dict[str, Any], output_dir: Path) -> list[Path]:
    if output_dir.exists():
        raise FileExistsError(f"Refusing to overwrite split audit directory: {output_dir}")
    output_dir.mkdir(parents=True, exist_ok=False)
    paths: list[Path] = []
    index_rows = []
    for report in result["reports"]:
        seed_dir = output_dir / f"seed_{report['seed']}"
        seed_dir.mkdir()
        json_path, csv_path, md_path = seed_dir / "audit.json", seed_dir / "findings.csv", seed_dir / "audit.md"
        json_path.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8")
        pd.DataFrame(report["findings"]).to_csv(csv_path, index=False, lineterminator="\n")
        md_path.write_text(_markdown(report), encoding="utf-8")
        paths.extend([json_path, csv_path, md_path])
        index_rows.append({"seed": report["seed"], "status": report["status"], "failed_checks": sum(item["status"] == "fail" for item in report["findings"])})
    index = {"audit_version": result["audit_version"], "split_version": result["split_version"], "status": result["status"], "seeds": index_rows}
    index_json, index_csv, index_md = output_dir / "audit_index.json", output_dir / "audit_index.csv", output_dir / "audit_index.md"
    index_json.write_text(json.dumps(index, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    pd.DataFrame(index_rows).to_csv(index_csv, index=False, lineterminator="\n")
    index_md.write_text("# Split audit index\n\n" + "\n".join(f"- Seed {row['seed']}: **{row['status'].upper()}**, failed checks: {row['failed_checks']}" for row in index_rows) + "\n", encoding="utf-8")
    paths.extend([index_json, index_csv, index_md])
    return paths
