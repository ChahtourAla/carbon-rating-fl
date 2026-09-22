"""Read-only audit of the current human project matching and consolidation logic."""

from __future__ import annotations

import csv
import hashlib
import json
from collections import Counter, defaultdict
from itertools import combinations
from pathlib import Path
from typing import Any

import pandas as pd

from cadt_pipeline_utils import MISSING_TOKEN, canonical_registry_family, canonical_registry_project_key, normalize_registry_project_id
from step2_merge_human_sources_v1 import build_match_groups, enrich_step1_frame

REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CONFIG = REPO_ROOT / "configs" / "project_matching_audit_v1.json"


class MatchingAuditError(ValueError):
    pass


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def load_audit_config(path: Path = DEFAULT_CONFIG) -> dict[str, Any]:
    try:
        config = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise MatchingAuditError(f"Cannot read matching-audit configuration {path}: {exc}") from exc
    if config.get("schema_version") != "1.0" or config.get("behavior") != "mirror_current_matching_without_changes":
        raise MatchingAuditError("Matching audit must use schema 1.0 and mirror current behavior")
    if set(config.get("inputs", {})) != {"calyx", "bezero", "sylvera"}:
        raise MatchingAuditError("Matching audit inputs must define Calyx, BeZero, and Sylvera")
    return config


def _buckets(values: pd.Series) -> dict[str, list[int]]:
    result: dict[str, list[int]] = defaultdict(list)
    for index, value in values.items():
        token = str(value).strip()
        if token and token.lower() != "nan":
            result[token].append(int(index))
    return dict(result)


def _pair(left: int, right: int) -> tuple[int, int]:
    return (left, right) if left < right else (right, left)


def build_matching_audit(repo_root: Path = REPO_ROOT, config_path: Path = DEFAULT_CONFIG) -> dict[str, Any]:
    config = load_audit_config(config_path)
    input_paths = {agency: repo_root / relative for agency, relative in config["inputs"].items()}
    for path in input_paths.values():
        if not path.is_file():
            raise FileNotFoundError(f"Missing matching input: {path}")
    prepared = [
        enrich_step1_frame(pd.read_csv(input_paths[agency], low_memory=False), input_paths[agency].name)
        for agency in ("calyx", "bezero", "sylvera")
    ]
    merged = pd.concat(prepared, ignore_index=True)
    merged["canonical_project_key"] = [canonical_registry_project_key(registry, identifier) for registry, identifier in zip(merged["registry_name"], merged["registry_project_id"], strict=True)]
    merged["registry_family"] = merged["registry_name"].map(canonical_registry_family)
    merged["normalized_project_id"] = [normalize_registry_project_id(registry, identifier) for registry, identifier in zip(merged["registry_name"], merged["registry_project_id"], strict=True)]

    exact = _buckets(merged["project_key"])
    canonical = _buckets(merged["canonical_project_key"])
    name_country_all = _buckets(merged["project_name_country_key"])
    name_country_selected = {key: indices for key, indices in name_country_all.items() if 2 <= len(indices) <= 3 and merged.loc[indices, "agency"].nunique() >= 2}

    evidence: dict[tuple[int, int], set[str]] = defaultdict(set)
    edge_rows: list[dict[str, Any]] = []
    for method, buckets in (("exact_project_key", exact), ("canonical_registry_project_id", canonical), ("name_country_fallback", name_country_selected)):
        for key, indices in sorted(buckets.items()):
            if len(indices) < 2:
                continue
            for left, right in combinations(indices, 2):
                pair = _pair(left, right)
                evidence[pair].add(method)
                left_row, right_row = merged.loc[left], merged.loc[right]
                conflict = method == "name_country_fallback" and bool(left_row["canonical_project_key"]) and bool(right_row["canonical_project_key"]) and left_row["canonical_project_key"] != right_row["canonical_project_key"]
                edge_rows.append({"method": method, "match_key": key, "left_row": left, "right_row": right, "left_agency": left_row["agency"], "right_agency": right_row["agency"], "left_project_key": left_row["project_key"], "right_project_key": right_row["project_key"], "left_project_name": left_row["project_name"], "right_project_name": right_row["project_name"], "left_canonical_key": left_row["canonical_project_key"], "right_canonical_key": right_row["canonical_project_key"], "possible_false_match": conflict})

    current_groups = [tuple(sorted(indices)) for indices in build_match_groups(merged).values()]
    current_groups.sort(key=lambda values: values[0])
    row_to_group = {row: number for number, indices in enumerate(current_groups, 1) for row in indices}
    group_rows: list[dict[str, Any]] = []
    issue_rows: list[dict[str, Any]] = []
    transitive_count = 0
    for number, indices in enumerate(current_groups, 1):
        group_id = f"audit_group_{number:05d}"
        subset = merged.loc[list(indices)]
        direct_pairs = {pair for pair in combinations(indices, 2) if _pair(*pair) in evidence}
        all_pairs = set(combinations(indices, 2))
        transitive = len(indices) > 2 and direct_pairs != all_pairs
        if transitive:
            transitive_count += 1
            issue_rows.append({"issue_type": "transitive_component", "group_id": group_id, "match_key": "", "rows": ";".join(map(str, indices)), "agencies": ";".join(sorted(subset["agency"].unique())), "details": f"{len(all_pairs) - len(direct_pairs)} row pairs have no direct matching evidence.", "possible_false_match": True})
        family_ids: dict[str, set[str]] = defaultdict(set)
        for row in subset.itertuples():
            if row.registry_family != MISSING_TOKEN and row.normalized_project_id:
                family_ids[row.registry_family].add(row.normalized_project_id)
        conflicting_families = {family: sorted(ids) for family, ids in family_ids.items() if len(ids) > 1}
        if conflicting_families:
            issue_rows.append({"issue_type": "multiple_ids_same_registry_family", "group_id": group_id, "match_key": "", "rows": ";".join(map(str, indices)), "agencies": ";".join(sorted(subset["agency"].unique())), "details": json.dumps(conflicting_families, sort_keys=True), "possible_false_match": True})
        methods = sorted({method for pair in combinations(indices, 2) for method in evidence.get(_pair(*pair), set())})
        group_rows.append({"group_id": group_id, "group_size": len(indices), "agencies": ";".join(sorted(subset["agency"].unique())), "agency_count": subset["agency"].nunique(), "row_indices": ";".join(map(str, indices)), "match_methods": ";".join(methods), "transitive": transitive, "project_keys": ";".join(sorted(set(filter(None, subset["project_key"].astype(str))))), "canonical_keys": ";".join(sorted(set(filter(None, subset["canonical_project_key"].astype(str))))), "normalized_names": ";".join(sorted(set(subset["project_name_norm"].astype(str)))), "countries": ";".join(sorted(set(subset["country_short"].astype(str))))})

    for edge in edge_rows:
        if edge["possible_false_match"]:
            group_id = f"audit_group_{row_to_group[edge['left_row']]:05d}"
            issue_rows.append({"issue_type": "name_country_conflicting_canonical_ids", "group_id": group_id, "match_key": edge["match_key"], "rows": f"{edge['left_row']};{edge['right_row']}", "agencies": ";".join(sorted({edge["left_agency"], edge["right_agency"]})), "details": f"{edge['left_canonical_key']} != {edge['right_canonical_key']}", "possible_false_match": True})
    for key, indices in sorted(name_country_all.items()):
        if len(indices) > 3 and merged.loc[indices, "agency"].nunique() >= 2:
            issue_rows.append({"issue_type": "large_name_country_bucket_not_matched", "group_id": "", "match_key": key, "rows": ";".join(map(str, indices)), "agencies": ";".join(sorted(merged.loc[indices, "agency"].unique())), "details": f"{len(indices)} rows exceed the current fallback maximum of 3.", "possible_false_match": False})

    missing_rows = []
    for index, row in merged.iterrows():
        missing_registry = not str(row["registry_name"]).strip() or str(row["registry_name"]).strip().lower() == MISSING_TOKEN
        missing_id = not str(row["registry_project_id"]).strip() or str(row["registry_project_id"]).strip().lower() == "nan"
        if missing_registry or missing_id:
            missing_rows.append({"row_index": int(index), "agency": row["agency"], "project_name": row["project_name"], "registry_name": row["registry_name"], "registry_project_id": row["registry_project_id"], "missing_registry": missing_registry, "missing_project_id": missing_id, "project_key": row["project_key"], "name_country_key": row["project_name_country_key"]})

    edge_rows.sort(key=lambda row: (row["method"], row["match_key"], row["left_row"], row["right_row"]))
    issue_rows.sort(key=lambda row: (row["issue_type"], row["group_id"], row["match_key"], row["rows"]))
    method_counts = Counter(row["method"] for row in edge_rows)
    size_counts = Counter(row["group_size"] for row in group_rows)
    agency_combinations = Counter(row["agencies"] for row in group_rows)
    return {
        "report_schema_version": "1.0",
        "audit_version": config["audit_version"],
        "behavior": config["behavior"],
        "configuration": config_path.resolve().relative_to(repo_root.resolve()).as_posix(),
        "configuration_sha256": _sha256(config_path),
        "input_files": {agency: {"relative_path": path.resolve().relative_to(repo_root.resolve()).as_posix(), "sha256": _sha256(path)} for agency, path in input_paths.items()},
        "summary": {"input_rows": len(merged), "final_groups": len(group_rows), "multi_row_groups": sum(row["group_size"] > 1 for row in group_rows), "exact_id_match_pairs": method_counts["exact_project_key"], "canonical_id_match_pairs": method_counts["canonical_registry_project_id"], "name_country_match_pairs": method_counts["name_country_fallback"], "transitive_groups": transitive_count, "missing_identifier_rows": len(missing_rows), "review_issue_count": len(issue_rows), "possible_false_match_flags": sum(bool(row["possible_false_match"]) for row in issue_rows)},
        "group_size_distribution": {str(size): count for size, count in sorted(size_counts.items())},
        "agency_group_distribution": dict(sorted(agency_combinations.items())),
        "edges": edge_rows,
        "groups": group_rows,
        "issues": issue_rows,
        "missing_identifiers": missing_rows,
        "recommendation": {"status": "recommendation_only_not_implemented", "policy": ["Use versioned registry aliases and canonical IDs as primary automatic evidence.", "Treat name-country similarity as a candidate requiring corroborating metadata or manual review, not automatic union.", "Do not allow weak fallback edges to create unchecked transitive merges.", "Flag multiple IDs within one registry family and multiple records from one agency before consolidation.", "Persist pair-level evidence and an adjudication status for every accepted cross-agency match."]},
    }


def _write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    fieldnames = list(rows[0]) if rows else []
    with path.open("x", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames, lineterminator="\n")
        if fieldnames:
            writer.writeheader()
            writer.writerows(rows)


def render_markdown(report: dict[str, Any]) -> str:
    summary = report["summary"]
    lines = ["# Project matching audit", "", "This report mirrors the current matcher; it does not change or approve any match.", "", "## Summary", "", "| Metric | Count |", "|---|---:|"]
    for key, value in summary.items():
        lines.append(f"| {key.replace('_', ' ')} | {value} |")
    lines.extend(["", "## Group sizes", "", "| Group size | Groups |", "|---:|---:|"])
    for size, count in report["group_size_distribution"].items():
        lines.append(f"| {size} | {count} |")
    lines.extend(["", "## Review examples", "", "| Issue | Group | Agencies | Match key/details |", "|---|---|---|---|"])
    for issue in report["issues"][:25]:
        detail = (issue["match_key"] + " " + issue["details"]).strip().replace("|", "\\|")
        lines.append(f"| {issue['issue_type']} | {issue['group_id'] or '-'} | {issue['agencies']} | {detail} |")
    lines.extend(["", "## Recommended safer policy (not implemented)", ""])
    lines.extend(f"- {item}" for item in report["recommendation"]["policy"])
    return "\n".join(lines) + "\n"


def write_matching_audit(report: dict[str, Any], output_dir: Path) -> dict[str, Path]:
    if output_dir.exists():
        raise FileExistsError(f"Refusing to overwrite matching-audit directory: {output_dir}")
    output_dir.mkdir(parents=True, exist_ok=False)
    paths = {"json": output_dir / "project_matching_audit.json", "markdown": output_dir / "project_matching_audit.md", "edges": output_dir / "match_edges.csv", "groups": output_dir / "match_groups.csv", "issues": output_dir / "match_review_issues.csv", "missing": output_dir / "missing_identifiers.csv"}
    paths["json"].write_text(json.dumps(report, indent=2, sort_keys=True, ensure_ascii=False) + "\n", encoding="utf-8")
    paths["markdown"].write_text(render_markdown(report), encoding="utf-8", newline="\n")
    _write_csv(paths["edges"], report["edges"])
    _write_csv(paths["groups"], report["groups"])
    _write_csv(paths["issues"], report["issues"])
    _write_csv(paths["missing"], report["missing_identifiers"])
    return paths
