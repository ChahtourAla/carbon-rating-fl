"""Fail-fast split overlap/contamination checks and read-only legacy auditing."""

from __future__ import annotations

import json
import re
from itertools import combinations
from pathlib import Path
from typing import Any

import pandas as pd

from project_matching_v2 import canonical_project_id, load_matching_policy, registry_family

REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CONFIG = REPO_ROOT / "configs" / "split_integrity_v1.json"


class SplitIntegrityError(ValueError):
    pass


def load_integrity_config(path: Path = DEFAULT_CONFIG) -> dict[str, Any]:
    try:
        config = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise SplitIntegrityError(f"Cannot read split-integrity configuration {path}: {exc}") from exc
    if config.get("schema_version") != "1.0" or config.get("audit_version") != "split_integrity_v1":
        raise SplitIntegrityError("Split-integrity configuration requires schema 1.0 and audit_version split_integrity_v1")
    names = [item.get("name") for item in config.get("families", [])]
    if not names or len(names) != len(set(names)):
        raise SplitIntegrityError("Configured split-family names must be present and unique")
    return config


def _clean_tokens(series: pd.Series) -> set[str]:
    values = series.dropna().astype(str).str.strip()
    return set(values[(values != "") & (values.str.lower() != "nan")])


SCIENTIFIC_NOTATION_ID = re.compile(r"^[+-]?(?:\d+(?:\.\d*)?|\.\d+)[eE][+-]?\d+$")


def _usable_identifier(value: Any) -> bool:
    text = "" if pd.isna(value) else str(value).strip()
    return bool(text) and not SCIENTIFIC_NOTATION_ID.fullmatch(text)


def _canonical_keys(frame: pd.DataFrame, matching_policy: dict[str, Any]) -> tuple[set[str] | None, set[str] | None]:
    project_keys = None
    registry_keys = None
    if "project_key_primary" in frame:
        usable = frame["project_key_primary"].map(
            lambda value: _usable_identifier(str(value).rsplit("|", 1)[-1])
        )
        project_keys = _clean_tokens(frame.loc[usable, "project_key_primary"].astype(str).str.lower())
    if {"registry_name", "registry_project_id"}.issubset(frame.columns):
        keys = []
        for registry, identifier in zip(frame["registry_name"], frame["registry_project_id"], strict=True):
            if not _usable_identifier(identifier):
                continue
            family = registry_family(registry, matching_policy)
            project_id = canonical_project_id(registry, identifier, matching_policy)
            if family and project_id:
                keys.append(f"{family}|{project_id}")
        registry_keys = set(keys)
    return project_keys, registry_keys


def _contamination_rows(frame: pd.DataFrame, config: dict[str, Any]) -> tuple[int, int]:
    index = frame.index
    cadt = pd.Series(False, index=index)
    pseudo = pd.Series(False, index=index)
    for column in config["cadt_flag_columns"]:
        if column in frame:
            cadt |= pd.to_numeric(frame[column], errors="coerce").fillna(0).ne(0)
    for column in config["source_tag_columns"]:
        if column not in frame:
            continue
        values = frame[column].fillna("").astype(str).str.lower()
        for pattern in config["cadt_patterns"]:
            cadt |= values.str.contains(pattern, regex=False)
        for pattern in config["pseudo_label_patterns"]:
            pseudo |= values.str.contains(pattern, regex=False)
    if "has_human_rating" in frame:
        not_human = pd.to_numeric(frame["has_human_rating"], errors="coerce").fillna(0).eq(0)
        pseudo |= not_human & cadt
    return int(cadt.sum()), int(pseudo.sum())


def audit_split_frames(
    splits: dict[str, pd.DataFrame],
    *,
    config: dict[str, Any],
    matching_policy: dict[str, Any],
    family_name: str,
) -> dict[str, Any]:
    findings: list[dict[str, Any]] = []
    evidence: dict[str, dict[str, set[str] | None]] = {}
    if all("agency_record_id" in frame for frame in splits.values()):
        record_identity_column = "agency_record_id"
    elif all("project_group_id" in frame for frame in splits.values()):
        record_identity_column = "project_group_id"
    else:
        record_identity_column = None
    for split_name, frame in splits.items():
        project_keys, registry_keys = _canonical_keys(frame, matching_policy)
        record_ids = _clean_tokens(frame[record_identity_column]) if record_identity_column else None
        evidence[split_name] = {
            "record_ids": record_ids,
            "project_keys": project_keys,
            "registry_keys": registry_keys,
            "groups": _clean_tokens(frame["project_group_id"]) if "project_group_id" in frame else None,
        }
        if split_name in {"validation", "test"}:
            cadt_count, pseudo_count = _contamination_rows(frame, config)
            findings.extend([
                {"family": family_name, "check": "cadt_in_human_holdout", "split_pair": split_name, "status": "fail" if cadt_count else "pass", "count": cadt_count, "examples": ""},
                {"family": family_name, "check": "pseudo_labeled_in_human_holdout", "split_pair": split_name, "status": "fail" if pseudo_count else "pass", "count": pseudo_count, "examples": ""},
            ])
    check_map = {
        "record_overlap": "record_ids",
        "canonical_project_id_overlap": "project_keys",
        "registry_project_id_overlap": "registry_keys",
        "matched_project_group_overlap": "groups",
    }
    for left, right in combinations((name for name in ("train", "validation", "test") if name in splits), 2):
        for check, evidence_name in check_map.items():
            left_values, right_values = evidence[left][evidence_name], evidence[right][evidence_name]
            if left_values is None or right_values is None:
                findings.append({"family": family_name, "check": check, "split_pair": f"{left}/{right}", "status": "not_checkable", "count": None, "examples": "required_identifier_column_missing"})
                continue
            overlap = sorted(left_values & right_values)
            findings.append({"family": family_name, "check": check, "split_pair": f"{left}/{right}", "status": "fail" if overlap else "pass", "count": len(overlap), "examples": ";".join(overlap[:10])})
    statuses = {item["status"] for item in findings}
    overall = "fail" if "fail" in statuses else ("not_fully_checkable" if "not_checkable" in statuses else "pass")
    return {"family": family_name, "overall_status": overall, "split_rows": {name: len(frame) for name, frame in splits.items()}, "findings": findings}


def assert_split_integrity(splits: dict[str, pd.DataFrame], *, config: dict[str, Any] | None = None, matching_policy: dict[str, Any] | None = None, family_name: str = "new_pipeline_output") -> dict[str, Any]:
    config = config or load_integrity_config()
    matching_policy = matching_policy or load_matching_policy(REPO_ROOT / config["project_matching_config"])
    report = audit_split_frames(splits, config=config, matching_policy=matching_policy, family_name=family_name)
    problems = [item for item in report["findings"] if item["status"] in {"fail", "not_checkable"}]
    if problems:
        summary = "; ".join(f"{item['check']}[{item['split_pair']}]={item['status']}:{item['count']}" for item in problems)
        raise SplitIntegrityError(f"Split integrity validation failed for {family_name}: {summary}")
    return report


def audit_configured_families(repo_root: Path = REPO_ROOT, config_path: Path = DEFAULT_CONFIG) -> dict[str, Any]:
    config = load_integrity_config(config_path)
    matching_policy = load_matching_policy(repo_root / config["project_matching_config"])
    reports = []
    for family in config["families"]:
        frames = {}
        missing = []
        for split_name, relative_path in family["splits"].items():
            path = repo_root / relative_path
            if path.is_file():
                frames[split_name] = pd.read_csv(path, low_memory=False)
            else:
                missing.append(relative_path)
        if missing:
            reports.append({"family": family["name"], "scope": family["scope"], "overall_status": "missing_files", "split_rows": {}, "missing_files": missing, "findings": []})
            continue
        report = audit_split_frames(frames, config=config, matching_policy=matching_policy, family_name=family["name"])
        report["scope"] = family["scope"]
        report["missing_files"] = []
        reports.append(report)
    flat = [finding for report in reports for finding in report["findings"]]
    return {"audit_version": config["audit_version"], "mode": "read_only_legacy_audit", "families": reports, "findings": flat, "summary": {"families_audited": len(reports), "passed": sum(item["overall_status"] == "pass" for item in reports), "failed": sum(item["overall_status"] == "fail" for item in reports), "not_fully_checkable": sum(item["overall_status"] == "not_fully_checkable" for item in reports), "missing_files": sum(item["overall_status"] == "missing_files" for item in reports)}, "excluded_locations": config["excluded_locations"]}


def render_markdown(report: dict[str, Any]) -> str:
    summary = report["summary"]
    lines = ["# Legacy split integrity audit", "", "This is a read-only audit. Historical files were not modified.", "", f"Families audited: {summary['families_audited']}; passed: {summary['passed']}; failed: {summary['failed']}; not fully checkable: {summary['not_fully_checkable']}; missing: {summary['missing_files']}.", "", "| Family | Scope | Status | Split rows |", "|---|---|---|---|"]
    for family in report["families"]:
        lines.append(f"| {family['family']} | {family['scope']} | {family['overall_status']} | {json.dumps(family['split_rows'], sort_keys=True)} |")
    lines.extend(["", "## Failures and evidence gaps", "", "| Family | Check | Split(s) | Status | Count | Examples/reason |", "|---|---|---|---|---:|---|"])
    for item in report["findings"]:
        if item["status"] in {"fail", "not_checkable"}:
            lines.append(f"| {item['family']} | {item['check']} | {item['split_pair']} | {item['status']} | {item['count'] if item['count'] is not None else ''} | {item['examples']} |")
    return "\n".join(lines) + "\n"


def write_audit_report(report: dict[str, Any], output_dir: Path) -> dict[str, Path]:
    if output_dir.exists():
        raise FileExistsError(f"Refusing to overwrite split-integrity report directory: {output_dir}")
    output_dir.mkdir(parents=True, exist_ok=False)
    paths = {"json": output_dir / "split_integrity_report.json", "csv": output_dir / "split_integrity_findings.csv", "markdown": output_dir / "split_integrity_report.md"}
    paths["json"].write_text(json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    pd.DataFrame(report["findings"]).to_csv(paths["csv"], index=False, lineterminator="\n")
    paths["markdown"].write_text(render_markdown(report), encoding="utf-8", newline="\n")
    return paths
