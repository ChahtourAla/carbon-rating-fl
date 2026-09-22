"""Deterministic, evidence-preserving project matching policy v2."""

from __future__ import annotations

import csv
import json
import re
from collections import defaultdict
from itertools import combinations
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from cadt_pipeline_utils import MISSING_TOKEN, clean_joined_text, dedupe_preserve_order, json_or_scalar_tokens, normalize_ascii, normalize_text
from step2_merge_human_sources_v1 import compute_weighted_outcome, enrich_step1_frame, first_nonempty, merge_text_values, pick_primary_row

REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_POLICY = REPO_ROOT / "configs" / "project_matching_v2.json"


class MatchingPolicyError(ValueError):
    pass


class UnionFind:
    def __init__(self, size: int) -> None:
        self.parent = list(range(size))

    def find(self, item: int) -> int:
        while self.parent[item] != item:
            self.parent[item] = self.parent[self.parent[item]]
            item = self.parent[item]
        return item

    def union(self, left: int, right: int) -> None:
        left_root, right_root = self.find(left), self.find(right)
        if left_root != right_root:
            self.parent[right_root] = left_root


def load_matching_policy(path: Path = DEFAULT_POLICY) -> dict[str, Any]:
    try:
        policy = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise MatchingPolicyError(f"Cannot read matching policy {path}: {exc}") from exc
    if policy.get("schema_version") != "1.0" or policy.get("policy_version") != "project_matching_v2":
        raise MatchingPolicyError("Matching policy requires schema 1.0 and policy_version project_matching_v2")
    expected = ["exact_normalized_registry_and_project_id", "approved_registry_alias_and_normalized_project_id", "constrained_name_country_fallback", "manual_review"]
    if policy.get("priorities") != expected:
        raise MatchingPolicyError("Matching priorities are incomplete or out of order")
    aliases: list[str] = []
    for values in policy.get("registry_alias_families", {}).values():
        aliases.extend(values)
    if len(aliases) != len(set(aliases)):
        raise MatchingPolicyError("Registry aliases must belong to only one approved family")
    return policy


def normalize_exact_project_id(value: object) -> str:
    text = normalize_ascii(value).strip()
    if not text:
        return ""
    if text.startswith("[") and text.endswith("]"):
        tokens = json_or_scalar_tokens(text)
        text = tokens[0] if tokens else ""
    text = re.sub(r"\.0$", "", text)
    text = re.sub(r"\s+", "", text).upper().strip("-_ ")
    return text


def registry_family(value: object, policy: dict[str, Any]) -> str:
    registry = normalize_text(value)
    if not registry:
        return ""
    for family, aliases in policy["registry_alias_families"].items():
        if registry in aliases:
            return family
    return registry


def canonical_project_id(registry: object, identifier: object, policy: dict[str, Any]) -> str:
    family = registry_family(registry, policy)
    value = normalize_exact_project_id(identifier)
    for prefix in policy.get("project_id_prefixes_removed_after_alias_resolution", {}).get(family, []):
        value = re.sub(rf"^{re.escape(prefix)}", "", value)
    return value.strip("-_ ")


def _invalid_identifier(value: str, policy: dict[str, Any]) -> bool:
    return bool(value) and any(re.fullmatch(pattern, value, flags=re.IGNORECASE) for pattern in policy["invalid_project_id_patterns"])


def prepare_matching_columns(frame: pd.DataFrame, policy: dict[str, Any]) -> pd.DataFrame:
    required = {"agency", "registry_name", "registry_project_id", "project_name_norm", "country_short"}
    missing = required - set(frame.columns)
    if missing:
        raise MatchingPolicyError(f"Matching input lacks columns: {sorted(missing)}")
    rows = frame.reset_index(drop=True).copy()
    rows["registry_exact_norm"] = rows["registry_name"].map(normalize_text)
    rows["project_id_exact_norm"] = rows["registry_project_id"].map(normalize_exact_project_id)
    rows["invalid_project_id"] = rows["project_id_exact_norm"].apply(lambda value: _invalid_identifier(value, policy))
    rows["exact_match_key"] = np.where((rows["registry_exact_norm"] != "") & (rows["project_id_exact_norm"] != "") & ~rows["invalid_project_id"], rows["registry_exact_norm"] + "|" + rows["project_id_exact_norm"], "")
    rows["registry_family_v2"] = rows["registry_name"].apply(lambda value: registry_family(value, policy))
    rows["project_id_canonical_v2"] = [canonical_project_id(registry, identifier, policy) for registry, identifier in zip(rows["registry_name"], rows["registry_project_id"], strict=True)]
    rows["canonical_match_key_v2"] = np.where((rows["registry_family_v2"] != "") & (rows["project_id_canonical_v2"] != "") & ~rows["invalid_project_id"], rows["registry_family_v2"] + "|" + rows["project_id_canonical_v2"], "")
    rows["name_country_match_key_v2"] = np.where((rows["project_name_norm"] != MISSING_TOKEN) & (rows["project_name_norm"] != "") & (rows["country_short"] != MISSING_TOKEN) & (rows["country_short"] != ""), rows["project_name_norm"] + "||" + rows["country_short"], "")
    return rows


def _buckets(series: pd.Series) -> dict[str, list[int]]:
    buckets: dict[str, list[int]] = defaultdict(list)
    for index, value in series.items():
        if str(value).strip():
            buckets[str(value)].append(int(index))
    return dict(buckets)


def match_projects(frame: pd.DataFrame, policy: dict[str, Any]) -> tuple[pd.DataFrame, list[dict[str, Any]], list[dict[str, Any]]]:
    rows = prepare_matching_columns(frame, policy)
    union = UnionFind(len(rows))
    evidence: list[dict[str, Any]] = []
    reviews: list[dict[str, Any]] = []
    pair_method: dict[tuple[int, int], str] = {}

    def add_strong(method: str, field: str) -> None:
        for key, indices in sorted(_buckets(rows[field]).items()):
            if len(indices) < 2:
                continue
            for left, right in combinations(indices, 2):
                pair = (left, right)
                if pair not in pair_method:
                    pair_method[pair] = method
                    evidence.append({"left_row": left, "right_row": right, "match_method": method, "fields_compared": "registry_name;registry_project_id", "normalized_key": key, "left_original_key": f"{rows.at[left, 'registry_name']}|{rows.at[left, 'registry_project_id']}", "right_original_key": f"{rows.at[right, 'registry_name']}|{rows.at[right, 'registry_project_id']}", "confidence": policy["confidence"]["exact" if method == "exact_normalized_registry_and_project_id" else "approved_alias"], "status": "auto_matched", "ambiguity_reason": ""})
                union.union(left, right)

    add_strong("exact_normalized_registry_and_project_id", "exact_match_key")
    add_strong("approved_registry_alias_and_normalized_project_id", "canonical_match_key_v2")
    strong_sizes = defaultdict(int)
    for index in rows.index:
        strong_sizes[union.find(int(index))] += 1

    fallback = policy["name_country_fallback"]
    for key, indices in sorted(_buckets(rows["name_country_match_key_v2"]).items()):
        if len(indices) < 2 or rows.loc[indices, "agency"].nunique() < 2:
            continue
        strong_roots = {union.find(index) for index in indices}
        if len(strong_roots) == 1 and strong_sizes[next(iter(strong_roots))] == len(indices):
            continue
        reasons: list[str] = []
        if not fallback["minimum_rows"] <= len(indices) <= fallback["maximum_rows"]:
            reasons.append("name_country_bucket_size_outside_allowed_range")
        if fallback["require_distinct_agencies"] and rows.loc[indices, "agency"].nunique() != len(indices):
            reasons.append("duplicate_agency_in_name_country_bucket")
        canonical = {value for value in rows.loc[indices, "canonical_match_key_v2"] if value}
        if not fallback["allow_conflicting_nonblank_canonical_ids"] and len(canonical) > 1:
            reasons.append("conflicting_nonblank_canonical_ids")
        missing_identifier = rows.loc[indices, "canonical_match_key_v2"].eq("") & ~rows.loc[indices, "invalid_project_id"]
        if fallback["require_at_least_one_missing_identifier"] and not missing_identifier.any():
            reasons.append("no_missing_identifier_to_justify_fallback")
        if rows.loc[indices, "invalid_project_id"].any():
            reasons.append("invalid_project_id_requires_review")
        if not fallback["allow_rows_already_in_multirow_strong_component"] and any(strong_sizes[union.find(index)] > 1 for index in indices):
            reasons.append("fallback_would_extend_strong_id_component")
        if reasons:
            reviews.append({"review_id": "", "candidate_method": "constrained_name_country_fallback", "match_key": key, "row_indices": ";".join(map(str, indices)), "agencies": ";".join(sorted(rows.loc[indices, "agency"].unique())), "original_keys": ";".join(f"{rows.at[index, 'registry_name']}|{rows.at[index, 'registry_project_id']}" for index in indices), "status": "manual_review", "confidence": policy["confidence"]["manual_review"], "ambiguity_reason": ";".join(sorted(set(reasons)))})
            continue
        for left, right in combinations(indices, 2):
            evidence.append({"left_row": left, "right_row": right, "match_method": "constrained_name_country_fallback", "fields_compared": "project_name_norm;country_short", "normalized_key": key, "left_original_key": f"{rows.at[left, 'project_name']}|{rows.at[left, 'country_short']}", "right_original_key": f"{rows.at[right, 'project_name']}|{rows.at[right, 'country_short']}", "confidence": policy["confidence"]["name_country_fallback"], "status": "auto_matched", "ambiguity_reason": ""})
            union.union(left, right)

    final_sizes = defaultdict(int)
    for index in rows.index:
        final_sizes[union.find(int(index))] += 1
    reviewed_rows = {int(token) for review in reviews for token in review["row_indices"].split(";") if token}
    for index, row in rows.iterrows():
        missing_identifier = not row["canonical_match_key_v2"]
        if (missing_identifier or row["invalid_project_id"]) and index not in reviewed_rows and final_sizes[union.find(index)] == 1:
            reason = "invalid_project_id_requires_review" if row["invalid_project_id"] else "missing_identifier_no_safe_match"
            reviews.append({"review_id": "", "candidate_method": "identifier_validation", "match_key": row["name_country_match_key_v2"], "row_indices": str(index), "agencies": row["agency"], "original_keys": f"{row['registry_name']}|{row['registry_project_id']}", "status": "manual_review", "confidence": policy["confidence"]["manual_review"], "ambiguity_reason": reason})

    groups: dict[int, list[int]] = defaultdict(list)
    for index in rows.index:
        groups[union.find(int(index))].append(int(index))
    ordered = sorted((sorted(indices) for indices in groups.values()), key=lambda indices: indices[0])
    row_group = {row: f"pmv2::{number:05d}" for number, indices in enumerate(ordered, 1) for row in indices}
    rows["match_group_id"] = [row_group[index] for index in rows.index]
    evidence.sort(key=lambda item: (item["left_row"], item["right_row"], item["match_method"]))
    for number, review in enumerate(sorted(reviews, key=lambda item: (item["candidate_method"], item["match_key"], item["row_indices"])), 1):
        review["review_id"] = f"review::{number:05d}"
    reviews.sort(key=lambda item: item["review_id"])
    return rows, evidence, reviews


def consolidate_matched_rows(rows: pd.DataFrame, evidence: list[dict[str, Any]], reviews: list[dict[str, Any]], policy: dict[str, Any]) -> tuple[pd.DataFrame, pd.DataFrame]:
    evidence_by_group: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for item in evidence:
        evidence_by_group[rows.at[item["left_row"], "match_group_id"]].append(item)
    review_rows = {int(token) for review in reviews for token in review["row_indices"].split(";") if token}
    project_rows: list[dict[str, Any]] = []
    evidence_rows: list[dict[str, Any]] = []
    for group_id, group in rows.groupby("match_group_id", sort=True):
        primary = pick_primary_row(group)
        agencies = sorted(set(group["agency"].astype(str)))
        items = evidence_by_group.get(group_id, [])
        methods = sorted(set(item["match_method"] for item in items))
        confidence = "not_applicable" if len(group) == 1 else ("medium" if "constrained_name_country_fallback" in methods else "high")
        status = "manual_review_unmerged" if len(group) == 1 and int(group.index[0]) in review_rows else ("singleton" if len(group) == 1 else "auto_matched")
        weighted_score, resolution, final_tier = compute_weighted_outcome(group)
        source_keys = dedupe_preserve_order([str(value).strip() for value in group["project_key"] if str(value).strip() and str(value).lower() != "nan"])
        project_rows.append({"project_group_id": group_id, "project_key_primary": str(primary["project_key"]), "project_name": first_nonempty(group, "project_name"), "project_name_norm": first_nonempty(group, "project_name_norm"), "registry_name": str(primary["registry_name"]), "registry_project_id": str(primary["registry_project_id"]), "country": str(primary["country_short"]), "project_type": first_nonempty(group, "project_type"), "project_subtype": first_nonempty(group, "project_subtype"), "status": first_nonempty(group, "status"), "start_date_like": first_nonempty(group, "start_date_like"), "methodology": merge_text_values(group, "methodology"), "proponent": merge_text_values(group, "proponent"), "credits_amount_hint": pd.to_numeric(group["credits_amount_hint"], errors="coerce").max(), "source_tier_raw": merge_text_values(group, "source_tier_raw"), "num_source_project_keys": len(source_keys), "source_project_keys": ";".join(source_keys), "num_agencies": len(agencies), "num_ratings": len(group), "final_source_agencies": ";".join(agencies), "source_tier_breakdown": ";".join(f"{row.agency}:{int(row.target_tier_num)}" for row in group.itertuples()), "weighted_score": weighted_score, "final_resolution": resolution, "final_tier": final_tier, "match_policy_version": policy["policy_version"], "match_method": ";".join(methods) if methods else "none", "match_fields_compared": ";".join(sorted(set(item["fields_compared"] for item in items))) if items else "none", "match_original_keys": json.dumps(sorted(set([item["left_original_key"] for item in items] + [item["right_original_key"] for item in items]))), "match_confidence": confidence, "match_status": status, "ambiguity_reason": next((review["ambiguity_reason"] for review in reviews if int(group.index[0]) in {int(token) for token in review["row_indices"].split(";")}), "") if len(group) == 1 else ""})
        evidence_rows.append({"project_group_id": group_id, "group_size": len(group), "agencies": ";".join(agencies), "match_method": ";".join(methods) if methods else "none", "fields_compared": ";".join(sorted(set(item["fields_compared"] for item in items))) if items else "none", "original_keys": json.dumps(sorted(set([item["left_original_key"] for item in items] + [item["right_original_key"] for item in items]))), "confidence": confidence, "status": status, "ambiguity_reason": project_rows[-1]["ambiguity_reason"]})
    return pd.DataFrame(project_rows), pd.DataFrame(evidence_rows)


def run_matching_policy(repo_root: Path = REPO_ROOT, policy_path: Path = DEFAULT_POLICY) -> dict[str, Any]:
    policy = load_matching_policy(policy_path)
    frames = []
    for agency in ("calyx", "bezero", "sylvera"):
        path = repo_root / policy["inputs"][agency]
        if not path.is_file():
            raise FileNotFoundError(f"Missing Step 1 input: {path}")
        frames.append(enrich_step1_frame(pd.read_csv(path, low_memory=False), path.name))
    merged = pd.concat(frames, ignore_index=True)
    matched, pair_evidence, reviews = match_projects(merged, policy)
    projects, group_evidence = consolidate_matched_rows(matched, pair_evidence, reviews, policy)
    return {"policy": policy, "matched_rows": matched, "pair_evidence": pair_evidence, "review_rows": reviews, "projects": projects, "group_evidence": group_evidence, "summary": {"input_rows": len(matched), "consolidated_groups": len(projects), "auto_matched_groups": int((projects["match_status"] == "auto_matched").sum()), "singleton_groups": int((projects["match_status"] == "singleton").sum()), "manual_review_unmerged_rows": int((projects["match_status"] == "manual_review_unmerged").sum()), "manual_review_candidates": len(reviews)}}


def _write_dict_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    fields = list(rows[0]) if rows else []
    with path.open("x", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields, lineterminator="\n")
        if fields:
            writer.writeheader(); writer.writerows(rows)


def write_matching_outputs(result: dict[str, Any], output_dir: Path) -> dict[str, Path]:
    if output_dir.exists():
        raise FileExistsError(f"Refusing to overwrite project-matching output directory: {output_dir}")
    output_dir.mkdir(parents=True, exist_ok=False)
    paths = {"matched_rows": output_dir / "matched_rating_rows.csv", "projects": output_dir / "consolidated_projects.csv", "group_evidence": output_dir / "group_match_evidence.csv", "pair_evidence": output_dir / "pair_match_evidence.csv", "manual_review": output_dir / "manual_review.csv", "summary": output_dir / "matching_summary.json"}
    result["matched_rows"].to_csv(paths["matched_rows"], index=False, lineterminator="\n")
    result["projects"].to_csv(paths["projects"], index=False, lineterminator="\n")
    result["group_evidence"].to_csv(paths["group_evidence"], index=False, lineterminator="\n")
    _write_dict_csv(paths["pair_evidence"], result["pair_evidence"])
    _write_dict_csv(paths["manual_review"], result["review_rows"])
    paths["summary"].write_text(json.dumps({"policy_version": result["policy"]["policy_version"], **result["summary"]}, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return paths
