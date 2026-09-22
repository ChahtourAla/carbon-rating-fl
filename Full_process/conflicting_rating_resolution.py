"""Compare explicit duplicate/conflicting-rating resolution policies."""

from __future__ import annotations

import csv
import json
from collections import Counter
from pathlib import Path
from typing import Any

import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CONFIG = REPO_ROOT / "configs" / "conflicting_rating_resolution_v1.json"
POLICY_NAMES = ["keep_agency_records_separate", "majority_vote", "unweighted_average", "existing_weighted_rule", "conservative_worst_tier", "mark_disagreement_and_exclude"]


class ResolutionPolicyError(ValueError):
    pass


def load_resolution_config(path: Path = DEFAULT_CONFIG) -> dict[str, Any]:
    try:
        config = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise ResolutionPolicyError(f"Cannot read rating-resolution configuration {path}: {exc}") from exc
    if config.get("schema_version") != "1.0":
        raise ResolutionPolicyError("Resolution configuration must use schema 1.0")
    primary = config.get("primary_policy")
    if primary is not None:
        if primary not in POLICY_NAMES or config.get("selection_status") != "approved":
            raise ResolutionPolicyError("A selected primary policy must be supported and explicitly approved")
        decision = config.get("decision_record", {})
        if decision.get("selected_policy") != primary:
            raise ResolutionPolicyError("The decision record must match the approved primary policy")
    if list(config.get("policies", {})) != POLICY_NAMES:
        raise ResolutionPolicyError("Resolution policies are incomplete or out of order")
    weights = config["policies"]["existing_weighted_rule"].get("agency_weights", {})
    if set(weights) != {"calyx", "bezero", "sylvera"} or any(not isinstance(value, (int, float)) or value <= 0 for value in weights.values()):
        raise ResolutionPolicyError("Historical agency weights must be positive and complete")
    if config["policies"]["existing_weighted_rule"].get("scientific_justification_status") != "not_found":
        raise ResolutionPolicyError("Unjustified historical weights must not be presented as validated")
    return config


def _validated_records(records: pd.DataFrame, config: dict[str, Any]) -> tuple[list[int], list[str]]:
    required = {"agency", "target_tier_num"}
    if missing := required - set(records.columns):
        raise ResolutionPolicyError(f"Rating records lack columns: {sorted(missing)}")
    tiers = pd.to_numeric(records["target_tier_num"], errors="coerce")
    if tiers.isna().any() or not set(tiers.astype(int)).issubset(set(config["common_tiers"])):
        raise ResolutionPolicyError("Ratings must be integer tiers 1, 2, or 3")
    agencies = records["agency"].astype(str).str.lower().tolist()
    return tiers.astype(int).tolist(), agencies


def resolve_rating_group(records: pd.DataFrame, policy_name: str, config: dict[str, Any]) -> dict[str, Any]:
    if policy_name not in config["policies"]:
        raise ResolutionPolicyError(f"Unknown policy: {policy_name}")
    tiers, agencies = _validated_records(records, config)
    disagreement = len(set(tiers)) > 1
    result: dict[str, Any] = {"policy": policy_name, "resolved_tier": None, "status": "unresolved", "score": None, "has_disagreement": disagreement}
    if policy_name == "keep_agency_records_separate":
        result.update(status="kept_separate", agency_records=[{"agency": agency, "tier": tier} for agency, tier in zip(agencies, tiers, strict=True)])
    elif policy_name == "majority_vote":
        counts = Counter(tiers)
        maximum = max(counts.values())
        winners = sorted(tier for tier, count in counts.items() if count == maximum)
        if len(winners) == 1:
            result.update(resolved_tier=winners[0], status="resolved")
        else:
            result.update(status="tie_unresolved")
    elif policy_name == "unweighted_average":
        score = sum(tiers) / len(tiers)
        result.update(resolved_tier=int(round(score)), status="resolved", score=score)
    elif policy_name == "existing_weighted_rule":
        policy = config["policies"][policy_name]
        if policy["tier_1_override"] and 1 in tiers:
            result.update(resolved_tier=1, status="resolved_tier_1_override", score=None)
        else:
            weights = policy["agency_weights"]
            try:
                row_weights = [float(weights[agency]) for agency in agencies]
            except KeyError as exc:
                raise ResolutionPolicyError(f"No historical weight for agency {exc.args[0]!r}") from exc
            score = sum(tier * weight for tier, weight in zip(tiers, row_weights, strict=True)) / sum(row_weights)
            result.update(resolved_tier=int(round(score)), status="resolved_historical_weighted", score=score)
    elif policy_name == "conservative_worst_tier":
        result.update(resolved_tier=max(tiers), status="resolved")
    elif policy_name == "mark_disagreement_and_exclude":
        if disagreement:
            result.update(status="excluded_disagreement")
        else:
            result.update(resolved_tier=tiers[0], status="resolved_agreement")
    return result


def build_disagreement_report(repo_root: Path = REPO_ROOT, config_path: Path = DEFAULT_CONFIG) -> dict[str, Any]:
    config = load_resolution_config(config_path)
    input_path = repo_root / config["report_input"]
    if not input_path.is_file():
        raise FileNotFoundError(f"Missing rating-resolution input: {input_path}")
    rows = pd.read_csv(input_path, low_memory=False)
    if "match_group_id" not in rows.columns:
        raise ResolutionPolicyError("Report input lacks match_group_id")
    report_rows: list[dict[str, Any]] = []
    policy_summary = {name: {"resolved": 0, "unresolved_or_excluded": 0, "tier_counts": {"1": 0, "2": 0, "3": 0}} for name in POLICY_NAMES}
    multi_groups = 0
    disagreement_groups = 0
    for group_id, group in rows.groupby("match_group_id", sort=True):
        if len(group) < 2:
            continue
        multi_groups += 1
        tiers = pd.to_numeric(group["target_tier_num"], errors="raise").astype(int).tolist()
        disagreement = len(set(tiers)) > 1
        disagreement_groups += int(disagreement)
        item: dict[str, Any] = {"match_group_id": group_id, "rating_count": len(group), "agency_count": group["agency"].nunique(), "agencies": ";".join(sorted(group["agency"].astype(str).unique())), "agency_tier_records": json.dumps([{"agency": row.agency, "tier": int(row.target_tier_num), "source_rating": row.source_tier_raw} for row in group.sort_values(["agency", "target_tier_num"]).itertuples()], sort_keys=True), "has_disagreement": disagreement}
        outcomes: dict[str, Any] = {}
        for name in POLICY_NAMES:
            outcome = resolve_rating_group(group, name, config)
            outcomes[name] = outcome
            item[f"{name}__tier"] = outcome["resolved_tier"]
            item[f"{name}__status"] = outcome["status"]
            item[f"{name}__score"] = outcome.get("score")
            if outcome["resolved_tier"] is None:
                policy_summary[name]["unresolved_or_excluded"] += 1
            else:
                policy_summary[name]["resolved"] += 1
                policy_summary[name]["tier_counts"][str(outcome["resolved_tier"])] += 1
        item["policy_outcomes_json"] = json.dumps(outcomes, sort_keys=True)
        report_rows.append(item)
    return {"report_schema_version": "1.0", "configuration_version": config["configuration_version"], "primary_policy": None, "selection_status": config["selection_status"], "input_path": config["report_input"], "summary": {"multi_rating_groups": multi_groups, "agreement_groups": multi_groups - disagreement_groups, "disagreement_groups": disagreement_groups}, "policy_summary": policy_summary, "rows": report_rows}


def render_markdown(report: dict[str, Any]) -> str:
    summary = report["summary"]
    lines = ["# Conflicting rating policy comparison", "", "No primary policy is selected.", "", "## Data summary", "", "| Multi-rating groups | Agreement groups | Disagreement groups |", "|---:|---:|---:|", f"| {summary['multi_rating_groups']} | {summary['agreement_groups']} | {summary['disagreement_groups']} |", "", "## Policy outcomes", "", "| Policy | Resolved | Unresolved/excluded | Tier 1 | Tier 2 | Tier 3 |", "|---|---:|---:|---:|---:|---:|"]
    for name in POLICY_NAMES:
        item = report["policy_summary"][name]
        lines.append(f"| {name} | {item['resolved']} | {item['unresolved_or_excluded']} | {item['tier_counts']['1']} | {item['tier_counts']['2']} | {item['tier_counts']['3']} |")
    lines.extend(["", "## Disagreement examples", "", "| Group | Agencies | Ratings | Majority | Unweighted | Historical weighted | Worst tier | Exclude disagreement |", "|---|---|---|---|---|---|---|---|"])
    for row in [item for item in report["rows"] if item["has_disagreement"]][:25]:
        values = [row["match_group_id"], row["agencies"], row["agency_tier_records"], row["majority_vote__tier"] or row["majority_vote__status"], row["unweighted_average__tier"], row["existing_weighted_rule__tier"], row["conservative_worst_tier__tier"], row["mark_disagreement_and_exclude__status"]]
        lines.append("| " + " | ".join(str(value).replace("|", "\\|") for value in values) + " |")
    return "\n".join(lines) + "\n"


def write_disagreement_report(report: dict[str, Any], output_dir: Path) -> dict[str, Path]:
    if output_dir.exists():
        raise FileExistsError(f"Refusing to overwrite conflicting-rating report directory: {output_dir}")
    output_dir.mkdir(parents=True, exist_ok=False)
    paths = {"json": output_dir / "conflicting_rating_report.json", "csv": output_dir / "conflicting_rating_report.csv", "markdown": output_dir / "conflicting_rating_report.md"}
    paths["json"].write_text(json.dumps(report, indent=2, sort_keys=True, ensure_ascii=False) + "\n", encoding="utf-8")
    fields = list(report["rows"][0]) if report["rows"] else []
    with paths["csv"].open("x", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields, lineterminator="\n")
        if fields: writer.writeheader(); writer.writerows(report["rows"])
    paths["markdown"].write_text(render_markdown(report), encoding="utf-8", newline="\n")
    return paths
