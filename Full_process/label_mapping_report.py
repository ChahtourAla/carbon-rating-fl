"""Deterministically report configured label mappings against current raw data."""

from __future__ import annotations

import csv
import hashlib
import json
from collections import Counter
from pathlib import Path
from typing import Any

import pandas as pd

from label_harmonization import load_mapping_config, normalize_rating

REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_MAPPING_CONFIG = REPO_ROOT / "configs" / "label_harmonization_v1.json"
DEFAULT_DATASET_CATALOG = REPO_ROOT / "configs" / "dataset_inputs_v1.json"
REPORT_COLUMNS = [
    "agency_id", "source_agency", "source_rating_field", "original_rating", "normalized_rating",
    "harmonized_tier", "mapping_rule_id", "status", "exclusion_reason", "configured",
    "raw_field_count", "count",
]


class LabelReportError(ValueError):
    pass


def _hash(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _load_dataset_catalog(path: Path) -> dict[str, dict[str, Any]]:
    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise LabelReportError(f"Cannot read dataset catalog {path}: {exc}") from exc
    datasets = raw.get("datasets") if isinstance(raw, dict) else None
    if not isinstance(datasets, list):
        raise LabelReportError("Dataset catalog must contain a datasets list")
    indexed = {entry.get("dataset_name"): entry for entry in datasets if isinstance(entry, dict)}
    if len(indexed) != len(datasets):
        raise LabelReportError("Dataset catalog has missing or duplicate dataset names")
    return indexed


def _display_original(value: object) -> str:
    return "<MISSING>" if normalize_rating(value) == "__MISSING__" else str(value)


def _mapping_key(field: str, original: object) -> tuple[str, str]:
    return field, "__MISSING__" if normalize_rating(original) == "__MISSING__" else str(original)


def build_label_mapping_report(
    repo_root: Path = REPO_ROOT,
    mapping_path: Path = DEFAULT_MAPPING_CONFIG,
    dataset_catalog_path: Path = DEFAULT_DATASET_CATALOG,
) -> dict[str, Any]:
    config = load_mapping_config(mapping_path)
    datasets = _load_dataset_catalog(dataset_catalog_path)
    report_rows: list[dict[str, Any]] = []
    summaries: dict[str, dict[str, Any]] = {}
    source_files: dict[str, dict[str, Any]] = {}

    for agency_id in sorted(config["agencies"]):
        policy = config["agencies"][agency_id]
        dataset_name = policy.get("dataset_name")
        if dataset_name not in datasets:
            raise LabelReportError(f"No dataset catalog entry for {agency_id}: {dataset_name!r}")
        relative_path = datasets[dataset_name].get("relative_path")
        data_path = repo_root / str(relative_path)
        if not data_path.is_file():
            raise FileNotFoundError(f"Missing raw agency dataset: {relative_path}")
        frame = pd.read_csv(data_path, low_memory=False)
        fields = policy["rating_field_precedence"]
        missing_fields = [field for field in fields if field not in frame.columns]
        if missing_fields:
            raise LabelReportError(f"{agency_id} data lacks rating fields: {missing_fields}")

        entries = policy["entries"]
        exact_lookup = {_mapping_key(entry["source_rating_field"], entry["original_rating"]): entry for entry in entries}
        normalized_lookup = {(entry["source_rating_field"], entry["normalized_rating"]): entry for entry in entries}
        raw_counts: Counter[tuple[str, str]] = Counter()
        selected_counts: Counter[tuple[str, str]] = Counter()
        unmapped_counts: Counter[tuple[str, str, str]] = Counter()
        retained = excluded = unmapped = 0
        tier_counts = {"Tier 1": 0, "Tier 2": 0, "Tier 3": 0}

        for field in fields:
            raw_counts.update(_mapping_key(field, value) for value in frame[field].tolist())

        for values in frame[fields].itertuples(index=False, name=None):
            selected_field = fields[-1]
            selected_value: object = values[-1]
            for field, value in zip(fields, values, strict=True):
                selected_field, selected_value = field, value
                if normalize_rating(value) != "__MISSING__":
                    break
            exact_key = _mapping_key(selected_field, selected_value)
            entry = exact_lookup.get(exact_key)
            if entry is None:
                normalized = normalize_rating(selected_value)
                configured_variant = normalized_lookup.get((selected_field, normalized))
                reason = "unexpected_exact_variant" if configured_variant is not None else "unmapped_rating"
                unmapped_counts[(selected_field, _display_original(selected_value), normalized)] += 1
                unmapped += 1
                continue
            selected_counts[exact_key] += 1
            if entry["excluded"]:
                excluded += 1
            else:
                retained += 1
                tier_counts[entry["harmonized_tier"]] += 1

        for entry in entries:
            key = _mapping_key(entry["source_rating_field"], entry["original_rating"])
            report_rows.append({
                "agency_id": agency_id,
                "source_agency": policy["source_agency"],
                "source_rating_field": entry["source_rating_field"],
                "original_rating": _display_original(entry["original_rating"]),
                "normalized_rating": entry["normalized_rating"],
                "harmonized_tier": entry["harmonized_tier"],
                "mapping_rule_id": entry["mapping_rule_id"],
                "status": "excluded" if entry["excluded"] else "retained",
                "exclusion_reason": entry["exclusion_reason"],
                "configured": True,
                "raw_field_count": raw_counts[key],
                "count": selected_counts[key],
            })
        for (field, original, normalized), count in sorted(unmapped_counts.items()):
            report_rows.append({
                "agency_id": agency_id,
                "source_agency": policy["source_agency"],
                "source_rating_field": field,
                "original_rating": original,
                "normalized_rating": normalized,
                "harmonized_tier": None,
                "mapping_rule_id": None,
                "status": "unmapped",
                "exclusion_reason": "Not explicitly configured; pipeline must fail.",
                "configured": False,
                "raw_field_count": raw_counts[(field, original)],
                "count": count,
            })
        if retained + excluded + unmapped != len(frame):
            raise LabelReportError(f"{agency_id} report counts do not reconcile to raw rows")
        summaries[agency_id] = {
            "source_agency": policy["source_agency"],
            "raw_rows": len(frame),
            "retained_rows": retained,
            "excluded_rows": excluded,
            "unmapped_rows": unmapped,
            "harmonized_tier_counts": tier_counts,
        }
        source_files[agency_id] = {"dataset_name": dataset_name, "relative_path": relative_path, "sha256": _hash(data_path)}

    report_rows.sort(key=lambda row: (row["agency_id"], row["source_rating_field"], row["normalized_rating"], row["original_rating"]))
    return {
        "report_schema_version": "1.0",
        "mapping_version": config["mapping_version"],
        "mapping_config": mapping_path.resolve().relative_to(repo_root.resolve()).as_posix(),
        "mapping_config_sha256": _hash(mapping_path),
        "dataset_catalog": dataset_catalog_path.resolve().relative_to(repo_root.resolve()).as_posix(),
        "dataset_catalog_sha256": _hash(dataset_catalog_path),
        "source_files": source_files,
        "agency_summaries": summaries,
        "mapping_rows": report_rows,
        "total_unmapped_rows": sum(summary["unmapped_rows"] for summary in summaries.values()),
    }


def render_markdown(report: dict[str, Any]) -> str:
    lines = ["# Label mapping report", "", f"Mapping version: `{report['mapping_version']}`", "", "## Agency summary", "", "| Agency | Raw | Retained | Excluded | Unmapped | Tier 1 | Tier 2 | Tier 3 |", "|---|---:|---:|---:|---:|---:|---:|---:|"]
    for agency, summary in report["agency_summaries"].items():
        tiers = summary["harmonized_tier_counts"]
        lines.append(f"| {agency} | {summary['raw_rows']} | {summary['retained_rows']} | {summary['excluded_rows']} | {summary['unmapped_rows']} | {tiers['Tier 1']} | {tiers['Tier 2']} | {tiers['Tier 3']} |")
    lines.extend(["", "## Mapping details", "", "| Agency | Field | Original rating | Normalized rating | Common tier | Rule | Status | Raw field count | Selected count |", "|---|---|---|---|---|---|---|---:|---:|"])
    for row in report["mapping_rows"]:
        values = [row["agency_id"], row["source_rating_field"], row["original_rating"], row["normalized_rating"], row["harmonized_tier"] or "—", row["mapping_rule_id"] or "—", row["status"], row["raw_field_count"], row["count"]]
        lines.append("| " + " | ".join(str(value).replace("|", "\\|") for value in values) + " |")
    return "\n".join(lines) + "\n"


def write_label_mapping_report(report: dict[str, Any], output_dir: Path) -> dict[str, Path]:
    if output_dir.exists():
        raise FileExistsError(f"Refusing to overwrite label-mapping report directory: {output_dir}")
    output_dir.mkdir(parents=True, exist_ok=False)
    paths = {"json": output_dir / "label_mapping_report.json", "csv": output_dir / "label_mapping_report.csv", "markdown": output_dir / "label_mapping_report.md"}
    paths["json"].write_text(json.dumps(report, indent=2, sort_keys=True, ensure_ascii=False) + "\n", encoding="utf-8")
    with paths["csv"].open("x", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=REPORT_COLUMNS, lineterminator="\n")
        writer.writeheader()
        writer.writerows({field: row.get(field) for field in REPORT_COLUMNS} for row in report["mapping_rows"])
    paths["markdown"].write_text(render_markdown(report), encoding="utf-8", newline="\n")
    return paths
