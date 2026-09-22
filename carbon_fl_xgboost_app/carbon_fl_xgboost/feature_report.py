"""Deterministic, read-only feature reporting with optional per-seed vocabularies."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pandas as pd

from .feature_schema import REPO_ROOT, ROLES, included_features, load_feature_schema
from .leakage_detector import assert_no_feature_leakage
from .preprocessing import load_preprocessing_config

DEFAULT_CONFIG = REPO_ROOT / "configs" / "feature_report_v1.json"


class FeatureReportError(ValueError):
    pass


def load_feature_report_config(path: Path = DEFAULT_CONFIG) -> dict[str, Any]:
    config = json.loads(path.read_text(encoding="utf-8"))
    if config.get("schema_version") != "1.0":
        raise FeatureReportError("Feature report configuration schema_version must be 1.0")
    if not config.get("split_seeds") or int(config.get("example_value_limit", 0)) < 1:
        raise FeatureReportError("Feature report requires split seeds and a positive example limit")
    return config


def _display_value(value: object, limit: int = 120) -> str:
    text = str(value).replace("\r", " ").replace("\n", " ")
    return text if len(text) <= limit else text[: limit - 3] + "..."


def _examples(series: pd.Series, limit: int) -> list[str]:
    values = sorted({_display_value(value) for value in series.dropna().tolist()})
    return values[:limit]


def _role_map(schema: dict[str, Any]) -> dict[str, str]:
    return {field: role for role in ROLES for field in schema[role]}


def _exclusion_reason(field: str, role: str, schema: dict[str, Any]) -> str:
    if field in schema.get("reasons", {}):
        return schema["reasons"][field]
    defaults = {
        "audit_only": "Audit metadata; not predictive project metadata.",
        "target": "Target or target-derived field.",
        "identifier": "Identifier or project-matching key.",
        "source_provenance": "Agency, rating-source, or provenance field.",
        "evaluation_control": "Split, policy, or evaluation-control field.",
        "excluded_missingness": "Excluded by the configured missingness policy.",
        "excluded_leakage": "Leakage-prone field forbidden by the primary feature policy.",
        "excluded_other": "Excluded by the feature schema.",
    }
    return defaults.get(role, "")


def discover_seed_metadata(config: dict[str, Any], repo_root: Path = REPO_ROOT) -> dict[int, dict[str, Any]]:
    root = repo_root / config["preprocessing_artifact_root"]
    found: dict[int, dict[str, Any]] = {}
    if not root.exists():
        return found
    artifact_version = config.get("preprocessing_artifact_version")
    pattern = f"{artifact_version}/seed_*/preprocessor_metadata.json" if artifact_version else "*/seed_*/preprocessor_metadata.json"
    for path in sorted(root.glob(pattern)):
        metadata = json.loads(path.read_text(encoding="utf-8"))
        seed = int(metadata["split_seed"])
        if seed in found:
            raise FeatureReportError(f"Multiple preprocessing metadata files found for seed {seed}")
        metadata["metadata_path"] = path.relative_to(repo_root).as_posix()
        found[seed] = metadata
    return found


def _encoded_for_field(field: str, role: str, metadata: dict[str, Any] | None) -> tuple[list[str], str]:
    if role == "included_numeric":
        return [f"num__{field}"], "available_without_vocabulary"
    if role != "included_categorical":
        return [], "not_included"
    if metadata is None:
        return [], "pending_approved_training_artifact"
    prefix = f"cat__{field}_"
    names = [name for name in metadata["output_feature_names"] if str(name).startswith(prefix)]
    return names, "from_fitted_human_training_vocabulary"


def build_feature_report(
    frame: pd.DataFrame,
    *,
    dataset_path: str,
    dataset_source: str,
    seed_metadata: dict[int, dict[str, Any]] | None = None,
    config: dict[str, Any] | None = None,
    schema: dict[str, Any] | None = None,
) -> dict[str, Any]:
    config = config or load_feature_report_config()
    schema = schema or load_feature_schema()
    preprocessing = load_preprocessing_config()
    metadata_by_seed = seed_metadata or {}
    roles = _role_map(schema)
    unknown = sorted(set(frame.columns) - set(roles))
    if unknown:
        raise FeatureReportError(f"Dataset contains unclassified fields: {unknown}")
    assert_no_feature_leakage(included_features(schema), stage="feature_report_configured_inputs")
    for metadata in metadata_by_seed.values():
        assert_no_feature_leakage(metadata["input_feature_names"], stage="feature_report_fitted_inputs")
        assert_no_feature_leakage(metadata["output_feature_names"], stage="feature_report_encoded_outputs")

    ordered = list(frame.columns) + [name for name in included_features(schema) if name not in frame.columns]
    records: list[dict[str, Any]] = []
    limit = int(config["example_value_limit"])
    seeds = [int(seed) for seed in config["split_seeds"]]
    for field in ordered:
        role = roles[field]
        included = role in {"included_numeric", "included_categorical"}
        present = field in frame
        if present:
            series = frame[field]
            dtype = str(series.dtype)
            missing_count: int | None = int(series.isna().sum())
            missing_rate: float | None = float(series.isna().mean())
            examples = _examples(series, limit)
        else:
            dtype = "derived_not_materialized"
            missing_count = None
            missing_rate = None
            examples = []
        if role == "included_numeric":
            preprocessing_text = f"{preprocessing['numeric']['imputation']} imputation; {preprocessing['numeric']['scaling']} scaling"
        elif role == "included_categorical":
            preprocessing_text = (
                f"{preprocessing['categorical']['imputation']} imputation; one-hot encoding; "
                f"unknown={preprocessing['categorical']['handle_unknown']}"
            )
        else:
            preprocessing_text = "none"
        source = config.get("field_lineage", {}).get(field)
        if source is None:
            source = "Generated by project matching/consolidation pipeline" if role in {"audit_only", "evaluation_control", "identifier"} else dataset_source
        per_seed = []
        signatures = set()
        for seed in seeds:
            encoded, status = _encoded_for_field(field, role, metadata_by_seed.get(seed))
            if status != "pending_approved_training_artifact":
                signatures.add(tuple(encoded))
            per_seed.append({"seed": seed, "status": status, "resulting_encoded_features": encoded, "encoded_feature_count": len(encoded) if status != "pending_approved_training_artifact" else None})
        records.append({
            "name": field,
            "field_origin": "original" if present else "derived",
            "source": source,
            "type": dtype,
            "missing_count": missing_count,
            "missing_rate": missing_rate,
            "example_values": examples,
            "role": role,
            "included": included,
            "exclusion_reason": "" if included else _exclusion_reason(field, role, schema),
            "preprocessing": preprocessing_text,
            "per_seed_encoding": per_seed,
            "vocabulary_varies_across_seeds": len(signatures) > 1,
        })
    fitted = sorted(set(metadata_by_seed) & set(seeds))
    return {
        "feature_report_version": config["feature_report_version"],
        "dataset_path": dataset_path,
        "dataset_source": dataset_source,
        "row_count": len(frame),
        "original_field_count": len(frame.columns),
        "reported_field_count": len(records),
        "configured_seeds": seeds,
        "seeds_with_fitted_artifacts": fitted,
        "seed_specific_encoding_status": "available" if fitted else "pending_approved_human_training_artifacts",
        "forbidden_feature_checks_passed": True,
        "fields": records,
    }


def _flatten(report: dict[str, Any]) -> pd.DataFrame:
    rows = []
    for field in report["fields"]:
        for seed_info in field["per_seed_encoding"]:
            row = {key: value for key, value in field.items() if key != "per_seed_encoding"}
            row.update({f"encoding_{key}": value for key, value in seed_info.items()})
            row["example_values"] = json.dumps(row["example_values"], ensure_ascii=False)
            row["encoding_resulting_encoded_features"] = json.dumps(row["encoding_resulting_encoded_features"], ensure_ascii=False)
            rows.append(row)
    return pd.DataFrame(rows)


def _markdown(report: dict[str, Any]) -> str:
    lines = [
        f"# Feature report: {report['feature_report_version']}", "",
        f"Dataset: `{report['dataset_path']}`  ",
        f"Rows: {report['row_count']:,}; original fields: {report['original_field_count']}; reported fields: {report['reported_field_count']}  ",
        f"Seed-specific encoding: `{report['seed_specific_encoding_status']}`  ",
        f"Forbidden-feature checks passed: `{report['forbidden_feature_checks_passed']}`", "",
        "| Field | Source | Type | Examples | Origin | Role | Included | Missing | Preprocessing | Encoded features by seed | Exclusion reason |", "|---|---|---|---|---|---|---:|---:|---|---|---|",
    ]
    for field in report["fields"]:
        missing = "n/a" if field["missing_rate"] is None else f"{field['missing_count']} ({field['missing_rate']:.2%})"
        seed_text = "; ".join(
            f"{item['seed']}: " + (
                ", ".join(item["resulting_encoded_features"])
                if item["resulting_encoded_features"] else
                ("pending" if item["encoded_feature_count"] is None else "none")
            ) for item in field["per_seed_encoding"]
        )
        cells = [field["name"], field["source"], field["type"], ", ".join(field["example_values"]), field["field_origin"], field["role"], str(field["included"]), missing, field["preprocessing"], seed_text, field["exclusion_reason"]]
        lines.append("| " + " | ".join(str(cell).replace("|", "\\|") for cell in cells) + " |")
    return "\n".join(lines) + "\n"


def write_feature_report(report: dict[str, Any], output_root: Path, version: str) -> Path:
    output = output_root / version
    if output.exists():
        raise FileExistsError(f"Refusing to overwrite feature report: {output}")
    output.mkdir(parents=True, exist_ok=False)
    (output / "feature_report.json").write_text(json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    _flatten(report).to_csv(output / "feature_report.csv", index=False)
    (output / "feature_report.md").write_text(_markdown(report), encoding="utf-8")
    return output
