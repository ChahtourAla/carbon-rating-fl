"""Configuration-driven agency rating harmonization."""

from __future__ import annotations

import json
import unicodedata
from pathlib import Path
from typing import Any

import pandas as pd

DEFAULT_CONFIG = Path(__file__).resolve().parents[1] / "configs" / "label_harmonization_v1.json"
TIERS = {"Tier 1": 1, "Tier 2": 2, "Tier 3": 3}
REQUIRED_ENTRY_FIELDS = {"source_rating_field", "original_rating", "normalized_rating", "harmonized_tier", "mapping_rule_id", "explanation_evidence", "excluded", "exclusion_reason"}


class LabelMappingError(ValueError):
    pass


class UnmappedRatingError(LabelMappingError):
    pass


class UnexpectedRatingVariantError(LabelMappingError):
    pass


class LabelProvenanceError(LabelMappingError):
    pass


def normalize_rating(value: object) -> str:
    if pd.isna(value) or not str(value).strip():
        return "__MISSING__"
    return unicodedata.normalize("NFKD", str(value).strip()).encode("ascii", "ignore").decode("ascii").upper()


def load_mapping_config(path: Path = DEFAULT_CONFIG) -> dict[str, Any]:
    try:
        config = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise LabelMappingError(f"Cannot read label mapping configuration {path}: {exc}") from exc
    if config.get("schema_version") != "1.0" or not isinstance(config.get("agencies"), dict):
        raise LabelMappingError("Mapping configuration requires schema_version 1.0 and an agencies object")
    for agency, policy in config["agencies"].items():
        if not isinstance(policy.get("dataset_name"), str) or not policy["dataset_name"]:
            raise LabelMappingError(f"{agency} requires a dataset_name")
        if policy.get("exact_original_match_required") is not True:
            raise LabelMappingError(f"{agency} must require exact original rating matches")
        if not isinstance(policy.get("rating_field_precedence"), list) or not policy["rating_field_precedence"]:
            raise LabelMappingError(f"{agency} requires non-empty rating_field_precedence")
        entries = policy.get("entries")
        if not isinstance(entries, list) or not entries:
            raise LabelMappingError(f"{agency} requires mapping entries")
        seen: set[tuple[str, str]] = set()
        for entry in entries:
            missing = REQUIRED_ENTRY_FIELDS - set(entry)
            if missing:
                raise LabelMappingError(f"{agency} mapping entry missing fields: {sorted(missing)}")
            key = (entry["source_rating_field"], entry["normalized_rating"])
            if key in seen:
                raise LabelMappingError(f"Ambiguous duplicate mapping for {agency} {key}")
            seen.add(key)
            if entry["normalized_rating"] != normalize_rating(entry["original_rating"]):
                raise LabelMappingError(f"Non-reproducible normalized rating for {agency} {key}")
            if entry["excluded"] is True:
                if entry["harmonized_tier"] is not None or not entry["exclusion_reason"]:
                    raise LabelMappingError(f"Excluded mapping must have no tier and a reason: {agency} {key}")
            elif entry["excluded"] is False:
                if entry["harmonized_tier"] not in TIERS or entry["exclusion_reason"] is not None:
                    raise LabelMappingError(f"Included mapping must have a valid tier and no exclusion reason: {agency} {key}")
            else:
                raise LabelMappingError(f"excluded must be boolean: {agency} {key}")
        for field in policy["rating_field_precedence"]:
            if (field, "__MISSING__") not in seen:
                raise LabelMappingError(f"{agency} field {field} requires an explicit missing-value rule")
    return config


def harmonize_ratings(frame: pd.DataFrame, agency: str, config: dict[str, Any] | None = None) -> pd.DataFrame:
    config = config or load_mapping_config()
    if agency not in config["agencies"]:
        raise LabelMappingError(f"Unknown agency: {agency}")
    policy = config["agencies"][agency]
    fields = policy["rating_field_precedence"]
    missing_fields = [field for field in fields if field not in frame.columns]
    if missing_fields:
        raise LabelMappingError(f"{agency} input lacks rating fields: {missing_fields}")
    lookup = {(entry["source_rating_field"], entry["normalized_rating"]): entry for entry in policy["entries"]}
    output_rows: list[dict[str, Any]] = []
    unknown: set[tuple[str, str]] = set()
    for row in frame[fields].itertuples(index=False, name=None):
        selected: dict[str, Any] | None = None
        selected_original: object = None
        for field, original in zip(fields, row, strict=True):
            normalized = normalize_rating(original)
            entry = lookup.get((field, normalized))
            if entry is None:
                unknown.add((field, normalized))
                break
            if normalized != "__MISSING__" and str(original) != str(entry["original_rating"]):
                raise UnexpectedRatingVariantError(
                    f"Unexpected {agency} capitalization/whitespace variant: "
                    f"{field}: observed={str(original)!r}, configured={str(entry['original_rating'])!r}"
                )
            selected, selected_original = entry, original
            if normalized != "__MISSING__":
                break
        if unknown and selected is None:
            continue
        assert selected is not None
        output_rows.append({
            "source_agency": agency,
            "source_rating_field": selected["source_rating_field"],
            "original_rating": None if normalize_rating(selected_original) == "__MISSING__" else str(selected_original).strip(),
            "normalized_rating": selected["normalized_rating"],
            "harmonized_tier": selected["harmonized_tier"],
            "target_tier": TIERS.get(selected["harmonized_tier"]),
            "mapping_rule_id": selected["mapping_rule_id"],
            "mapping_explanation": selected["explanation_evidence"],
            "rating_excluded": selected["excluded"],
            "rating_exclusion_reason": selected["exclusion_reason"],
        })
    if unknown:
        values = sorted(f"{field}={value!r}" for field, value in unknown)
        raise UnmappedRatingError(f"Unmapped {agency} ratings: {values}")
    return pd.DataFrame(output_rows, index=frame.index)


def validate_label_provenance(frame: pd.DataFrame) -> None:
    """Fail if a prepared label disagrees with its preserved source value or rule."""
    required = {"source_tier_raw", "original_rating", "normalized_rating", "harmonized_tier", "target_tier", "mapping_rule_id", "rating_excluded", "rating_exclusion_reason"}
    missing = required - set(frame.columns)
    if missing:
        raise LabelProvenanceError(f"Prepared labels lack provenance columns: {sorted(missing)}")
    problems: list[str] = []
    for index, row in frame.iterrows():
        original = row["original_rating"]
        source_raw = row["source_tier_raw"]
        if normalize_rating(original) != normalize_rating(source_raw):
            problems.append(f"row {index}: source_tier_raw disagrees with original_rating")
        if normalize_rating(original) != row["normalized_rating"]:
            problems.append(f"row {index}: normalized_rating disagrees with original_rating")
        excluded = bool(row["rating_excluded"])
        tier = row["harmonized_tier"]
        numeric = row["target_tier"]
        if excluded:
            if tier is not None or not pd.isna(numeric) or not row["rating_exclusion_reason"]:
                problems.append(f"row {index}: invalid intentional exclusion")
        elif tier not in TIERS or pd.isna(numeric) or int(numeric) != TIERS[tier] or row["rating_exclusion_reason"] is not None:
            problems.append(f"row {index}: invalid harmonized tier")
        if not str(row["mapping_rule_id"]).strip():
            problems.append(f"row {index}: missing mapping rule identifier")
    if problems:
        raise LabelProvenanceError("Label provenance validation failed:\n- " + "\n- ".join(problems))
