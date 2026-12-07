"""Reusable forbidden-feature detector for raw through encoded feature stages."""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any, Iterable

REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_POLICY = REPO_ROOT / "configs" / "forbidden_features_v1.json"


class FeatureLeakageError(ValueError):
    pass


def load_forbidden_policy(path: Path = DEFAULT_POLICY) -> dict[str, Any]:
    from .embedded_deployment_config import enabled
    if enabled() and path == DEFAULT_POLICY and not path.is_file():
        from .embedded_deployment_config import CONFIGS
        policy = CONFIGS["forbidden_features_v1"]
    else:
        policy = json.loads(path.read_text(encoding="utf-8"))
    if policy.get("schema_version") != "1.0" or not policy.get("categories"):
        raise FeatureLeakageError("Forbidden-feature policy is missing or invalid")
    return policy


def normalize_feature_name(value: object) -> str:
    raw = re.sub(r"([a-z0-9])([A-Z])", r"\1_\2", str(value).strip())
    text = re.sub(r"[^a-z0-9]+", "_", raw.lower()).strip("_")
    return re.sub(r"_+", "_", text)


def detect_forbidden_features(names: Iterable[object], *, stage: str, policy: dict[str, Any] | None = None) -> list[dict[str, str]]:
    policy = policy or load_forbidden_policy()
    aliases = [(category, normalize_feature_name(alias)) for category, values in policy["categories"].items() for alias in values]
    findings = []
    for raw in names:
        original = str(raw)
        candidate = original.split("__", 1)[-1]
        normalized = normalize_feature_name(candidate)
        for category, alias in aliases:
            if normalized == alias or normalized.startswith(alias + "_"):
                findings.append({"stage": stage, "feature": original, "normalized": normalized, "category": category, "matched_alias": alias})
                break
    return findings


def assert_no_feature_leakage(names: Iterable[object], *, stage: str, policy: dict[str, Any] | None = None) -> None:
    findings = detect_forbidden_features(names, stage=stage, policy=policy)
    if findings:
        details = "; ".join(f"{item['feature']}->{item['category']}" for item in findings)
        raise FeatureLeakageError(f"Forbidden predictive feature(s) at {stage}: {details}")


def assert_preprocessor_safe(preprocessor: Any, *, policy: dict[str, Any] | None = None) -> None:
    if not hasattr(preprocessor, "feature_names_in_"):
        raise FeatureLeakageError("Fitted preprocessor does not expose feature_names_in_; safety cannot be proven")
    assert_no_feature_leakage(preprocessor.feature_names_in_, stage="fitted_preprocessor_inputs", policy=policy)
    try:
        encoded = preprocessor.get_feature_names_out()
    except Exception as exc:
        raise FeatureLeakageError(f"Cannot inspect final encoded feature names: {exc}") from exc
    assert_no_feature_leakage(encoded, stage="final_encoded_features", policy=policy)
