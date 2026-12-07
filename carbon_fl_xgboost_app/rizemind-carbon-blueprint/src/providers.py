"""Public provider identity and secret-only runtime resolution. No failover."""

import hashlib
import json
import os
import re
from pathlib import Path
from urllib.parse import urlsplit

from src.networks import profile
from src.v7_bundle import read

DEFAULT = Path(__file__).resolve().parents[1] / "rpc_profiles.json"


def catalog(path=DEFAULT):
    data = read(path)
    if data.get("schema_version") != 1:
        raise ValueError("Unsupported RPC profile schema")
    if any(
        not re.fullmatch(r"[a-z0-9][a-z0-9_-]{0,39}", name) for name in data["profiles"]
    ):
        raise ValueError("RPC profile IDs must be short lowercase identifiers")
    return data["profiles"]


def public_identity(name, path=DEFAULT):
    p = catalog(path)[name]
    # Allowlist only: never publish arbitrary URL path/query, headers or env values.
    result = {
        key: p[key]
        for key in (
            "network",
            "provider",
            "endpoint_id",
            "version",
            "tier",
            "aggregator",
            "endpoint_variant",
            "documentation_status",
            "requests_per_second",
            "monthly_request_quota",
            "trial_expires_utc",
            "pricing_checked_utc",
            "credits_per_method",
            "subscription_monthly_cost",
            "subscription_currency",
        )
        if key in p
    }
    result["profile_id"] = name
    result["credential_variables"] = sorted(
        [p["url_env"]] if p.get("url_env") else []
    ) + sorted(p.get("headers_env", {}).values())
    result["configuration_fingerprint"] = hashlib.sha256(
        json.dumps(p, sort_keys=True).encode()
    ).hexdigest()
    return result


def resolve(name, path=DEFAULT, network_config=None):
    p = catalog(path)[name]
    values = {}
    required = ([p["url_env"]] if p.get("url_env") else []) + list(
        p.get("headers_env", {}).values()
    )
    for variable in required:
        if (
            not os.environ.get(variable)
            or "REPLACE_WITH" in os.environ.get(variable, "")
            or "<API_KEY>" in os.environ.get(variable, "")
        ):
            raise ValueError(f"Missing credential environment variable: {variable}")
        values[variable] = os.environ[variable]
    url = values[p["url_env"]] if p.get("url_env") else p["url"]
    parsed = urlsplit(url)
    if (
        parsed.scheme not in {"https", "http"}
        or not parsed.hostname
        or parsed.username
        or parsed.password
    ):
        raise ValueError("RPC URL must use HTTP(S), without user-info")
    if parsed.scheme == "http" and parsed.hostname not in {"localhost", "127.0.0.1"}:
        raise ValueError("Remote RPC credentials require HTTPS")
    config = (
        profile(p["network"], network_config)
        if network_config
        else profile(p["network"])
    )
    config.update(
        rpc_url=url,
        rpc_headers={key: values[var] for key, var in p.get("headers_env", {}).items()},
        provider_identity=public_identity(name, path),
        rpc_telemetry=True,
    )
    return config


def endpoint_fingerprint(config):
    # Hash only, never an endpoint URL or secret in an artifact. Rotation changes it.
    return hashlib.sha256(
        json.dumps(
            [
                config["rpc_url"],
                config.get("rpc_headers", {}),
                config.get("mirror_url"),
                config.get("confirmation_depth"),
                config.get("finality_semantics"),
            ],
            sort_keys=True,
        ).encode()
    ).hexdigest()
