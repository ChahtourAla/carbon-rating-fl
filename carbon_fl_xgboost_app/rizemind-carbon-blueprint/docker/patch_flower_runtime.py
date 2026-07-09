"""Patch Flower runtime timing behavior for local Docker development.

This repo uses Flower's local deployment mode on top of Docker Desktop/Windows.
In that setup we observed intermittent `UNAUTHENTICATED: Invalid timestamp`
failures from SuperNode -> SuperLink RPCs after several rounds, and occasional
ServerApp heartbeat expiry during long Rizemind coalition-evaluation phases,
even though the containers are on the same host. For the local blockchain
workflow we prefer a stable dev stack over strict runtime timing, so this patch:

1. Increases Flower's timestamp tolerance in the local container images.
2. Treats `UNAUTHENTICATED: Invalid timestamp` as retryable in the gRPC retry
   wrapper so a fresh signed request can be sent automatically.
3. Extends Flower's heartbeat tolerance so long local evaluation phases do not
   fail runs with `No heartbeat received from the run.`
"""

from __future__ import annotations

from pathlib import Path


SITE_PACKAGES = Path("/python/venv/lib/python3.12/site-packages/flwr")


def _replace_exact(path: Path, old: str, new: str) -> None:
    text = path.read_text(encoding="utf-8")
    if old not in text:
        raise RuntimeError(f"Expected text not found in {path}: {old!r}")
    path.write_text(text.replace(old, new), encoding="utf-8")


def patch_constant_file() -> None:
    path = SITE_PACKAGES / "common" / "constant.py"
    _replace_exact(
        path,
        "TIMESTAMP_TOLERANCE = 300  # General tolerance for timestamp verification",
        "TIMESTAMP_TOLERANCE = 3600  # Local-dev tolerance for Docker-based runs",
    )
    _replace_exact(
        path,
        "SYSTEM_TIME_TOLERANCE = 5  # Allowance for system time drift",
        "SYSTEM_TIME_TOLERANCE = 30  # Local-dev tolerance for system time drift",
    )
    _replace_exact(
        path,
        "HEARTBEAT_DEFAULT_INTERVAL = 30",
        "HEARTBEAT_DEFAULT_INTERVAL = 60",
    )
    _replace_exact(
        path,
        "HEARTBEAT_PATIENCE = 2",
        "HEARTBEAT_PATIENCE = 8",
    )


def patch_retry_invoker() -> None:
    path = SITE_PACKAGES / "common" / "retry_invoker.py"
    old = """    def _should_giveup_fn(e: Exception) -> bool:\n        if e.code() == grpc.StatusCode.PERMISSION_DENIED:  # type: ignore\n            raise RunNotRunningException\n        if e.code() == grpc.StatusCode.UNAVAILABLE:  # type: ignore\n            return False\n        return True\n"""
    new = """    def _should_giveup_fn(e: Exception) -> bool:\n        if e.code() == grpc.StatusCode.PERMISSION_DENIED:  # type: ignore\n            raise RunNotRunningException\n        if e.code() == grpc.StatusCode.UNAVAILABLE:  # type: ignore\n            return False\n        if e.code() == grpc.StatusCode.UNAUTHENTICATED:  # type: ignore\n            details_fn = getattr(e, \"details\", None)\n            details = details_fn() if callable(details_fn) else str(e)\n            if \"Invalid timestamp\" in str(details):\n                return False\n        return True\n"""
    _replace_exact(path, old, new)


def main() -> None:
    patch_constant_file()
    patch_retry_invoker()
    print("Patched Flower runtime timing/auth/heartbeat behavior for local Docker use.")


if __name__ == "__main__":
    main()
