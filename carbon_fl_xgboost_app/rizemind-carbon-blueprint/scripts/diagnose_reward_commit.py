"""Filesystem-only Windows rename probes. No training, models or live-run writes.

Every probe owns its temporary directory. Results are observations, not proof of
the cause of a past failure. This does not change the evidence commit algorithm.
"""

import argparse
import ctypes
import hashlib
import json
import os
import tempfile
from contextlib import contextmanager
from pathlib import Path


def inventory(root):
    return {
        p.relative_to(root).as_posix(): hashlib.sha256(p.read_bytes()).hexdigest()
        for p in sorted(root.rglob("*"))
        if p.is_file()
    }


@contextmanager
def deny_delete_handle(path, *, directory=False):
    """Deliberately deny FILE_SHARE_DELETE in a disposable Windows fixture."""
    if os.name != "nt":
        raise RuntimeError("Windows handle probe unavailable")
    from ctypes import wintypes

    kernel = ctypes.WinDLL("kernel32", use_last_error=True)
    create = kernel.CreateFileW
    create.argtypes = (
        wintypes.LPCWSTR,
        wintypes.DWORD,
        wintypes.DWORD,
        ctypes.c_void_p,
        wintypes.DWORD,
        wintypes.DWORD,
        wintypes.HANDLE,
    )
    create.restype = wintypes.HANDLE
    close = kernel.CloseHandle
    close.argtypes = (wintypes.HANDLE,)
    close.restype = wintypes.BOOL
    handle = create(
        str(path), 0x80000000, 3, None, 3, 0x02000000 if directory else 0x80, None
    )
    if handle == ctypes.c_void_p(-1).value:
        raise ctypes.WinError(ctypes.get_last_error())
    try:
        yield
    finally:
        if not close(handle):
            raise ctypes.WinError(ctypes.get_last_error())


def probe(parent, case):
    """Call the same os.rename used by _RoundCapture.commit, once per probe."""
    with tempfile.TemporaryDirectory(prefix="commit_probe_", dir=parent) as temporary:
        root = Path(temporary)
        source, destination = (
            root / ".staging/round_000004",
            root / "rounds/round_000004",
        )
        source.mkdir(parents=True)
        destination.parent.mkdir()
        (source / "model.json").write_text('{"synthetic":true}', encoding="utf-8")
        (source / "manifest.json").write_text('{"fixture_only":true}', encoding="utf-8")
        if case in (
            "empty_destination",
            "nonempty_destination",
            "conflicting_destination",
        ):
            destination.mkdir()
        if case in ("nonempty_destination", "conflicting_destination"):
            (destination / "manifest.json").write_text(
                "original finalized fixture", encoding="utf-8"
            )
        before_source, before_destination = inventory(source), inventory(destination)
        outcome = {
            "case": case,
            "operation": "os.rename(directory, directory)",
            "same_device": source.stat().st_dev == destination.parent.stat().st_dev,
            "destination_existed": destination.exists(),
            "fixture_only": True,
        }

        def attempt():
            try:
                os.rename(source, destination)
                outcome.update(success=True, exception=None, winerror=None, errno=None)
            except OSError as exc:
                outcome.update(
                    success=False,
                    exception=type(exc).__name__,
                    winerror=getattr(exc, "winerror", None),
                    errno=exc.errno,
                )

        if case == "closed_file":
            with (source / "model.json").open("rb") as stream:
                stream.read()
            attempt()
        elif case == "open_python_file":
            with (source / "model.json").open("rb"):
                attempt()
        elif case in ("locked_file", "locked_directory"):
            with deny_delete_handle(
                source if case == "locked_directory" else source / "model.json",
                directory=case == "locked_directory",
            ):
                attempt()
        elif case == "injected_permission_denied":
            from unittest.mock import patch

            error = PermissionError(13, "isolated fault injection")
            with patch("os.rename", side_effect=error):
                attempt()
        else:
            attempt()
        outcome["source_preserved"] = (
            source.is_dir() and inventory(source) == before_source
        )
        outcome["existing_destination_preserved"] = (
            not outcome["destination_existed"]
            or inventory(destination) == before_destination
        )
        outcome["final_manifest_visible"] = (destination / "manifest.json").is_file()
        outcome["finalized_copy_matches"] = (
            destination.is_dir() and inventory(destination) == before_source
        )
        if outcome["success"]:
            # Same commit object cannot retry after its source was moved. No
            # idempotent commit API is promised; duplicate evidence is rejected.
            try:
                os.rename(source, destination)
            except OSError as exc:
                outcome["second_commit_exception"] = type(exc).__name__
            outcome["second_commit_preserved_final"] = (
                inventory(destination) == before_source
            )
        return outcome


CASES = (
    "absent_destination",
    "closed_file",
    "open_python_file",
    "locked_file",
    "locked_directory",
    "empty_destination",
    "nonempty_destination",
    "conflicting_destination",
    "injected_permission_denied",
)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists() or not args.output.parent.is_dir():
        parser.error("use a new report file in an existing diagnostic directory")
    results = [probe(args.output.parent, case) for case in CASES]
    with args.output.open("x", encoding="utf-8") as stream:
        json.dump({"platform": os.name, "probes": results}, stream, indent=2)
    for result in results:
        print(result)


if __name__ == "__main__":
    main()
