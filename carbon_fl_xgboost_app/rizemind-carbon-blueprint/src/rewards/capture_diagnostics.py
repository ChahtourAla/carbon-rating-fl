"""Opt-in application-owned stream tracing outside immutable evidence.

This observes only explicitly instrumented Python helpers. It cannot enumerate
native-library handles or handles owned by another process. No retries or repairs.
"""

import json
import os
import threading
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass
from pathlib import Path

from .local_filesystem import native_path
from .schema import require

_ACTIVE = ContextVar("reward_capture_diagnostics", default=None)


@dataclass(frozen=True, slots=True)
class CaptureDiagnosticsConfig:
    directory: Path


class _Trace:
    def __init__(self, configuration, root, identity):
        self.root = Path(root).resolve()
        self.directory = Path(configuration.directory).absolute()
        require(
            not str(configuration.directory).startswith(("\\\\", "//")),
            "local diagnostics only",
        )
        require(not self.directory.exists(), "diagnostic directory must be fresh")
        require(".." not in self.directory.parts, "diagnostic path traversal")
        require(
            not any(
                p.is_symlink() or p.is_junction()
                for p in (self.directory, *self.directory.parents)
            ),
            "diagnostic links refused",
        )
        self.directory = self.directory.resolve()
        project = Path(__file__).resolve().parents[2]
        require(
            not any(
                self.directory.is_relative_to(project / name)
                for name in (
                    "artifacts",
                    "src",
                    "tests",
                    "data",
                    "reward_configs",
                    ".venv",
                    ".git",
                )
            ),
            "diagnostic directory overlaps protected project files",
        )
        require(
            not any((p / "run_manifest.json").exists() for p in self.directory.parents),
            "diagnostics cannot be placed inside an existing evidence run",
        )
        require(
            not self.directory.is_relative_to(self.root)
            and not self.root.is_relative_to(self.directory),
            "diagnostics overlap evidence",
        )
        self.directory.mkdir(exist_ok=False)
        self.run_id = identity.run_id
        self.identity = identity
        self.open_handles = {}
        self.sequence = 0
        self.handle_sequence = 0

    def relative(self, path):
        path = Path(path).resolve()
        return (
            path.relative_to(self.root).as_posix()
            if path.is_relative_to(self.root)
            else None
        )

    def emit(self, event, **details):
        self.sequence += 1
        row = dict(
            schema_version="capture_handle_trace_v1",
            sequence=self.sequence,
            run_id=self.run_id,
            event=event,
            **details,
        )
        # This stream is deliberately outside tracking and closes after each row.
        with (self.directory / "events.jsonl").open("a", encoding="utf-8") as stream:
            stream.write(json.dumps(row, sort_keys=True, allow_nan=False) + "\n")
            stream.flush()
            os.fsync(stream.fileno())


@contextmanager
def diagnostic_session(configuration, root, identity, *, bundle_root=None):
    if configuration is None:
        yield
        return
    require(
        type(configuration) is CaptureDiagnosticsConfig,
        "explicit diagnostics configuration required",
    )
    if bundle_root is not None:
        folder, bundle = (
            Path(configuration.directory).resolve(),
            Path(bundle_root).resolve(),
        )
        require(
            not folder.is_relative_to(bundle) and not bundle.is_relative_to(folder),
            "diagnostics overlap frozen inputs",
        )
    require(_ACTIVE.get() is None, "nested diagnostic sessions are unsupported")
    trace = _Trace(configuration, root, identity)
    token = _ACTIVE.set(trace)
    try:
        trace.emit(
            "session_start",
            scope=identity.scope.value,
            limitation="instrumented Python evidence helpers only; external/native handles unknown",
        )
        yield
    except BaseException as exc:
        trace.emit(
            "session_failed",
            exception_type=type(exc).__name__,
            winerror=getattr(exc, "winerror", None),
            errno=getattr(exc, "errno", None),
        )
        raise
    finally:
        try:
            trace.emit(
                "session_end", known_open_handles=list(trace.open_handles.values())
            )
        finally:
            _ACTIVE.reset(token)


@contextmanager
def evidence_file(path, mode, owner):
    trace = _ACTIVE.get()
    relative = None if trace is None else trace.relative(path)
    handle = None
    identifier = None
    try:
        with native_path(path).open(mode) as handle:
            if relative is not None:
                trace.handle_sequence += 1
                identifier = trace.handle_sequence
                details = dict(
                    handle_id=identifier,
                    path=relative,
                    owner=owner,
                    mode=mode,
                    thread_id=threading.get_ident(),
                )
                trace.open_handles[identifier] = details
                trace.emit("file_open", **details)
            yield handle
    finally:
        if identifier is not None:
            details = trace.open_handles.pop(identifier)
            if not handle.closed:
                trace.open_handles[identifier] = details
            trace.emit("file_closed", **details, closed=handle.closed)


def evidence_read_bytes(path, owner="evidence verification"):
    trace = _ACTIVE.get()
    if trace is None or trace.relative(path) is None:
        return native_path(path).read_bytes()
    with evidence_file(path, "rb", owner) as stream:
        return stream.read()


def _file_count(folder):
    if not native_path(folder).exists():
        return 0
    children, count = [], 0
    with os.scandir(native_path(folder, recursive=True)) as entries:
        for entry in entries:
            if entry.is_dir(follow_symlinks=False):
                children.append(Path(entry.path))
            elif entry.is_file(follow_symlinks=False):
                count += 1
    return count + sum(_file_count(child) for child in children)


def commit_event(event, capture, destination, manifest_reference, error=None):
    trace = _ACTIVE.get()
    if trace is None:
        return
    trace.emit(
        event,
        round_id=capture.round_id,
        operation="os.rename",
        stage=trace.relative(capture.stage),
        destination=trace.relative(destination),
        stage_exists=native_path(capture.stage).is_dir(),
        destination_exists=native_path(destination).exists(),
        stage_file_count=_file_count(capture.stage),
        expected_manifest={
            "path": manifest_reference.path,
            "sha256": manifest_reference.sha256,
        },
        known_open_handles=list(trace.open_handles.values()),
        instrumented_handles_closed=not trace.open_handles,
        exception_type=None if error is None else type(error).__name__,
        winerror=None if error is None else getattr(error, "winerror", None),
        errno=None if error is None else getattr(error, "errno", None),
        recovery="no automatic resume or retry",
        allocation_finalized=False,
    )
