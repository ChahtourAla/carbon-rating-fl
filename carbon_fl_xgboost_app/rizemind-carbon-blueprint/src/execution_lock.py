"""Cross-process launcher lock, shared by legacy and campaign entry points."""

import contextlib
import os
import threading
from pathlib import Path

_depth = threading.local()
_mutex = threading.RLock()


@contextlib.contextmanager
def execution_lock():
    with _mutex:
        if getattr(_depth, "active", False):
            yield
            return
        path = Path(__file__).resolve().parents[1] / "artifacts" / ".execution.lock"
        path.parent.mkdir(exist_ok=True)
        with path.open("a+b") as handle:
            handle.seek(0, 2)
            if not handle.tell():
                handle.write(b"0")
                handle.flush()
            handle.seek(0)
            try:
                if os.name == "nt":
                    import msvcrt

                    msvcrt.locking(handle.fileno(), msvcrt.LK_NBLCK, 1)
                else:
                    import fcntl

                    fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except OSError:
                raise RuntimeError(
                    "Another experiment/recovery launcher holds the execution lock"
                ) from None
            _depth.active = True
            try:
                yield
            finally:
                _depth.active = False
                handle.seek(0)
                if os.name == "nt":
                    msvcrt.locking(handle.fileno(), msvcrt.LK_UNLCK, 1)
                else:
                    fcntl.flock(handle, fcntl.LOCK_UN)
