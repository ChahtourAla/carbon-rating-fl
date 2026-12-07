"""Native filesystem spelling only; never serialize extended Windows paths."""

import os
from pathlib import Path


def native_path(value, *, recursive=False):
    """Support long local paths without changing logical evidence references.

    Windows' rename/open APIs can still enforce MAX_PATH despite Python's Unicode
    support. Extended local paths preserve the same filesystem object and atomic
    operation. Path authorization/link checks remain the caller's responsibility.
    """
    path = Path(value)
    if os.name != "nt":
        return path
    raw = str(path.absolute())
    if (len(raw) < 240 and not recursive) or raw.startswith("\\\\?\\"):
        return path
    if raw.startswith("\\\\"):
        return Path("\\\\?\\UNC\\" + raw[2:])
    return Path("\\\\?\\" + raw)


def local_entries(root):
    """Walk using native paths, yielding logical paths without prefix leakage.

    Refuse links before descending; inventories must not silently omit long files.
    """
    root = Path(root)

    def visit(directory, relative):
        with os.scandir(directory) as listing:
            entries = sorted(listing, key=lambda entry: entry.name)
        for entry in entries:
            native = Path(entry.path)
            if native.is_symlink() or native.is_junction():
                raise ValueError("filesystem links refused")
            child = relative / entry.name
            yield root / child
            if entry.is_dir(follow_symlinks=False):
                yield from visit(native, child)

    yield from visit(native_path(root, recursive=True), Path())
