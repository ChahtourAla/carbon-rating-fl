"""Generate versioned deterministic project-group split registries."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT / "Full_process"))
from project_group_splits import build_repository_splits, write_split_outputs


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--version", required=True)
    parser.add_argument("--config", type=Path, default=None)
    parser.add_argument("--output-root", type=Path, default=REPO_ROOT / "derived_data" / "project_group_splits")
    args = parser.parse_args()
    if Path(args.version).name != args.version or args.version in {".", ".."}:
        print("ERROR: --version must be one safe directory name", file=sys.stderr)
        return 1
    try:
        result = build_repository_splits(REPO_ROOT, args.config.resolve() if args.config else REPO_ROOT / "configs/project_group_splits_v1.json")
        paths = write_split_outputs(result, args.output_root.resolve() / args.version)
    except (FileNotFoundError, FileExistsError, ValueError) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1
    for path in paths.values():
        print(f"Created {path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
