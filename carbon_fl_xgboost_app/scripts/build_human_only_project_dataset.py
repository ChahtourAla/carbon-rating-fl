"""Build the versioned human-only project dataset without overwriting prior outputs."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT / "Full_process"))
from human_only_project_dataset import build_human_only_dataset, write_human_only_dataset


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--version", required=True)
    parser.add_argument("--config", type=Path, default=None)
    parser.add_argument("--output-root", type=Path, default=REPO_ROOT / "derived_data" / "human_only_project_datasets")
    args = parser.parse_args()
    if Path(args.version).name != args.version or args.version in {".", ".."}:
        print("ERROR: --version must be one safe directory name", file=sys.stderr)
        return 1
    try:
        result = build_human_only_dataset(
            REPO_ROOT, args.config.resolve() if args.config else REPO_ROOT / "configs" / "human_only_project_dataset_v1.json"
        )
        paths = write_human_only_dataset(result, args.output_root.resolve() / args.version)
    except (FileNotFoundError, FileExistsError, ValueError) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1
    for path in paths.values():
        print(f"Created {path}")
    print(f"Summary: {result['summary']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
