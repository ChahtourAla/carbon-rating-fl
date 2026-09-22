"""Run versioned project matching v2 without overwriting prior outputs."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT / "Full_process"))
from project_matching_v2 import run_matching_policy, write_matching_outputs


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--version", required=True)
    parser.add_argument("--output-root", type=Path, default=REPO_ROOT / "derived_data" / "project_matching")
    args = parser.parse_args()
    if Path(args.version).name != args.version or args.version in {".", ".."}:
        print("ERROR: --version must be one safe directory name", file=sys.stderr); return 1
    try:
        result = run_matching_policy(REPO_ROOT)
        paths = write_matching_outputs(result, args.output_root.resolve() / args.version)
    except (FileNotFoundError, FileExistsError, ValueError) as exc:
        print(f"ERROR: {exc}", file=sys.stderr); return 1
    for path in paths.values(): print(f"Created {path}")
    print(f"Summary: {result['summary']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
