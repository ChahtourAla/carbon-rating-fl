"""Generate a non-mutating audit of the current project matcher."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT / "Full_process"))

from project_matching_audit import build_matching_audit, write_matching_audit


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--version", required=True)
    parser.add_argument("--output-root", type=Path, default=REPO_ROOT / "metadata" / "project_matching_audits")
    args = parser.parse_args()
    if Path(args.version).name != args.version or args.version in {".", ".."}:
        print("ERROR: --version must be one safe directory name", file=sys.stderr)
        return 1
    try:
        report = build_matching_audit(REPO_ROOT)
        paths = write_matching_audit(report, args.output_root.resolve() / args.version)
    except (FileNotFoundError, FileExistsError, ValueError) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1
    for path in paths.values():
        print(f"Created {path}")
    print("PASS: audit mirrors current matching behavior; no matching outputs were changed")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
