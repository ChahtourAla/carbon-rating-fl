"""Audit configured legacy split families without modifying them."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT / "Full_process"))
from split_integrity import audit_configured_families, write_audit_report


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--version", required=True)
    parser.add_argument("--output-root", type=Path, default=REPO_ROOT / "metadata" / "split_integrity_reports")
    args = parser.parse_args()
    if Path(args.version).name != args.version or args.version in {".", ".."}:
        print("ERROR: --version must be one safe directory name", file=sys.stderr); return 1
    try:
        report = audit_configured_families(REPO_ROOT)
        paths = write_audit_report(report, args.output_root.resolve() / args.version)
    except (FileNotFoundError, FileExistsError, ValueError) as exc:
        print(f"ERROR: {exc}", file=sys.stderr); return 1
    for path in paths.values(): print(f"Created {path}")
    print(f"Summary: {report['summary']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
