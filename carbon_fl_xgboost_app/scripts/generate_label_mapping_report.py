"""Generate deterministic JSON, CSV, and Markdown label-mapping reports."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT / "Full_process"))

from label_mapping_report import build_label_mapping_report, write_label_mapping_report


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--version", required=True, help="New report directory name.")
    parser.add_argument("--output-root", type=Path, default=REPO_ROOT / "metadata" / "label_mapping_reports")
    args = parser.parse_args()
    if Path(args.version).name != args.version or args.version in {".", ".."}:
        print("ERROR: --version must be one safe directory name", file=sys.stderr)
        return 1
    try:
        report = build_label_mapping_report(repo_root=REPO_ROOT)
        paths = write_label_mapping_report(report, args.output_root.resolve() / args.version)
    except (FileNotFoundError, FileExistsError, ValueError) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1
    for path in paths.values():
        print(f"Created {path}")
    if report["total_unmapped_rows"]:
        print(f"ERROR: report contains {report['total_unmapped_rows']} unmapped rows", file=sys.stderr)
        return 2
    print("PASS: all observed selected ratings are explicitly mapped or intentionally excluded")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
