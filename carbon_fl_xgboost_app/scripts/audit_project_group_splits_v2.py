"""Audit every approved project-group split and write reports before failing."""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT / "Full_process"))
from project_group_split_audit import audit_repository_splits, write_audit_reports


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, default=REPO_ROOT / "configs/project_group_split_audit_v2.json")
    parser.add_argument("--version", required=True)
    args = parser.parse_args()
    if Path(args.version).name != args.version or args.version in {".", ".."}:
        print("ERROR: unsafe version name", file=sys.stderr); return 1
    try:
        result = audit_repository_splits(REPO_ROOT, args.config.resolve())
        paths = write_audit_reports(result, REPO_ROOT / result["config"]["output_root"] / args.version)
    except (FileNotFoundError, FileExistsError, ValueError) as exc:
        print(f"ERROR: {exc}", file=sys.stderr); return 1
    for path in paths: print(path)
    if result["status"] != "pass":
        print("ERROR: one or more split audits failed; inspect generated reports", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
