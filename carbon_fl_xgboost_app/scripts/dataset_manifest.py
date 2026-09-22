"""CLI for generating and verifying dataset input manifests."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from carbon_fl_xgboost.dataset_manifest import ManifestError, VerificationError, build_manifest, verify_manifest, write_manifest

REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CATALOG = REPO_ROOT / "configs" / "dataset_inputs_v1.json"
DEFAULT_METADATA_ROOT = REPO_ROOT / "metadata" / "dataset_manifests"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Generate or verify reproducible dataset manifests.")
    commands = parser.add_subparsers(dest="command", required=True)
    generate = commands.add_parser("generate", help="Create a new versioned JSON/CSV manifest snapshot.")
    generate.add_argument("--version", required=True, help="New directory name, for example dataset_inputs_v1.")
    generate.add_argument("--catalog", type=Path, default=DEFAULT_CATALOG)
    generate.add_argument("--metadata-root", type=Path, default=DEFAULT_METADATA_ROOT)
    verify = commands.add_parser("verify", help="Verify current files against a saved JSON manifest.")
    verify.add_argument("--manifest", type=Path, required=True)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    try:
        if args.command == "generate":
            if Path(args.version).name != args.version or args.version in {".", ".."}:
                raise ManifestError("--version must be one safe directory name")
            json_path, csv_path = write_manifest(build_manifest(REPO_ROOT, args.catalog.resolve()), args.metadata_root.resolve() / args.version)
            print(f"Created {json_path}")
            print(f"Created {csv_path}")
        else:
            verify_manifest(REPO_ROOT, args.manifest.resolve())
            print(f"PASS: current inputs match {args.manifest.resolve()}")
    except (FileNotFoundError, FileExistsError, ManifestError, VerificationError) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
