"""Generate or verify the approved human-only dataset manifest."""
from __future__ import annotations

import argparse
from pathlib import Path

from carbon_fl_xgboost.frozen_dataset_manifest import (
    FrozenManifestError, FrozenManifestVerificationError,
    build_frozen_manifest, load_spec, verify_frozen_manifest, write_frozen_manifest,
)

REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_SPEC = REPO_ROOT / "configs/human_only_dataset_manifest_v2.json"


def main() -> int:
    parser = argparse.ArgumentParser()
    commands = parser.add_subparsers(dest="command", required=True)
    generate = commands.add_parser("generate")
    generate.add_argument("--spec", type=Path, default=DEFAULT_SPEC)
    generate.add_argument("--version", default=None)
    verify = commands.add_parser("verify")
    verify.add_argument("--manifest", type=Path, required=True)
    args = parser.parse_args()
    try:
        if args.command == "generate":
            spec_path = args.spec.resolve()
            spec = load_spec(spec_path)
            version = args.version or spec["manifest_version"]
            if Path(version).name != version or version in {".", ".."}:
                raise FrozenManifestError("version must be one safe directory name")
            destination = REPO_ROOT / spec["output_root"] / version
            paths = write_frozen_manifest(build_frozen_manifest(REPO_ROOT, spec_path), destination)
            print("\n".join(str(path) for path in paths))
        else:
            verify_frozen_manifest(REPO_ROOT, args.manifest.resolve())
            print(f"PASS: {args.manifest.resolve()}")
    except (FileNotFoundError, FileExistsError, FrozenManifestError, FrozenManifestVerificationError) as exc:
        print(f"ERROR: {exc}")
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
