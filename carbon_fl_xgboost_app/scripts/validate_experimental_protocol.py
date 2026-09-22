"""Validate an experimental protocol without running an experiment."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from carbon_fl_xgboost.experimental_protocol import ProtocolError, load_and_validate_protocol

REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_PROTOCOL = REPO_ROOT / "configs" / "experimental_protocol_v1.json"


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--protocol", type=Path, default=DEFAULT_PROTOCOL)
    args = parser.parse_args()
    try:
        protocol = load_and_validate_protocol(args.protocol.resolve(), repo_root=REPO_ROOT)
    except ProtocolError as exc:
        print(f"INVALID: {exc}", file=sys.stderr)
        return 1
    print(f"VALID: {protocol['protocol_id']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
