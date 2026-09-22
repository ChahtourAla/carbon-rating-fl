"""Select by validation metrics only and write an immutable frozen configuration artifact."""

from __future__ import annotations

import argparse
from pathlib import Path

from carbon_fl_xgboost.development_workflow import freeze_configuration


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tuning-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    artifact = freeze_configuration(args.tuning_dir.resolve(), args.output_dir.resolve())
    print(f"Created {artifact}")
    return 0


if __name__ == "__main__": raise SystemExit(main())
