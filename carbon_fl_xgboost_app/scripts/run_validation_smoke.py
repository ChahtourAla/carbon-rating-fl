#!/usr/bin/env python
from __future__ import annotations

import argparse
from datetime import datetime, timezone
from pathlib import Path

from carbon_fl_xgboost.feature_schema import REPO_ROOT
from carbon_fl_xgboost.validation_smoke import load_smoke_config, run_validation_smoke


def main() -> None:
    parser = argparse.ArgumentParser(description="Run seed-42 validation-only smoke checks.")
    parser.add_argument(
        "--config",
        type=Path,
        default=REPO_ROOT / "configs/validation_smoke_seed42_v1.json",
    )
    parser.add_argument("--output-dir", type=Path)
    args = parser.parse_args()
    config = load_smoke_config(args.config.resolve())
    if args.output_dir is None:
        stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
        output = REPO_ROOT / config["output_root"] / f"seed_42_{stamp}"
    else:
        output = args.output_dir.resolve()
    print(run_validation_smoke(args.config.resolve(), REPO_ROOT, output))


if __name__ == "__main__":
    main()
