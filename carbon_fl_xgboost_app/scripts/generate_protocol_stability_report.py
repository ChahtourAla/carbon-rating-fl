#!/usr/bin/env python
from __future__ import annotations

import argparse
from pathlib import Path

from carbon_fl_xgboost.feature_schema import REPO_ROOT
from carbon_fl_xgboost.protocol_stability import build_stability_report, write_stability_report


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--config", type=Path,
        default=REPO_ROOT / "configs/protocol_stability_report_v2.json",
    )
    parser.add_argument("--version", default="protocol_stability_report_v2")
    args = parser.parse_args()
    if Path(args.version).name != args.version or args.version in {".", ".."}:
        raise ValueError("Unsafe report version")
    config = __import__("json").loads(args.config.read_text(encoding="utf-8"))
    report = build_stability_report(REPO_ROOT, args.config.resolve())
    output = REPO_ROOT / config["output_root"] / args.version
    for path in write_stability_report(report, output):
        print(path)


if __name__ == "__main__":
    main()
