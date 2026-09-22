"""Generate JSON, CSV, and Markdown reports from all controlled partition bundles."""
from __future__ import annotations
import argparse
from pathlib import Path
from carbon_fl_xgboost.controlled_partition_report import build_controlled_partition_report, write_controlled_partition_report

parser = argparse.ArgumentParser()
parser.add_argument("--bundle", type=Path, action="append", required=True,
    help="Repeat for all 20 seed/partition-family bundles.")
parser.add_argument("--output-directory", type=Path, required=True)
args = parser.parse_args()
frame = build_controlled_partition_report(args.bundle)
for name, path in write_controlled_partition_report(frame, args.output_directory).items(): print(f"{name}: {path}")
