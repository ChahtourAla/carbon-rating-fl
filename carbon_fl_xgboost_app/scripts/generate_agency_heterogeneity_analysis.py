"""Generate versioned agency-heterogeneity raw tables, report, and plots."""
from __future__ import annotations

import argparse
from pathlib import Path

from carbon_fl_xgboost.agency_heterogeneity import generate


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--repo-root", type=Path, default=Path(__file__).resolve().parents[2])
    parser.add_argument("--config", type=Path, default=None)
    parser.add_argument("--output-dir", type=Path, default=None)
    args = parser.parse_args()
    root = args.repo_root.resolve()
    config = args.config.resolve() if args.config else root / "configs/agency_heterogeneity_analysis_v1.json"
    destination = generate(root, config, args.output_dir.resolve() if args.output_dir else None)
    print(destination)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
