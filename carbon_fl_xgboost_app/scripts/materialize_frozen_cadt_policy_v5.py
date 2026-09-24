"""Materialize the already-selected v5 CADT policy for reporting-only studies.

This does not select thresholds. It verifies and resolves the immutable v5
threshold-selection artifact through the existing policy implementation.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from carbon_fl_xgboost.cadt_ablations import resolve_cadt_ablation_policy


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--selection", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    if args.output.exists():
        raise FileExistsError(f"Refusing to overwrite frozen CADT policy: {args.output}")
    selection = json.loads(args.selection.read_text(encoding="utf-8"))
    if selection.get("selection_source") != "human_validation_only":
        raise ValueError("Threshold selection was not produced from human validation only")
    if selection.get("final_test_accessed") is not False:
        raise ValueError("Threshold selection must record final_test_accessed=false")

    resolved = resolve_cadt_ablation_policy(
        "final_confidence_reliability_aware",
        selected_thresholds=selection["selected_thresholds"],
        selection_source="human_validation_only",
    )
    resolved.update(
        {
            "schema_version": "frozen_cadt_policy_v5",
            "selected_candidate_id": selection["selected_candidate_id"],
            "threshold_selection_artifact": str(args.selection.resolve()),
            "selection_source": "human_validation_only",
            "final_test_accessed": False,
        }
    )
    args.output.parent.mkdir(parents=True, exist_ok=False)
    args.output.write_text(
        json.dumps(resolved, indent=2, sort_keys=True, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    print(args.output.resolve())


if __name__ == "__main__":
    main()
