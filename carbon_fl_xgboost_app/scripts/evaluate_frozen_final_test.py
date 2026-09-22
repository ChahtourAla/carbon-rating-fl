"""Evaluate one frozen model on the final test set and log the access."""

from __future__ import annotations

import argparse
import json
from datetime import datetime, timezone
from pathlib import Path

import xgboost as xgb

from carbon_fl_xgboost.development_workflow import REPO_ROOT, validate_frozen_artifact
from carbon_fl_xgboost.task import ensure_num_class, evaluate_booster, load_global_test, replace_keys, unflatten_dict


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--frozen-config", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    frozen_path = args.frozen_config.resolve()
    output_dir = args.output_dir.resolve()
    if output_dir.exists():
        raise FileExistsError(f"Refusing to overwrite final-test output directory: {output_dir}")
    artifact = validate_frozen_artifact(frozen_path)
    run_config = artifact["trial_config"]["run_config"]
    partition_type = str(run_config.get("partition-type", "iid"))
    active_agencies = str(run_config.get("active-agencies", "all"))
    agency_test_scope = str(run_config.get("agency-test-scope", "selected"))
    agency_data_mode = str(run_config.get("agency-data-mode", "default"))
    dtest = load_global_test(partition_type, active_agencies, agency_test_scope, agency_data_mode, frozen_config_path=frozen_path)
    params = replace_keys(unflatten_dict(run_config))["params"]
    num_class = ensure_num_class(params, partition_type=partition_type, agency_data_mode=agency_data_mode)
    model_path = REPO_ROOT / artifact["model_path"]
    booster = xgb.Booster(params=params)
    booster.load_model(str(model_path))
    metrics = evaluate_booster(booster, dtest, num_class=num_class)
    output_dir.mkdir(parents=True, exist_ok=False)
    evaluated_at = datetime.now(timezone.utc).isoformat()
    payload = {"frozen_config": frozen_path.as_posix(), "selected_trial_id": artifact["selected_trial_id"], "evaluated_at_utc": evaluated_at, "metrics": metrics}
    (output_dir / "final_test_metrics.json").write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    (output_dir / "final_test_access_log.json").write_text(json.dumps({"event": "final_test_access", "authorized_by_frozen_artifact": True, "frozen_config": frozen_path.as_posix(), "model_sha256": artifact["model_sha256"], "accessed_at_utc": evaluated_at}, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(f"Created final evaluation in {output_dir}")
    return 0


if __name__ == "__main__": raise SystemExit(main())
