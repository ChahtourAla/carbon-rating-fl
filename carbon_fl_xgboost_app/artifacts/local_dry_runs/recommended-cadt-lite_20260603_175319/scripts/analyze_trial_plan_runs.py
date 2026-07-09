"""Build reusable analysis tables from fixed-plan FL run folders."""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd


def _read_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def _read_report(path: Path) -> dict[str, Any]:
    if not path.exists():
        return {
            "report_present": False,
            "report_best_val_f1_macro": np.nan,
            "report_final_test_f1_macro": np.nan,
            "report_val_test_gap_f1_macro": np.nan,
            "report_trials_completed": np.nan,
            "report_successful_trials": np.nan,
        }

    text = path.read_text(encoding="utf-8")

    def extract(pattern: str) -> float:
        match = re.search(pattern, text)
        return float(match.group(1)) if match else float("nan")

    return {
        "report_present": True,
        "report_best_val_f1_macro": extract(r"Best validation F1-macro:\s*`([0-9.]+)`"),
        "report_final_test_f1_macro": extract(r"Final human-only test F1-macro:\s*`([0-9.]+)`"),
        "report_val_test_gap_f1_macro": extract(r"Validation-test F1 gap:\s*`([0-9.\-]+)`"),
        "report_trials_completed": extract(r"Trials completed:\s*`([0-9.]+)`"),
        "report_successful_trials": extract(r"Successful trials:\s*`([0-9.]+)`"),
    }


def _parse_run_name(run_name: str) -> dict[str, Any]:
    lowered = run_name.lower()
    node_match = re.search(r"_(\d+)_node(?:s)?(?:_|$)", lowered)
    node_count = int(node_match.group(1)) if node_match else None
    return {
        "run_name": run_name,
        "mode_from_name": (
            "agency"
            if lowered.startswith("agency_")
            else "dirichlet"
            if lowered.startswith("dirichlet_")
            else "iid"
            if lowered.startswith("iid_")
            else "unknown"
        ),
        "node_count_from_name": node_count,
        "is_smoke_run": "smoke" in lowered,
        "refinement_used_from_name": "refine" in lowered,
        "cadt_lite_from_name": "cadt_lite" in lowered,
        "cadt_from_name": "cadt" in lowered,
    }


def _first_non_null(values: list[Any]) -> Any:
    for value in values:
        if value is None:
            continue
        if isinstance(value, float) and np.isnan(value):
            continue
        return value
    return None


def _as_float(value: Any) -> float:
    try:
        return float(value)
    except (TypeError, ValueError):
        return float("nan")


def _as_int(value: Any) -> int | None:
    try:
        return int(float(value))
    except (TypeError, ValueError):
        return None


def _extract_active_agencies(best_run: dict[str, Any], summary_df: pd.DataFrame) -> str:
    candidates: list[Any] = [best_run.get("cfg_active-agencies")]
    if "cfg_active-agencies" in summary_df.columns and not summary_df.empty:
        candidates.append(summary_df["cfg_active-agencies"].dropna().iloc[0] if summary_df["cfg_active-agencies"].notna().any() else None)
    value = _first_non_null(candidates)
    if value is None:
        return ""
    return str(value)


def _has_cadt_lite_controls(best_run: dict[str, Any], summary_df: pd.DataFrame) -> bool:
    if any(str(key).startswith("cfg_data.") for key in best_run):
        return True
    return any(str(column).startswith("cfg_data.") for column in summary_df.columns)


def _build_run_metadata(run_dir: Path, summary_df: pd.DataFrame, best_run: dict[str, Any], report_info: dict[str, Any]) -> dict[str, Any]:
    name_meta = _parse_run_name(run_dir.name)
    active_agencies = _extract_active_agencies(best_run, summary_df)
    mode = _first_non_null([best_run.get("cfg_partition-type"), summary_df.get("cfg_partition-type", pd.Series(dtype=object)).dropna().iloc[0] if "cfg_partition-type" in summary_df.columns and summary_df["cfg_partition-type"].notna().any() else None, name_meta["mode_from_name"]])
    node_count = _first_non_null([best_run.get("num_supernodes"), summary_df.get("num_supernodes", pd.Series(dtype=float)).dropna().iloc[0] if "num_supernodes" in summary_df.columns and summary_df["num_supernodes"].notna().any() else None, name_meta["node_count_from_name"]])
    cadt_lite_used = bool(name_meta["cadt_lite_from_name"] or _has_cadt_lite_controls(best_run, summary_df))
    cadt_used = bool(
        "cadt" in active_agencies.lower()
        or name_meta["cadt_from_name"]
        or cadt_lite_used
    )
    return {
        "run_name": run_dir.name,
        "run_folder_path": run_dir.as_posix(),
        "run_folder_relative": run_dir.relative_to(run_dir.parents[1]).as_posix(),
        "mode": str(mode),
        "node_count": _as_int(node_count),
        "active_agencies": active_agencies,
        "cadt_used": cadt_used,
        "cadt_lite_used": cadt_lite_used,
        "refinement_used": bool(name_meta["refinement_used_from_name"]),
        "is_smoke_run": bool(name_meta["is_smoke_run"]),
        "report_path": (run_dir / "report.md").as_posix() if (run_dir / "report.md").exists() else "",
        **report_info,
    }


def _build_combined_rows(run_dir: Path, summary_df: pd.DataFrame, run_meta: dict[str, Any]) -> pd.DataFrame:
    combined = summary_df.copy()
    for key, value in run_meta.items():
        combined[key] = value
    return combined


def _build_best_run_row(run_dir: Path, best_run: dict[str, Any], summary_df: pd.DataFrame, run_meta: dict[str, Any]) -> dict[str, Any]:
    row = dict(run_meta)
    row.update(
        {
            "summary_path": (run_dir / "summary.csv").as_posix(),
            "best_run_path": (run_dir / "best_run.json").as_posix(),
            "trial_count": int(len(summary_df)),
            "successful_trial_count": int((summary_df.get("status") == "ok").sum()) if "status" in summary_df.columns else None,
            "selected_trial_id": _as_int(best_run.get("trial_id")),
            "best_round": _as_float(best_run.get("best_round")),
            "best_val_accuracy": _as_float(best_run.get("best_val_accuracy")),
            "best_val_f1_macro": _as_float(best_run.get("best_val_f1_macro")),
            "best_val_f1_weighted": _as_float(best_run.get("best_val_f1_weighted")),
            "final_test_accuracy": _as_float(best_run.get("final_test_accuracy")),
            "final_test_f1_macro": _as_float(best_run.get("final_test_f1_macro")),
            "final_test_f1_weighted": _as_float(best_run.get("final_test_f1_weighted")),
            "val_test_gap_accuracy": _as_float(best_run.get("val_test_gap_accuracy")),
            "val_test_gap_f1_macro": _as_float(best_run.get("val_test_gap_f1_macro")),
            "rounds_completed": _as_float(best_run.get("rounds_completed")),
        }
    )
    for key, value in best_run.items():
        row[f"best_{key}"] = value
    return row


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--project-root", type=Path, default=Path(__file__).resolve().parents[1])
    parser.add_argument("--runs-dir", type=Path, default=None)
    parser.add_argument("--out-dir", type=Path, default=None)
    args = parser.parse_args()

    project_root = args.project_root.resolve()
    runs_dir = (args.runs_dir.resolve() if args.runs_dir else project_root / "artifacts" / "trial_plan_runs")
    out_dir = (args.out_dir.resolve() if args.out_dir else project_root / "artifacts" / "analysis_v1")
    out_dir.mkdir(parents=True, exist_ok=True)

    combined_frames: list[pd.DataFrame] = []
    best_rows: list[dict[str, Any]] = []

    run_dirs = sorted([path for path in runs_dir.iterdir() if path.is_dir()]) if runs_dir.exists() else []
    for run_dir in run_dirs:
        summary_path = run_dir / "summary.csv"
        best_run_path = run_dir / "best_run.json"
        report_path = run_dir / "report.md"
        if not summary_path.exists() or not best_run_path.exists():
            continue

        summary_df = pd.read_csv(summary_path)
        best_run = _read_json(best_run_path)
        report_info = _read_report(report_path)
        run_meta = _build_run_metadata(run_dir, summary_df, best_run, report_info)

        combined_frames.append(_build_combined_rows(run_dir, summary_df, run_meta))
        best_rows.append(_build_best_run_row(run_dir, best_run, summary_df, run_meta))

    if combined_frames:
        combined_df = pd.concat(combined_frames, ignore_index=True, sort=False)
        combined_df = combined_df.sort_values(
            ["mode", "node_count", "run_name", "status", "best_val_f1_macro"],
            ascending=[True, True, True, True, False],
            na_position="last",
        )
    else:
        combined_df = pd.DataFrame()

    best_df = pd.DataFrame(best_rows)
    if not best_df.empty:
        best_df = best_df.sort_values(
            ["mode", "node_count", "best_val_f1_macro", "final_test_f1_macro"],
            ascending=[True, True, False, False],
            na_position="last",
        )

    combined_path = out_dir / "combined_trial_runs.csv"
    best_path = out_dir / "best_runs_summary.csv"
    combined_df.to_csv(combined_path, index=False)
    best_df.to_csv(best_path, index=False)

    print(f"Saved combined trial rows to {combined_path}")
    print(f"Saved best-run summary rows to {best_path}")
    print(f"Run folders processed: {len(best_rows)}")


if __name__ == "__main__":
    main()
