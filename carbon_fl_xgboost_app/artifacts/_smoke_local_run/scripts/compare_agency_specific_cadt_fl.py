"""Compare agency FL run families, including the new agency-specific CADT mode."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import pandas as pd


RESULT_COLUMNS = [
    "comparison_group",
    "run_name",
    "run_folder_relative",
    "plan_file_relative",
    "partition_type",
    "node_count",
    "active_agencies",
    "agency_test_scope",
    "agency_data_mode",
    "agency_nodes_per_agency",
    "plan_trials",
    "successful_trials",
    "best_trial_id",
    "best_round",
    "best_val_accuracy",
    "best_val_f1_macro",
    "final_test_accuracy",
    "final_test_f1_macro",
    "val_test_gap_accuracy",
    "val_test_gap_f1_macro",
    "structurally_comparable",
    "full_fixed_plan_ready",
    "comparison_comment",
]


def _load_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def _relpath(path: Path, root: Path) -> str:
    try:
        return str(path.resolve().relative_to(root.resolve())).replace("\\", "/")
    except Exception:
        return str(path.resolve())


def _run_family_row(
    project_root: Path,
    run_dir: Path,
    comparison_group: str,
    plan_path: Path | None,
    expected_trials: int,
    expected_rounds: int,
) -> dict[str, Any]:
    summary_path = run_dir / "summary.csv"
    best_path = run_dir / "best_run.json"
    if not summary_path.exists():
        raise FileNotFoundError(f"Missing {summary_path}")
    if not best_path.exists():
        raise FileNotFoundError(f"Missing {best_path}")

    summary_df = pd.read_csv(summary_path)
    best = _load_json(best_path)
    plan_payload = _load_json(plan_path) if plan_path and plan_path.exists() else {}
    plan_meta = plan_payload.get("meta", {})

    total_trials = int(plan_meta.get("trials", len(summary_df)))
    successful_trials = int((summary_df.get("status") == "ok").sum()) if "status" in summary_df.columns else 0
    partition_type = str(best.get("cfg_partition-type", best.get("partition-type", ""))).strip().lower()
    active_agencies = str(best.get("cfg_active-agencies", best.get("active-agencies", ""))).strip().lower()
    agency_test_scope = str(best.get("cfg_agency-test-scope", best.get("agency-test-scope", ""))).strip().lower()
    agency_data_mode = str(best.get("cfg_agency-data-mode", best.get("agency-data-mode", "default"))).strip().lower()
    agency_nodes_per_agency = int(best.get("cfg_agency-nodes-per-agency", best.get("agency-nodes-per-agency", 1)))
    rounds = int(best.get("cfg_num-server-rounds", best.get("num-server-rounds", expected_rounds)))
    structurally_comparable = partition_type == "agency" and agency_test_scope == "all" and rounds == expected_rounds
    full_fixed_plan_ready = total_trials == expected_trials and successful_trials == expected_trials

    comment_parts: list[str] = []
    if structurally_comparable:
        comment_parts.append("same agency partition family and human-only evaluation policy")
    else:
        comment_parts.append("check partition type / evaluation scope / rounds")
    if full_fixed_plan_ready:
        comment_parts.append("full fixed-plan run complete")
    else:
        comment_parts.append(
            f"run currently has {successful_trials}/{expected_trials} successful trials for the requested comparison"
        )

    row = {
        "comparison_group": comparison_group,
        "run_name": run_dir.name,
        "run_folder_relative": _relpath(run_dir, project_root),
        "plan_file_relative": _relpath(plan_path, project_root) if plan_path else "",
        "partition_type": partition_type,
        "node_count": int(best.get("num_supernodes", 0)),
        "active_agencies": active_agencies,
        "agency_test_scope": agency_test_scope,
        "agency_data_mode": agency_data_mode,
        "agency_nodes_per_agency": agency_nodes_per_agency,
        "plan_trials": total_trials,
        "successful_trials": successful_trials,
        "best_trial_id": int(best.get("trial_id", -1)),
        "best_round": int(best.get("best_round", -1)),
        "best_val_accuracy": float(best.get("best_val_accuracy", float("nan"))),
        "best_val_f1_macro": float(best.get("best_val_f1_macro", float("nan"))),
        "final_test_accuracy": float(best.get("final_test_accuracy", float("nan"))),
        "final_test_f1_macro": float(best.get("final_test_f1_macro", float("nan"))),
        "val_test_gap_accuracy": float(best.get("val_test_gap_accuracy", float("nan"))),
        "val_test_gap_f1_macro": float(best.get("val_test_gap_f1_macro", float("nan"))),
        "structurally_comparable": bool(structurally_comparable),
        "full_fixed_plan_ready": bool(full_fixed_plan_ready),
        "comparison_comment": "; ".join(comment_parts),
    }
    return row


def _rank_desc(values: pd.Series) -> pd.Series:
    return pd.to_numeric(values, errors="coerce").rank(method="dense", ascending=False).astype("Int64")


def build_outputs(
    project_root: Path,
    out_dir: Path,
    human_only_run: Path,
    human_only_plan: Path | None,
    global_cadt_run: Path,
    global_cadt_plan: Path | None,
    cadt_lite_run: Path,
    cadt_lite_plan: Path | None,
    agency_specific_run: Path,
    agency_specific_plan: Path | None,
    expected_trials: int,
    expected_rounds: int,
) -> tuple[Path, Path, Path]:
    rows = [
        _run_family_row(project_root, human_only_run, "human-only agency mode", human_only_plan, expected_trials, expected_rounds),
        _run_family_row(project_root, global_cadt_run, "old global CADT augmentation mode", global_cadt_plan, expected_trials, expected_rounds),
        _run_family_row(project_root, cadt_lite_run, "current CADT-lite mode", cadt_lite_plan, expected_trials, expected_rounds),
        _run_family_row(project_root, agency_specific_run, "new agency-specific CADT augmentation mode", agency_specific_plan, expected_trials, expected_rounds),
    ]
    results_df = pd.DataFrame(rows)
    results_df = results_df.loc[:, [col for col in RESULT_COLUMNS if col in results_df.columns]].copy()
    results_df = results_df.sort_values(
        ["final_test_f1_macro", "best_val_f1_macro"],
        ascending=[False, False],
        na_position="last",
    ).reset_index(drop=True)

    summary_df = results_df.copy()
    summary_df["rank_by_final_test_f1_macro"] = _rank_desc(summary_df["final_test_f1_macro"])
    summary_df["rank_by_final_test_accuracy"] = _rank_desc(summary_df["final_test_accuracy"])
    summary_df["rank_by_best_val_f1_macro"] = _rank_desc(summary_df["best_val_f1_macro"])
    summary_df["rank_by_best_val_accuracy"] = _rank_desc(summary_df["best_val_accuracy"])
    summary_df["direct_comparison_ready"] = summary_df["structurally_comparable"] & summary_df["full_fixed_plan_ready"]
    summary_df = summary_df.sort_values(
        ["rank_by_final_test_f1_macro", "rank_by_final_test_accuracy"],
        ascending=[True, True],
        na_position="last",
    ).reset_index(drop=True)

    all_structural = bool(results_df["structurally_comparable"].all())
    all_full = bool(results_df["full_fixed_plan_ready"].all())
    notes_lines = [
        "# Agency-Specific CADT FL Comparison",
        "",
        "## What This Comparison Covers",
        "",
        "- human-only agency mode",
        "- old global CADT augmentation mode",
        "- current CADT-lite mode",
        "- new agency-specific CADT augmentation mode",
        "",
        "## Metric Policy",
        "",
        "- model selection uses validation metrics only",
        "- final test metrics remain human-only",
        "- the same run summary fields are used across all compared modes",
        "",
        "## Fairness Status",
        "",
        f"- structurally comparable across the selected runs: `{all_structural}`",
        f"- all runs completed the requested `{expected_trials}`-trial fixed plan: `{all_full}`",
    ]
    if not all_full:
        notes_lines.extend(
            [
                "",
                "## Important Note",
                "",
                "- The comparison files were generated successfully, but at least one selected run is not yet a full fixed-plan run.",
                "- This is still useful for workflow verification.",
                "- For the final research comparison, rerun the incomplete mode(s) with the full fixed-plan commands below.",
            ]
        )
    notes_lines.extend(
        [
            "",
            "## Output Files",
            "",
            f"- `{_relpath(out_dir / 'fl_agency_specific_cadt_results_v1.csv', project_root)}`",
            f"- `{_relpath(out_dir / 'fl_agency_specific_cadt_summary_v1.csv', project_root)}`",
            "",
            "## How To Read The Summary",
            "",
            "- `rank_by_final_test_f1_macro` is the main ordering for final human-only test performance.",
            "- `rank_by_best_val_f1_macro` shows which mode looked best during validation-based selection.",
            "- `direct_comparison_ready=true` means the mode is ready for final side-by-side comparison under the requested fixed-plan settings.",
        ]
    )

    out_dir.mkdir(parents=True, exist_ok=True)
    results_path = out_dir / "fl_agency_specific_cadt_results_v1.csv"
    summary_path = out_dir / "fl_agency_specific_cadt_summary_v1.csv"
    notes_path = out_dir / "fl_agency_specific_cadt_notes_v1.md"
    results_df.to_csv(results_path, index=False)
    summary_df.to_csv(summary_path, index=False)
    notes_path.write_text("\n".join(notes_lines), encoding="utf-8")
    return results_path, summary_path, notes_path


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--project-root", type=Path, default=Path(__file__).resolve().parents[1])
    parser.add_argument("--out-dir", type=Path, default=None)
    parser.add_argument("--human-only-run", type=Path, required=True)
    parser.add_argument("--human-only-plan", type=Path, default=None)
    parser.add_argument("--global-cadt-run", type=Path, required=True)
    parser.add_argument("--global-cadt-plan", type=Path, default=None)
    parser.add_argument("--cadt-lite-run", type=Path, required=True)
    parser.add_argument("--cadt-lite-plan", type=Path, default=None)
    parser.add_argument("--agency-specific-run", type=Path, required=True)
    parser.add_argument("--agency-specific-plan", type=Path, default=None)
    parser.add_argument("--expected-trials", type=int, default=50)
    parser.add_argument("--expected-rounds", type=int, default=50)
    args = parser.parse_args()

    project_root = args.project_root.resolve()
    out_dir = args.out_dir.resolve() if args.out_dir else project_root / "artifacts" / "analysis_v1"
    results_path, summary_path, notes_path = build_outputs(
        project_root=project_root,
        out_dir=out_dir,
        human_only_run=args.human_only_run.resolve(),
        human_only_plan=args.human_only_plan.resolve() if args.human_only_plan else None,
        global_cadt_run=args.global_cadt_run.resolve(),
        global_cadt_plan=args.global_cadt_plan.resolve() if args.global_cadt_plan else None,
        cadt_lite_run=args.cadt_lite_run.resolve(),
        cadt_lite_plan=args.cadt_lite_plan.resolve() if args.cadt_lite_plan else None,
        agency_specific_run=args.agency_specific_run.resolve(),
        agency_specific_plan=args.agency_specific_plan.resolve() if args.agency_specific_plan else None,
        expected_trials=int(args.expected_trials),
        expected_rounds=int(args.expected_rounds),
    )
    print(f"Saved {results_path}")
    print(f"Saved {summary_path}")
    print(f"Saved {notes_path}")


if __name__ == "__main__":
    main()
