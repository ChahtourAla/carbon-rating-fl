"""Create comparison tables from the CADT-aware fixed-plan FL result summaries."""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any

import pandas as pd


CORE_COLUMNS = [
    "run_name",
    "mode",
    "node_count",
    "active_agencies",
    "cadt_used",
    "cadt_lite_used",
    "refinement_used",
    "best_val_accuracy",
    "best_val_f1_macro",
    "final_test_accuracy",
    "final_test_f1_macro",
    "val_test_gap_accuracy",
    "val_test_gap_f1_macro",
    "run_folder_relative",
]


def _load_best_runs(path: Path) -> pd.DataFrame:
    df = pd.read_csv(path)
    if df.empty:
        return df
    for column in [
        "node_count",
        "best_val_accuracy",
        "best_val_f1_macro",
        "final_test_accuracy",
        "final_test_f1_macro",
        "val_test_gap_accuracy",
        "val_test_gap_f1_macro",
    ]:
        if column in df.columns:
            df[column] = pd.to_numeric(df[column], errors="coerce")
    return df


def _select_columns(df: pd.DataFrame, extra: list[str] | None = None) -> pd.DataFrame:
    extra = extra or []
    columns = [column for column in CORE_COLUMNS + extra if column in df.columns]
    return df.loc[:, columns].copy()


def _sort_best(df: pd.DataFrame) -> pd.DataFrame:
    if df.empty:
        return df.copy()
    sort_cols = [col for col in ["final_test_f1_macro", "best_val_f1_macro", "val_test_gap_f1_macro"] if col in df.columns]
    ascending = [False, False, True][: len(sort_cols)]
    return df.sort_values(sort_cols, ascending=ascending, na_position="last").reset_index(drop=True)


def _agency_scenario(row: pd.Series) -> str:
    if bool(row.get("is_smoke_run", False)):
        return "smoke"
    if bool(row.get("refinement_used", False)):
        return "human + CADT-lite refinement"
    if bool(row.get("cadt_lite_used", False)):
        if "reliability_participation" in str(row.get("run_name", "")).lower():
            return "human + CADT-lite reliability-participation"
        return "human + CADT-lite"
    active = str(row.get("active_agencies", "")).lower()
    if active == "calyx,bezero,sylvera" and not bool(row.get("cadt_used", False)):
        return "human-only agency"
    if active == "calyx,bezero,sylvera,cadt" and bool(row.get("cadt_used", False)):
        return "human + raw CADT"
    if bool(row.get("cadt_used", False)):
        return "partial agency + raw CADT"
    return "partial human-only agency"


def _pick_one(df: pd.DataFrame, predicate, label: str) -> dict[str, Any] | None:
    subset = df[predicate(df)].copy()
    if subset.empty:
        return None
    subset = _sort_best(subset)
    row = subset.iloc[0].to_dict()
    row["comparison_group"] = label
    return row


def _recommendation_rank(df: pd.DataFrame) -> pd.Series:
    """Prefer strong final test F1 and small absolute validation-test gap."""
    return (
        pd.to_numeric(df["final_test_f1_macro"], errors="coerce").fillna(-1.0)
        - 0.35 * pd.to_numeric(df["val_test_gap_f1_macro"], errors="coerce").abs().fillna(1.0)
    )


def build_tables(best_runs: pd.DataFrame, out_dir: Path) -> None:
    best_runs = best_runs.copy()
    if best_runs.empty:
        raise ValueError("best_runs_summary.csv is empty. Run scripts/analyze_trial_plan_runs.py first.")

    if "is_smoke_run" in best_runs.columns:
        best_non_smoke = best_runs[~best_runs["is_smoke_run"].fillna(False)].copy()
    else:
        best_non_smoke = best_runs.copy()

    iid_df = _sort_best(best_non_smoke[best_non_smoke["mode"] == "iid"].copy())
    dirichlet_df = _sort_best(best_non_smoke[best_non_smoke["mode"] == "dirichlet"].copy())

    agency_df = best_non_smoke[best_non_smoke["mode"] == "agency"].copy()
    agency_df["scenario_type"] = agency_df.apply(_agency_scenario, axis=1)
    agency_df = _sort_best(agency_df)

    table_iid = _select_columns(iid_df)
    table_dirichlet = _select_columns(dirichlet_df)
    table_agency = _select_columns(agency_df, extra=["scenario_type"])

    cadt_rows: list[dict[str, Any]] = []
    cadt_rows.append(
        _pick_one(
            agency_df,
            lambda df: df["scenario_type"].eq("human-only agency"),
            "human-only agency",
        )
    )
    cadt_rows.append(
        _pick_one(
            agency_df,
            lambda df: df["scenario_type"].eq("human + raw CADT"),
            "human + raw CADT",
        )
    )
    cadt_rows.append(
        _pick_one(
            agency_df,
            lambda df: df["scenario_type"].isin(["human + CADT-lite", "human + CADT-lite reliability-participation"]),
            "human + CADT-lite",
        )
    )
    cadt_rows.append(
        _pick_one(
            agency_df,
            lambda df: df["scenario_type"].eq("human + CADT-lite refinement"),
            "human + CADT-lite refinement",
        )
    )
    cadt_rows = [row for row in cadt_rows if row is not None]
    table_cadt = _select_columns(pd.DataFrame(cadt_rows), extra=["comparison_group", "scenario_type"])

    recommended_rows: list[dict[str, Any]] = []
    for label, mode in [("best iid", "iid"), ("best dirichlet", "dirichlet")]:
        subset = best_non_smoke[best_non_smoke["mode"] == mode].copy()
        if not subset.empty:
            subset = subset.assign(recommendation_score=_recommendation_rank(subset))
            best_row = subset.sort_values(
                ["recommendation_score", "final_test_f1_macro", "best_val_f1_macro"],
                ascending=[False, False, False],
                na_position="last",
            ).iloc[0].to_dict()
            best_row["comparison_group"] = label
            recommended_rows.append(best_row)

    family_predicates = [
        ("best human-only agency", lambda df: df["scenario_type"].eq("human-only agency")),
        ("best human + raw CADT", lambda df: df["scenario_type"].eq("human + raw CADT")),
        (
            "best human + CADT-lite",
            lambda df: df["scenario_type"].isin(["human + CADT-lite", "human + CADT-lite reliability-participation"]),
        ),
        ("best human + CADT-lite refinement", lambda df: df["scenario_type"].eq("human + CADT-lite refinement")),
    ]
    for label, predicate in family_predicates:
        subset = agency_df[predicate(agency_df)].copy()
        if subset.empty:
            continue
        subset = subset.assign(recommendation_score=_recommendation_rank(subset))
        best_row = subset.sort_values(
            ["recommendation_score", "final_test_f1_macro", "best_val_f1_macro"],
            ascending=[False, False, False],
            na_position="last",
        ).iloc[0].to_dict()
        best_row["comparison_group"] = label
        recommended_rows.append(best_row)

    overall_pool = agency_df[agency_df["scenario_type"] != "partial agency + raw CADT"].copy()
    if overall_pool.empty:
        overall_pool = best_non_smoke.copy()
    overall_pool = overall_pool.assign(recommendation_score=_recommendation_rank(overall_pool))
    overall_best = overall_pool.sort_values(
        ["recommendation_score", "final_test_f1_macro", "best_val_f1_macro"],
        ascending=[False, False, False],
        na_position="last",
    ).iloc[0].to_dict()
    overall_best["comparison_group"] = "recommended overall"
    recommended_rows.append(overall_best)

    table_recommended = _select_columns(pd.DataFrame(recommended_rows), extra=["comparison_group", "scenario_type", "recommendation_score"])

    table_iid.to_csv(out_dir / "table_iid_node_comparison.csv", index=False)
    table_dirichlet.to_csv(out_dir / "table_dirichlet_node_comparison.csv", index=False)
    table_agency.to_csv(out_dir / "table_agency_scenarios.csv", index=False)
    table_cadt.to_csv(out_dir / "table_cadt_ablation.csv", index=False)
    table_recommended.to_csv(out_dir / "table_final_recommended_runs.csv", index=False)

    explanation = "\n".join(
        [
            "# Comparison Tables",
            "",
            "## What These Tables Show",
            "",
            "- `table_iid_node_comparison.csv`: one best-run row for each IID node count.",
            "- `table_dirichlet_node_comparison.csv`: one best-run row for each Dirichlet node count.",
            "- `table_agency_scenarios.csv`: all non-smoke agency scenario best runs, including human-only, raw CADT, CADT-lite, and refinement runs.",
            "- `table_cadt_ablation.csv`: the main CADT comparison table. It shows the best representative rows for human-only agency, human + raw CADT, human + CADT-lite, and human + CADT-lite refinement.",
            "- `table_final_recommended_runs.csv`: the strongest candidate runs across the main families, plus one overall recommended run.",
            "",
            "## How To Read The Main Metrics",
            "",
            "- `best_val_accuracy` and `best_val_f1_macro` show the best validation performance reached during FL rounds.",
            "- `final_test_accuracy` and `final_test_f1_macro` show the final human-only test performance.",
            "- `val_test_gap_accuracy` and `val_test_gap_f1_macro` show the difference between validation and final test. Smaller gaps usually mean less overfitting.",
            "",
            "## Important Notes",
            "",
            "- These tables use the current fixed-plan results only.",
            "- Smoke runs are excluded from the main comparison tables.",
            "- The recommended table prefers strong final test F1-macro with a smaller validation-test gap, not just the highest validation score alone.",
            "",
        ]
    )
    (out_dir / "tables_explained.md").write_text(explanation, encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--project-root", type=Path, default=Path(__file__).resolve().parents[1])
    parser.add_argument("--analysis-dir", type=Path, default=None)
    args = parser.parse_args()

    project_root = args.project_root.resolve()
    analysis_dir = (args.analysis_dir.resolve() if args.analysis_dir else project_root / "artifacts" / "analysis_v1")
    analysis_dir.mkdir(parents=True, exist_ok=True)

    best_runs_path = analysis_dir / "best_runs_summary.csv"
    best_runs = _load_best_runs(best_runs_path)
    build_tables(best_runs, analysis_dir)

    print(f"Saved {analysis_dir / 'table_iid_node_comparison.csv'}")
    print(f"Saved {analysis_dir / 'table_dirichlet_node_comparison.csv'}")
    print(f"Saved {analysis_dir / 'table_agency_scenarios.csv'}")
    print(f"Saved {analysis_dir / 'table_cadt_ablation.csv'}")
    print(f"Saved {analysis_dir / 'table_final_recommended_runs.csv'}")
    print(f"Saved {analysis_dir / 'tables_explained.md'}")


if __name__ == "__main__":
    main()
