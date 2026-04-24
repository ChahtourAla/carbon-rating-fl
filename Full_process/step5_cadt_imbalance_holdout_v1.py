from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from pathlib import Path

import pandas as pd

from cadt_holdout_utils import (
    TREE_MODELS,
    build_split_summary,
    fit_holdout_tree_model,
    load_holdout_data,
)


OUTPUT_RESULTS = Path("step5_cadt_imbalance_results_v1.csv")
OUTPUT_SUMMARY = Path("step5_cadt_imbalance_summary_v1.csv")
OUTPUT_RUN_SUMMARY = Path("step5_cadt_imbalance_run_summary_v1.json")
STRATEGIES = ["no_balance", "sample_weight"]


@dataclass
class Step5CADTResult:
    experiment: str
    train_variant: str
    test_variant: str
    model: str
    strategy: str
    split_type: str
    train_rows: int
    test_rows: int
    accuracy_train: float
    f1_macro_train: float
    bal_acc_train: float
    accuracy_test: float
    f1_macro_test: float
    bal_acc_test: float
    accuracy_gap: float
    f1_macro_gap: float
    bal_acc_gap: float
    selection_score_test: float


def build_summary(result_df: pd.DataFrame) -> pd.DataFrame:
    ordered = result_df.sort_values(
        ["experiment", "model", "selection_score_test", "f1_macro_test"],
        ascending=[True, True, False, False],
    )
    summary = ordered.groupby(["experiment", "model"], as_index=False).head(1).copy()
    summary = summary.rename(columns={"strategy": "selected_strategy"})
    return summary[
        [
            "experiment",
            "train_variant",
            "test_variant",
            "model",
            "selected_strategy",
            "selection_score_test",
            "accuracy_test",
            "f1_macro_test",
            "bal_acc_test",
            "accuracy_gap",
            "f1_macro_gap",
            "bal_acc_gap",
            "train_rows",
            "test_rows",
        ]
    ].reset_index(drop=True)


def main() -> int:
    bundle = load_holdout_data()

    experiments = [
        (
            "baseline_human_only",
            "agency_only_train",
            "agency_only_test",
            bundle.baseline_train_tree,
            bundle.baseline_test_tree,
        ),
        (
            "augmented_with_cadt_train_only",
            "agency_plus_cadt_train",
            "agency_only_test",
            bundle.augmented_train_tree,
            bundle.augmented_test_tree,
        ),
    ]

    results: list[Step5CADTResult] = []
    for experiment, train_variant, test_variant, train_df, test_df in experiments:
        print(f"\nExperiment: {experiment}")
        for model_name in TREE_MODELS:
            for strategy in STRATEGIES:
                metrics, _ = fit_holdout_tree_model(
                    model_name=model_name,
                    train_df=train_df,
                    test_df=test_df,
                    strategy=strategy,
                )
                row = Step5CADTResult(
                    experiment=experiment,
                    train_variant=train_variant,
                    test_variant=test_variant,
                    model=model_name,
                    strategy=strategy,
                    split_type="fixed agency-only holdout",
                    **metrics,
                )
                results.append(row)
                print(
                    f"{model_name:12} | {strategy:13} | "
                    f"test Acc={row.accuracy_test:.4f} | "
                    f"test F1={row.f1_macro_test:.4f} | "
                    f"test BA={row.bal_acc_test:.4f} | "
                    f"gap={row.f1_macro_gap:.4f} | "
                    f"score={row.selection_score_test:.4f}"
                )

    result_df = pd.DataFrame([asdict(row) for row in results])
    summary_df = build_summary(result_df)

    result_df.to_csv(OUTPUT_RESULTS, index=False)
    summary_df.to_csv(OUTPUT_SUMMARY, index=False)

    run_summary = build_split_summary(bundle)
    run_summary["step5_policy"] = {
        "strategies_evaluated": STRATEGIES,
        "models_evaluated": TREE_MODELS,
        "selection_score": "f1_macro_test - 0.30 * f1_macro_gap",
        "selection_rule": "highest selection_score_test within each experiment and model",
    }
    run_summary["outputs"] = {
        "results_csv": str(OUTPUT_RESULTS),
        "summary_csv": str(OUTPUT_SUMMARY),
    }
    OUTPUT_RUN_SUMMARY.write_text(json.dumps(run_summary, indent=2), encoding="utf-8")

    print(f"\nSaved detailed results: {OUTPUT_RESULTS}")
    print(f"Saved best-strategy summary: {OUTPUT_SUMMARY}")
    print(f"Saved run summary: {OUTPUT_RUN_SUMMARY}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
