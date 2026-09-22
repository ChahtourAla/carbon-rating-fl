from __future__ import annotations

import sys
import tempfile
import unittest
from pathlib import Path

import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT / "Full_process"))
from conflicting_rating_resolution import (
    build_disagreement_report,
    load_resolution_config,
    resolve_rating_group,
    write_disagreement_report,
)
from step2_merge_human_sources_v1 import (
    AGENCY_PRIORITY,
    AGENCY_WEIGHTS,
    compute_weighted_outcome,
)


def records(*items: tuple[str, int]) -> pd.DataFrame:
    return pd.DataFrame(items, columns=["agency", "target_tier_num"])


class ConflictingRatingResolutionTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None: cls.config = load_resolution_config()

    def test_no_primary_policy_is_selected(self) -> None: self.assertIsNone(self.config["primary_policy"])

    def test_keep_agency_records_separate(self) -> None:
        result = resolve_rating_group(records(("calyx", 1), ("bezero", 3)), "keep_agency_records_separate", self.config)
        self.assertIsNone(result["resolved_tier"]); self.assertEqual(result["status"], "kept_separate"); self.assertEqual(len(result["agency_records"]), 2)

    def test_majority_vote_and_tie(self) -> None:
        self.assertEqual(resolve_rating_group(records(("calyx", 2), ("bezero", 2), ("sylvera", 3)), "majority_vote", self.config)["resolved_tier"], 2)
        tied = resolve_rating_group(records(("calyx", 2), ("bezero", 3)), "majority_vote", self.config)
        self.assertIsNone(tied["resolved_tier"]); self.assertEqual(tied["status"], "tie_unresolved")

    def test_unweighted_average_uses_half_to_even(self) -> None:
        result = resolve_rating_group(records(("calyx", 2), ("bezero", 3)), "unweighted_average", self.config)
        self.assertEqual(result["score"], 2.5); self.assertEqual(result["resolved_tier"], 2)

    def test_existing_weighted_rule_tier_one_override(self) -> None:
        result = resolve_rating_group(records(("calyx", 3), ("bezero", 1), ("sylvera", 3)), "existing_weighted_rule", self.config)
        self.assertEqual(result["resolved_tier"], 1); self.assertEqual(result["status"], "resolved_tier_1_override")

    def test_existing_weighted_rule_uses_configured_weights(self) -> None:
        result = resolve_rating_group(records(("calyx", 3), ("bezero", 2)), "existing_weighted_rule", self.config)
        self.assertAlmostEqual(result["score"], 2.625); self.assertEqual(result["resolved_tier"], 3)

    def test_legacy_merger_reads_priority_and_weights_from_configuration(self) -> None:
        self.assertEqual(AGENCY_PRIORITY, {"calyx": 0, "bezero": 1, "sylvera": 2})
        self.assertEqual(AGENCY_WEIGHTS, self.config["policies"]["existing_weighted_rule"]["agency_weights"])
        score, method, tier = compute_weighted_outcome(records(("calyx", 3), ("bezero", 2)))
        self.assertAlmostEqual(score, 2.625)
        self.assertEqual((method, tier), ("weighted_average", 3))

    def test_conservative_worst_tier(self) -> None:
        self.assertEqual(resolve_rating_group(records(("calyx", 1), ("bezero", 2), ("sylvera", 3)), "conservative_worst_tier", self.config)["resolved_tier"], 3)

    def test_mark_disagreement_and_exclude(self) -> None:
        disagree = resolve_rating_group(records(("calyx", 2), ("bezero", 3)), "mark_disagreement_and_exclude", self.config)
        agree = resolve_rating_group(records(("calyx", 2), ("bezero", 2)), "mark_disagreement_and_exclude", self.config)
        self.assertIsNone(disagree["resolved_tier"]); self.assertEqual(disagree["status"], "excluded_disagreement"); self.assertEqual(agree["resolved_tier"], 2)

    def test_real_report_is_deterministic_and_reconciles(self) -> None:
        first = build_disagreement_report(REPO_ROOT)
        second = build_disagreement_report(REPO_ROOT)
        self.assertEqual(first, second)
        summary = first["summary"]
        self.assertEqual(
            summary["multi_rating_groups"],
            summary["agreement_groups"] + summary["disagreement_groups"],
        )
        for policy in first["policy_summary"].values():
            self.assertEqual(
                summary["multi_rating_groups"],
                policy["resolved"] + policy["unresolved_or_excluded"],
            )

    def test_report_writer_refuses_to_overwrite(self) -> None:
        report = build_disagreement_report(REPO_ROOT)
        with tempfile.TemporaryDirectory() as temporary_directory:
            destination = Path(temporary_directory) / "report-v1"
            write_disagreement_report(report, destination)
            with self.assertRaises(FileExistsError):
                write_disagreement_report(report, destination)


if __name__ == "__main__": unittest.main()
