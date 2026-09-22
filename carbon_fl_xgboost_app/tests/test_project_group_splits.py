from __future__ import annotations

import sys
import tempfile
import unittest
from pathlib import Path

import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT / "Full_process"))
from project_group_splits import (
    SplitConfigurationError,
    build_distribution_report,
    build_repository_splits,
    generate_split_assignments,
    load_split_config,
    require_approved_target_policy,
    write_split_outputs,
)


def example_projects() -> pd.DataFrame:
    return pd.DataFrame({"project_group_id": [f"project::{index:03d}" for index in range(150)], "resolved_target_tier": [1] * 50 + [2] * 50 + [3] * 50})


class ProjectGroupSplitTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.config = load_split_config()
        cls.registry = generate_split_assignments(example_projects(), seeds=cls.config["seeds"], fractions=cls.config["fractions"])

    def test_repository_build_is_blocked_without_approved_target_policy(self) -> None:
        with self.assertRaises(SplitConfigurationError):
            require_approved_target_policy(self.config)
        with self.assertRaises(SplitConfigurationError):
            build_repository_splits(REPO_ROOT)

    def test_deterministic_for_every_seed(self) -> None:
        second = generate_split_assignments(example_projects(), seeds=self.config["seeds"], fractions=self.config["fractions"])
        pd.testing.assert_frame_equal(self.registry, second)

    def test_group_isolation_and_complete_assignment(self) -> None:
        for seed, rows in self.registry.groupby("split_seed"):
            self.assertEqual(len(rows), 150, seed)
            self.assertFalse(rows["project_group_id"].duplicated().any(), seed)
            self.assertEqual(set(rows["split"]), {"train", "validation", "test"})

    def test_approximate_fractions_and_tier_stratification(self) -> None:
        for _, rows in self.registry.groupby("split_seed"):
            fractions = rows["split"].value_counts(normalize=True).to_dict()
            self.assertAlmostEqual(fractions["train"], 0.64, delta=0.02)
            self.assertAlmostEqual(fractions["validation"], 0.16, delta=0.02)
            self.assertAlmostEqual(fractions["test"], 0.20, delta=0.02)
            for _, split in rows.groupby("split"):
                proportions = split["resolved_target_tier"].value_counts(normalize=True)
                for tier in (1, 2, 3):
                    self.assertAlmostEqual(proportions[tier], 1 / 3, delta=0.06)

    def test_same_seed_registry_is_reusable_by_all_experiment_types(self) -> None:
        seed_rows = self.registry.loc[self.registry["split_seed"] == 42].copy()
        consumers = {name: seed_rows[["project_group_id", "split"]].copy() for name in self.config["common_within_seed_across"]}
        baseline = consumers["centralized"]
        for frame in consumers.values():
            pd.testing.assert_frame_equal(baseline, frame)

    def test_writer_protects_existing_registry(self) -> None:
        result = {"config": self.config, "registry": self.registry, "distribution": build_distribution_report(self.registry), "summary": {"test": True}}
        with tempfile.TemporaryDirectory() as temporary_directory:
            destination = Path(temporary_directory) / "splits-v1"
            write_split_outputs(result, destination)
            with self.assertRaises(FileExistsError):
                write_split_outputs(result, destination)


if __name__ == "__main__":
    unittest.main()
