from __future__ import annotations

import sys
import unittest
from pathlib import Path

import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT / "Full_process"))
from project_matching_v2 import load_matching_policy, match_projects


def rows(items: list[dict]) -> pd.DataFrame:
    defaults = {"project_name": "Project", "project_name_norm": "project", "country_short": "USA", "registry_name": "VCS", "registry_project_id": "1", "project_key": "", "target_tier": 1, "target_tier_num": 1, "project_type": "type", "project_subtype": "sub", "status": "active", "start_date_like": "2020", "methodology": "m", "proponent": "p", "credits_amount_hint": 1, "source_tier_raw": "A", "country_raw": "USA"}
    return pd.DataFrame([{**defaults, **item} for item in items])


class ProjectMatchingV2Tests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.policy = load_matching_policy()

    def groups(self, items: list[dict]):
        matched, evidence, review = match_projects(rows(items), self.policy)
        return matched["match_group_id"].tolist(), evidence, review

    def test_exact_match(self) -> None:
        groups, evidence, review = self.groups([{"agency": "calyx", "registry_project_id": " 123 "}, {"agency": "bezero", "registry_project_id": "123"}])
        self.assertEqual(groups[0], groups[1]); self.assertEqual(evidence[0]["match_method"], "exact_normalized_registry_and_project_id"); self.assertFalse(review)

    def test_approved_registry_alias(self) -> None:
        groups, evidence, _ = self.groups([{"agency": "calyx", "registry_name": "VCS", "registry_project_id": "VCS123"}, {"agency": "bezero", "registry_name": "Verra", "registry_project_id": "123"}])
        self.assertEqual(groups[0], groups[1]); self.assertTrue(any(item["match_method"] == "approved_registry_alias_and_normalized_project_id" for item in evidence))

    def test_conflicting_ids_go_to_review_without_merge(self) -> None:
        groups, _, review = self.groups([{"agency": "calyx", "registry_project_id": "1"}, {"agency": "bezero", "registry_project_id": "2"}])
        self.assertNotEqual(groups[0], groups[1]); self.assertIn("conflicting_nonblank_canonical_ids", review[0]["ambiguity_reason"])

    def test_same_name_in_different_countries_does_not_match(self) -> None:
        groups, _, _ = self.groups([{"agency": "calyx", "registry_project_id": "", "country_short": "USA"}, {"agency": "bezero", "registry_project_id": "", "country_short": "CAN"}])
        self.assertNotEqual(groups[0], groups[1])

    def test_similar_but_different_names_do_not_match(self) -> None:
        groups, _, _ = self.groups([{"agency": "calyx", "registry_project_id": "", "project_name_norm": "forest project"}, {"agency": "bezero", "registry_project_id": "", "project_name_norm": "forest project phase two"}])
        self.assertNotEqual(groups[0], groups[1])

    def test_safe_missing_identifier_fallback(self) -> None:
        groups, evidence, review = self.groups([{"agency": "calyx", "registry_name": "", "registry_project_id": ""}, {"agency": "bezero", "registry_name": "VCS", "registry_project_id": "123"}])
        self.assertEqual(groups[0], groups[1]); self.assertEqual(evidence[0]["match_method"], "constrained_name_country_fallback"); self.assertFalse(review)

    def test_fallback_cannot_create_transitive_extension(self) -> None:
        groups, _, review = self.groups([{"agency": "calyx", "registry_project_id": "1"}, {"agency": "bezero", "registry_project_id": "1"}, {"agency": "sylvera", "registry_name": "", "registry_project_id": ""}])
        self.assertEqual(groups[0], groups[1]); self.assertNotEqual(groups[1], groups[2]); self.assertIn("fallback_would_extend_strong_id_component", review[0]["ambiguity_reason"])

    def test_missing_identifier_singleton_is_reviewed(self) -> None:
        groups, _, review = self.groups([{"agency": "sylvera", "registry_name": "", "registry_project_id": "", "project_name_norm": "unique"}])
        self.assertEqual(len(set(groups)), 1); self.assertEqual(review[0]["ambiguity_reason"], "missing_identifier_no_safe_match")

    def test_scientific_notation_identifier_is_reviewed(self) -> None:
        groups, _, review = self.groups([{"agency": "calyx", "registry_name": "Puro.Earth", "registry_project_id": "6.43E+17"}])
        self.assertEqual(len(set(groups)), 1); self.assertEqual(review[0]["ambiguity_reason"], "invalid_project_id_requires_review")

    def test_matching_is_deterministic(self) -> None:
        frame = rows([
            {"agency": "calyx", "registry_name": "VCS", "registry_project_id": "VCS123"},
            {"agency": "bezero", "registry_name": "Verra", "registry_project_id": "123"},
            {"agency": "sylvera", "registry_name": "", "registry_project_id": "", "project_name_norm": "other"},
        ])
        first = match_projects(frame, self.policy)
        second = match_projects(frame, self.policy)
        pd.testing.assert_frame_equal(first[0], second[0])
        self.assertEqual(first[1:], second[1:])


if __name__ == "__main__": unittest.main()
