from __future__ import annotations

import copy
import json
import sys
import tempfile
import unittest
from pathlib import Path

import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[2]
FULL_PROCESS = REPO_ROOT / "Full_process"
sys.path.insert(0, str(FULL_PROCESS))

from label_harmonization import LabelMappingError, LabelProvenanceError, UnexpectedRatingVariantError, UnmappedRatingError, harmonize_ratings, load_mapping_config, normalize_rating, validate_label_provenance
from step1_prepare_human_sources_v1 import prepare_bezero, prepare_calyx, prepare_sylvera


class LabelHarmonizationTests(unittest.TestCase):
    def test_real_configuration_is_valid(self) -> None:
        config = load_mapping_config()
        self.assertEqual(set(config["agencies"]), {"calyx", "bezero", "sylvera"})

    def test_normalization_is_reproducible(self) -> None:
        self.assertEqual(normalize_rating("  Tier 1 "), "TIER 1")
        self.assertEqual(normalize_rating(None), "__MISSING__")

    def test_calyx_mapping_and_known_exclusion(self) -> None:
        result = harmonize_ratings(pd.DataFrame({"ghg_rating": ["Tier 1", "Analyzed, not rated"]}), "calyx")
        self.assertEqual(result.loc[0, "target_tier"], 1)
        self.assertTrue(pd.isna(result.loc[1, "target_tier"]))
        self.assertEqual(result["mapping_rule_id"].tolist(), ["calyx_direct_tier_v1", "calyx_unrated_exclusion_v1"])

    def test_bezero_complete_letter_scale(self) -> None:
        ratings = ["AAA", "AA", "A", "BBB", "BB", "B", "C", "D"]
        result = harmonize_ratings(pd.DataFrame({"rating_headline": ratings}), "bezero")
        self.assertEqual(result["target_tier"].tolist(), [1, 1, 1, 2, 2, 2, 3, 3])

    def test_every_observed_calyx_rating(self) -> None:
        observed = pd.read_csv(REPO_ROOT / "Full_process" / "calyx_projects.csv")["ghg_rating"].drop_duplicates().tolist()
        result = harmonize_ratings(pd.DataFrame({"ghg_rating": observed}), "calyx")
        self.assertEqual(set(result["original_rating"]), set(observed))

    def test_every_observed_bezero_rating(self) -> None:
        observed = pd.read_csv(REPO_ROOT / "Full_process" / "bezero_projects.csv")["rating_headline"].drop_duplicates().tolist()
        result = harmonize_ratings(pd.DataFrame({"rating_headline": observed}), "bezero")
        self.assertEqual(set(result["original_rating"]), set(observed))

    def test_every_observed_sylvera_direct_rating(self) -> None:
        observed = pd.read_csv(REPO_ROOT / "Full_process" / "sylvera_projects.csv")["latest_rating_score"].dropna().drop_duplicates().tolist()
        frame = pd.DataFrame({"latest_rating_score": observed, "latest_rating_range_min": [None] * len(observed)})
        result = harmonize_ratings(frame, "sylvera")
        self.assertEqual(set(result["original_rating"]), set(observed))

    def test_every_observed_sylvera_range_min_rating(self) -> None:
        observed = pd.read_csv(REPO_ROOT / "Full_process" / "sylvera_projects.csv")["latest_rating_range_min"].dropna().drop_duplicates().tolist()
        frame = pd.DataFrame({"latest_rating_score": [None] * len(observed), "latest_rating_range_min": observed})
        result = harmonize_ratings(frame, "sylvera")
        self.assertEqual(set(result["original_rating"]), set(observed))
        self.assertTrue((result["source_rating_field"] == "latest_rating_range_min").all())

    def test_sylvera_direct_score_precedes_range_min(self) -> None:
        frame = pd.DataFrame({"latest_rating_score": ["A", None], "latest_rating_range_min": ["D", "BB"]})
        result = harmonize_ratings(frame, "sylvera")
        self.assertEqual(result["target_tier"].tolist(), [1, 2])
        self.assertEqual(result["source_rating_field"].tolist(), ["latest_rating_score", "latest_rating_range_min"])
        self.assertEqual(result["original_rating"].tolist(), ["A", "BB"])

    def test_unknown_nonblank_rating_fails_loudly(self) -> None:
        with self.assertRaises(UnmappedRatingError):
            harmonize_ratings(pd.DataFrame({"rating_headline": ["E"]}), "bezero")

    def test_unexpected_capitalization_and_whitespace_fail(self) -> None:
        for value in ("aaa", " AAA "):
            with self.subTest(value=value), self.assertRaises(UnexpectedRatingVariantError):
                harmonize_ratings(pd.DataFrame({"rating_headline": [value]}), "bezero")

    def test_missing_values_are_explicit_exclusions(self) -> None:
        calyx = harmonize_ratings(pd.DataFrame({"ghg_rating": [None]}), "calyx")
        sylvera = harmonize_ratings(pd.DataFrame({"latest_rating_score": [None], "latest_rating_range_min": [None]}), "sylvera")
        self.assertTrue(calyx.loc[0, "rating_excluded"])
        self.assertTrue(sylvera.loc[0, "rating_excluded"])
        self.assertTrue(pd.isna(calyx.loc[0, "target_tier"]))

    def test_invalid_tier_is_rejected(self) -> None:
        config = load_mapping_config()
        malformed = copy.deepcopy(config)
        malformed["agencies"]["bezero"]["entries"][0]["harmonized_tier"] = "Tier 4"
        with tempfile.TemporaryDirectory() as temp_dir:
            path = Path(temp_dir) / "invalid_tier.json"
            path.write_text(json.dumps(malformed), encoding="utf-8")
            with self.assertRaises(LabelMappingError):
                load_mapping_config(path)

    def test_selected_and_preserved_original_disagreement_fails(self) -> None:
        result = harmonize_ratings(pd.DataFrame({"rating_headline": ["AA"]}), "bezero")
        prepared = result.copy()
        prepared["source_tier_raw"] = "A"
        with self.assertRaises(LabelProvenanceError):
            validate_label_provenance(prepared)

    def test_sylvera_preparation_preserves_fallback_raw_value(self) -> None:
        raw = pd.read_csv(REPO_ROOT / "Full_process" / "sylvera_projects.csv", low_memory=False)
        fallback = raw[raw["latest_rating_score"].isna() & raw["latest_rating_range_min"].notna()].head(1).reset_index(drop=True)
        prepared = prepare_sylvera(fallback)
        self.assertEqual(prepared.iloc[0]["source_rating_field"], "latest_rating_range_min")
        self.assertEqual(prepared.iloc[0]["source_tier_raw"], fallback.iloc[0]["latest_rating_range_min"])
        self.assertEqual(prepared.iloc[0]["original_rating"], fallback.iloc[0]["latest_rating_range_min"])

    def test_duplicate_mapping_is_rejected(self) -> None:
        config = load_mapping_config()
        malformed = copy.deepcopy(config)
        malformed["agencies"]["calyx"]["entries"].append(copy.deepcopy(malformed["agencies"]["calyx"]["entries"][0]))
        with tempfile.TemporaryDirectory() as temp_dir:
            path = Path(temp_dir) / "invalid_mapping.json"
            path.write_text(json.dumps(malformed), encoding="utf-8")
            with self.assertRaises(LabelMappingError):
                load_mapping_config(path)

    def test_existing_preparation_columns_are_preserved_and_provenance_added(self) -> None:
        calyx = pd.read_csv(REPO_ROOT / "Full_process" / "calyx_projects.csv", nrows=2)
        bezero = pd.read_csv(REPO_ROOT / "Full_process" / "bezero_projects.csv", nrows=2)
        sylvera = pd.read_csv(REPO_ROOT / "Full_process" / "sylvera_projects.csv", nrows=2)
        required = {"target_tier", "source_tier_raw", "source_agency", "source_rating_field", "original_rating", "normalized_rating", "harmonized_tier", "mapping_rule_id", "mapping_explanation", "rating_excluded", "rating_exclusion_reason"}
        for output in (prepare_calyx(calyx), prepare_bezero(bezero), prepare_sylvera(sylvera)):
            self.assertTrue(required.issubset(output.columns))


if __name__ == "__main__":
    unittest.main()
