import json
import tempfile
import unittest
from fractions import Fraction as F
from pathlib import Path
from unittest.mock import patch

import numpy as np
import xgboost as xgb

from scripts import usefulness_diagnostic_v1 as diagnostic
from src.rewards.evidence import digest, read_json
from src.rewards.schema import RewardValidationError


class UsefulnessDiagnosticTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        matrix = xgb.DMatrix(np.arange(36).reshape(12, 3), label=np.tile([0, 1, 2], 4))
        model = xgb.train(
            dict(
                objective="multi:softprob", num_class=3, max_depth=1, nthread=1, seed=42
            ),
            matrix,
            num_boost_round=1,
        )
        cls.raw = bytes(model.save_raw(raw_format="json"))
        cls.updates = tuple((p, cls.raw) for p in diagnostic.AGENCIES)

    def test_full_strength_byte_identity(self):
        self.assertEqual(diagnostic.scaled_update(self.raw, F(1)), self.raw)

    def test_half_scales_only_leaf_outputs(self):
        before = read_json(self.raw)
        after = read_json(diagnostic.scaled_update(self.raw, F(1, 2)))
        for old, new in zip(
            before["learner"]["gradient_booster"]["model"]["trees"],
            after["learner"]["gradient_booster"]["model"]["trees"],
            strict=True,
        ):
            for i, child in enumerate(old["left_children"]):
                expected = old["split_conditions"][i] * (0.5 if child == -1 else 1)
                self.assertEqual(new["split_conditions"][i], expected)
            for field in set(old) - {"split_conditions", "base_weights"}:
                self.assertEqual(old[field], new[field])

    def test_all_targets_noop_model_identity(self):
        for target in diagnostic.AGENCIES:
            models = dict(
                zip(
                    diagnostic.COALITIONS,
                    diagnostic.counterfactual_models(
                        self.raw, self.updates, target, F(0)
                    ),
                    strict=True,
                )
            )
            for group, raw in models.items():
                self.assertEqual(raw, models[tuple(p for p in group if p != target)])

    def test_empty_preserves_actual_start(self):
        for strength in diagnostic.STRENGTHS:
            self.assertEqual(
                diagnostic.counterfactual_models(
                    self.raw, self.updates, "calyx", strength
                )[0],
                self.raw,
            )

    def test_nontarget_coalitions_unchanged(self):
        control = diagnostic.counterfactual_models(
            self.raw, self.updates, "calyx", F(1)
        )
        restricted = diagnostic.counterfactual_models(
            self.raw, self.updates, "calyx", F(1, 4)
        )
        for group, first, second in zip(
            diagnostic.COALITIONS, control, restricted, strict=True
        ):
            if "calyx" not in group:
                self.assertEqual(first, second)

    def test_reconstructed_models_reopen(self):
        for raw in diagnostic.counterfactual_models(
            self.raw, self.updates, "calyx", F(1, 2)
        ):
            xgb.Booster(model_file=bytearray(raw))

    def test_invalid_target_rejected(self):
        with self.assertRaises(RewardValidationError):
            diagnostic.counterfactual_models(self.raw, self.updates, "unknown", F(0))

    def test_invalid_strength_rejected(self):
        for strength in (F(-1), F(2), 0.5):
            with self.assertRaises(RewardValidationError):
                diagnostic.scaled_update(self.raw, strength)

    def test_zero_not_encoded_as_invalid_update(self):
        with self.assertRaises(RewardValidationError):
            diagnostic.scaled_update(self.raw, F(0))

    def game(self, target="calyx", all_zero=False):
        metrics = []
        for group in diagnostic.COALITIONS:
            correct = 5 if all_zero else 5 + sum(p != target for p in group)
            counts = tuple(
                tuple(
                    correct if i == j else (10 - correct if j == (i + 1) % 3 else 0)
                    for j in range(3)
                )
                for i in range(3)
            )
            metrics.append((F(correct, 10), counts, digest(json.dumps(group).encode())))
        return diagnostic.diagnostic_game(
            42, 2, target, F(0), metrics, {"synthetic_test": True}
        )

    def test_noop_exact_zero_signed_and_bonus(self):
        _, shapley, allocation = self.game()
        self.assertTrue(shapley.efficiency_verified)
        payment = next(p for p in allocation.payments if p.participant_id == "calyx")
        self.assertEqual(payment.signed_value, 0)
        self.assertEqual(payment.bonus_units, 0)
        self.assertGreater(payment.basic_units, 0)

    def test_all_noop_fallback_retains_eighty_percent(self):
        _, _, allocation = self.game(all_zero=True)
        self.assertEqual(allocation.retained_units, 8000)
        self.assertEqual(sum(p.total_units for p in allocation.payments), 2000)

    def test_diagnostic_identity_separate(self):
        game, _, _ = self.game()
        self.assertEqual(
            game.evidence.request.identity.experiment_id, diagnostic.VERSION
        )
        self.assertIsNone(game.evidence.request.budget_binding)

    def test_existing_output_rejected_before_source_access(self):
        with tempfile.TemporaryDirectory() as folder:
            with patch.object(diagnostic.wf, "pinned", side_effect=AssertionError):
                with self.assertRaises(RewardValidationError):
                    diagnostic.execute(Path(folder))

    def test_observed_statistics_export_preserves_exact_accounting(self):
        with tempfile.TemporaryDirectory() as folder:
            payload = dict(mean=1.25, sample_sd=0.5, units=10000, signed_exact="-1/7")
            diagnostic.save_observation_json(Path(folder), "summary.json", payload)
            self.assertEqual(
                json.loads((Path(folder) / "summary.json").read_bytes()), payload
            )
            with self.assertRaises(RewardValidationError):
                diagnostic.save_observation_json(Path(folder), "summary.json", payload)
            with self.assertRaises(ValueError):
                diagnostic.save_observation_json(
                    Path(folder), "invalid.json", dict(mean=float("nan"))
                )


if __name__ == "__main__":
    unittest.main()
