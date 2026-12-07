import os
import shutil
import tempfile
import unittest
from contextlib import ExitStack
from dataclasses import FrozenInstanceError, replace
from decimal import Decimal
from fractions import Fraction
from pathlib import Path
from unittest.mock import patch

import numpy as np
from sklearn.metrics import f1_score

from src.rewards.coalitions import CoalitionStatus, reconstruct_coalitions
from src.rewards.evaluation import (
    CoalitionScore,
    EvaluationStatus,
    _validation_matrix,
    checked_labels,
    confusion_and_macro_f1,
    decode_probabilities,
    evaluate_coalitions,
    macro_f1_from_counts,
)
from src.rewards.evidence import digest, json_bytes, read_json
from src.rewards.policy import load_policy
from src.rewards.runner import run_offline
from src.rewards.schema import CalculationScope, RewardValidationError
from tests.test_reward_runner import make_bundle, synthetic_context


class RewardMetricTests(unittest.TestCase):
    def test_perfect_all_classes(self):
        counts, score = confusion_and_macro_f1([0, 1, 2], [0, 1, 2])
        self.assertEqual(counts, ((1, 0, 0), (0, 1, 0), (0, 0, 1)))
        self.assertEqual(score, Fraction(1))

    def test_completely_wrong(self):
        self.assertEqual(confusion_and_macro_f1([0, 1, 2], [1, 2, 0])[1], 0)

    def test_missing_predicted_classes(self):
        self.assertEqual(
            confusion_and_macro_f1([0, 1, 2], [0, 0, 0])[1], Fraction(1, 6)
        )

    def test_missing_true_classes_and_fixed_zero_division(self):
        self.assertEqual(confusion_and_macro_f1([0, 0], [0, 0])[1], Fraction(1, 3))
        self.assertEqual(f1_score([0, 0], [0, 0], average="macro"), 1)

    def test_random_cases_agree_with_sklearn(self):
        rng = np.random.default_rng(10)
        for count in (1, 2, 3, 20, 100):
            truth, predicted = rng.integers(0, 3, count), rng.integers(0, 3, count)
            exact = confusion_and_macro_f1(truth, predicted)[1]
            self.assertAlmostEqual(
                float(exact),
                f1_score(
                    truth, predicted, labels=[0, 1, 2], average="macro", zero_division=0
                ),
                places=15,
            )

    def test_small_signed_differences_are_exact(self):
        n = 10**12
        baseline = macro_f1_from_counts(((n, 1, 0), (0, n, 0), (0, 0, n)))
        better = macro_f1_from_counts(((n, 0, 0), (0, n, 0), (0, 0, n)))
        improvement = better - baseline
        self.assertGreater(improvement, 0)
        self.assertLess(improvement, Fraction(1, 10**10))
        self.assertLess(baseline - better, 0)

    def test_invalid_labels_and_lengths(self):
        for values in ([], [0.5], [-1], [3], [np.nan], [True], ["0"], [[0]]):
            with self.subTest(values=values), self.assertRaises(RewardValidationError):
                checked_labels(values)
        with self.assertRaises(RewardValidationError):
            confusion_and_macro_f1([0, 1], [0])

    def test_invalid_confusion_counts(self):
        for counts in (
            ((1, 0), (0, 1)),
            ((0, 0, 0),) * 3,
            ((True, 0, 0), (0, 0, 0), (0, 0, 0)),
            ((-1, 0, 0), (0, 1, 0), (0, 0, 1)),
        ):
            with self.subTest(counts=counts), self.assertRaises(RewardValidationError):
                macro_f1_from_counts(counts)

    def test_supported_probability_shapes_and_ties(self):
        probabilities = np.array([[0.2, 0.7, 0.1], [0.4, 0.4, 0.2]])
        for values in (probabilities, probabilities.ravel()):
            matrix, labels = decode_probabilities(values, 2)
            np.testing.assert_array_equal(matrix, probabilities)
            np.testing.assert_array_equal(labels, [1, 0])

    def test_unsupported_predictions(self):
        for values in (
            [0, 1],
            [[0.5, 0.5]],
            [[0.1, 0.1, 0.1]],
            [[np.nan, 0, 1]],
            [[-1, 1, 1]],
            [[[1, 0, 0]]],
            [["1", "0", "0"]],
        ):
            with self.subTest(values=values), self.assertRaises(RewardValidationError):
                decode_probabilities(values, 1)


class RewardEvaluationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.temporary = tempfile.TemporaryDirectory()
        base = Path(cls.temporary.name)
        cls.bundle = base / "inputs"
        cls.pin = make_bundle(cls.bundle, rounds=3)
        cls.identity, cls.registry = synthetic_context()
        cls.original = base / "original"
        with patch.dict(os.environ, {"V7_PHASE_GATEWAY": ""}):
            cls.training_result = run_offline(
                bundle_root=cls.bundle,
                expected_manifest_sha256=cls.pin,
                identity=cls.identity,
                registry=cls.registry,
                output=cls.original,
            )

    @classmethod
    def tearDownClass(cls):
        cls.temporary.cleanup()

    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.base = Path(temp.name)
        self.root, self.inputs = self.base / "run", self.base / "inputs"
        shutil.copytree(self.original, self.root)
        shutil.copytree(self.bundle, self.inputs)
        self.coalitions = reconstruct_coalitions(
            evidence_root=self.root,
            identity=self.identity,
            registry=self.registry,
            round_id=2,
            expected_run_manifest_sha256=self.training_result.run_manifest.sha256,
            expected_round_manifest_sha256=self.training_result.round_manifests[
                1
            ].sha256,
        )

    def evaluate(self, **changes):
        args = dict(
            coalitions=self.coalitions,
            evidence_root=self.root,
            bundle_root=self.inputs,
            registry=self.registry,
        )
        args.update(changes)
        return evaluate_coalitions(**args)

    def assert_held(self, **changes):
        result = self.evaluate(**changes)
        self.assertIs(result.status, EvaluationStatus.HELD)
        self.assertEqual(result.scores, ())
        self.assertIsNone(result.baseline_macro_f1)
        self.assertTrue(result.hold_reason)

    def loader_refs(self):
        return read_json((self.root / "input_references.json").read_bytes())

    def repin_loader_inputs(self):
        manifest = read_json((self.inputs / "manifest.json").read_bytes())
        for filename in (
            "shared_human_validation.csv",
            "preprocessor.joblib",
            "feature_schema.json",
        ):
            manifest["files"][filename] = digest((self.inputs / filename).read_bytes())
        (self.inputs / "manifest.json").write_bytes(json_bytes(manifest))
        return {
            key: {
                "path": value["path"],
                "sha256": digest((self.inputs / value["path"]).read_bytes()),
            }
            for key, value in self.loader_refs().items()
        }

    def test_full_path_complete_eight_exact_utilities(self):
        result = self.evaluate()
        self.assertIs(result.status, EvaluationStatus.COMPLETE, result.hold_reason)
        self.assertEqual(len(result.scores), 8)
        self.assertEqual(result.scores[0].utility, Fraction())
        self.assertEqual(result.sample_count, 18)
        self.assertEqual(result.class_labels, (0, 1, 2))
        self.assertEqual(result.zero_division, 0)
        self.assertEqual(
            result.validation_reference.sha256,
            self.loader_refs()["validation"]["sha256"],
        )
        for score, model in zip(result.scores, self.coalitions.models):
            self.assertEqual(score.model_sha256, model.model_sha256)
            self.assertEqual(sum(map(sum, score.confusion_counts)), 18)
            self.assertEqual(score.utility, score.macro_f1 - result.baseline_macro_f1)

    def test_same_matrix_for_all_predictions_and_full_consistency(self):
        import xgboost as xgb

        original = xgb.Booster.predict
        seen = []

        def observe(model, matrix, *args, **kwargs):
            seen.append(id(matrix))
            return original(model, matrix, *args, **kwargs)

        with patch.object(xgb.Booster, "predict", observe):
            result = self.evaluate()
        self.assertIs(result.status, EvaluationStatus.COMPLETE)
        self.assertEqual(len(seen), 9)
        self.assertEqual(len(set(seen)), 1)
        self.assertIn(
            "full_predictions_match_post_model_and_saved_predictions",
            result.verification_details,
        )

    def test_deterministic_immutable_and_input_order_independent(self):
        result = self.evaluate()
        reversed_models = replace(
            self.coalitions, models=tuple(reversed(self.coalitions.models))
        )
        self.assertEqual(result, self.evaluate(coalitions=reversed_models))
        self.assertEqual(result, self.evaluate())
        with self.assertRaises(FrozenInstanceError):
            result.scores = ()

    def test_round3_full_path(self):
        coalitions = reconstruct_coalitions(
            evidence_root=self.root,
            identity=self.identity,
            registry=self.registry,
            round_id=3,
            expected_run_manifest_sha256=self.training_result.run_manifest.sha256,
            expected_round_manifest_sha256=self.training_result.round_manifests[
                2
            ].sha256,
        )
        self.assertIs(
            self.evaluate(coalitions=coalitions).status, EvaluationStatus.COMPLETE
        )

    def test_signed_positive_zero_negative_record_utilities(self):
        result = self.evaluate()
        counts = (
            ((1, 0, 0), (0, 1, 0), (0, 0, 1)),
            ((1, 0, 0), (0, 0, 1), (0, 0, 1)),
            ((0, 1, 0), (0, 0, 1), (1, 0, 0)),
        )
        baseline = macro_f1_from_counts(counts[1])
        changed = []
        for i, score in enumerate(result.scores):
            chosen = counts[1] if i == 0 else counts[(i - 1) % 3]
            metric = macro_f1_from_counts(chosen)
            changed.append(
                CoalitionScore(
                    score.coalition_id,
                    score.agency_ids,
                    score.model_sha256,
                    chosen,
                    metric,
                    metric - baseline,
                )
            )
        illustrative = replace(
            result, baseline_macro_f1=baseline, scores=tuple(changed), sample_count=3
        )
        self.assertGreater(illustrative.scores[1].utility, 0)
        self.assertEqual(illustrative.scores[2].utility, 0)
        self.assertLess(illustrative.scores[3].utility, 0)

    def test_missing_modified_validation_and_preprocessing_hold(self):
        for name in (
            "shared_human_validation.csv",
            "preprocessor.joblib",
            "feature_schema.json",
        ):
            path = self.inputs / name
            original = path.read_bytes()
            path.unlink()
            self.assert_held()
            path.write_bytes(b"changed")
            self.assert_held()
            path.write_bytes(original)

    def test_wrong_validation_input_root_holds(self):
        self.assert_held(bundle_root=self.base / "missing")

    def test_wrong_run_round_scope_and_policy_hold(self):
        for changes in (
            {"identity": replace(self.identity, run_id="wrong")},
            {"identity": replace(self.identity, scope=CalculationScope.COMPARISON)},
            {"round_id": 3},
        ):
            self.assert_held(coalitions=replace(self.coalitions, **changes))
        policy = load_policy(
            Path(__file__).resolve().parents[1] / "reward_configs/adaptive_v1.json"
        )
        self.assert_held(policy=replace(policy, precision=Decimal("0.001")))

    def test_round1_is_rejected(self):
        with self.assertRaises(RewardValidationError):
            replace(self.coalitions, round_id=1)

    def test_held_reconstruction_and_missing_model_rejected(self):
        held = replace(
            self.coalitions,
            status=CoalitionStatus.HELD,
            models=(),
            failure_reason="missing model",
        )
        self.assert_held(coalitions=held)
        with self.assertRaises(RewardValidationError):
            replace(self.coalitions, models=self.coalitions.models[:-1])

    def test_model_failure_and_interruption_never_finalize_partial_scores(self):
        import xgboost as xgb

        original = xgb.Booster.predict
        for error in (ValueError("failed prediction"), KeyboardInterrupt()):
            calls = 0

            def failure(model, matrix, *args, **kwargs):
                nonlocal calls
                calls += 1
                if calls == 4:
                    raise error
                return original(model, matrix, *args, **kwargs)

            with patch.object(xgb.Booster, "predict", failure):
                self.assert_held()

    def test_full_prediction_mismatch_holds(self):
        import xgboost as xgb

        original = xgb.Booster.predict
        calls = 0

        def failure(model, matrix, *args, **kwargs):
            nonlocal calls
            calls += 1
            values = original(model, matrix, *args, **kwargs)
            return values[:, ::-1].copy() if calls == 9 else values

        with patch.object(xgb.Booster, "predict", failure):
            self.assert_held()

    def test_invalid_model_output_holds(self):
        with patch("xgboost.Booster.predict", return_value=np.zeros(18)):
            self.assert_held()

    def test_saved_prediction_mismatch_holds_even_when_rehashed(self):
        directory = self.root / "rounds/round_000002"
        path = directory / "validation_predictions.json"
        values = np.asarray(read_json(path.read_bytes()))[:, ::-1].tolist()
        path.write_bytes(json_bytes(values))
        manifest_path = directory / "manifest.json"
        manifest = read_json(manifest_path.read_bytes())
        manifest["validation_predictions"]["sha256"] = digest(path.read_bytes())
        manifest_path.write_bytes(json_bytes(manifest))
        reference = replace(
            self.coalitions.evidence_reference,
            sha256=digest(manifest_path.read_bytes()),
        )
        self.assert_held(
            coalitions=replace(self.coalitions, evidence_reference=reference)
        )

    def test_incompatible_feature_dimension_holds(self):
        import xgboost as xgb

        matrix = xgb.DMatrix(np.ones((18, 2)), label=np.tile([0, 1, 2], 6))
        with patch("src.v7_bundle.Bundle.matrix", return_value=matrix):
            self.assert_held()

    def test_unsafe_or_wrong_preprocessor_reference_rejected(self):
        refs = self.loader_refs()
        refs["preprocessor"]["path"] = "../preprocessor.joblib"
        with self.assertRaises(RewardValidationError):
            _validation_matrix(self.inputs, refs)

    def test_no_partial_or_invalid_output_records(self):
        result = self.evaluate()
        for changes in (
            {"scores": result.scores[:-1]},
            {"sample_count": 19},
            {"class_labels": (0, 1)},
            {"zero_division": 1},
            {"baseline_macro_f1": Fraction(1)},
            {
                "scores": (replace(result.scores[0], utility=Fraction(1)),)
                + result.scores[1:]
            },
        ):
            with (
                self.subTest(changes=tuple(changes)),
                self.assertRaises(RewardValidationError),
            ):
                replace(result, **changes)

    def test_historical_metric_is_reported_not_used_as_utility(self):
        result = self.evaluate()
        self.assertIsNotNone(result.historical_full_macro_f1)
        self.assertIn("agree", result.historical_metric_note)
        self.assertEqual(result.scores[0].utility, Fraction())

    def test_exact_json_report_does_not_round_or_mutate_scores(self):
        result = self.evaluate()
        report = read_json(json_bytes(result.to_dict()))
        for score, saved in zip(result.scores, report["scores"]):
            self.assertEqual(Fraction(**saved["macro_f1"]), score.macro_f1)
            self.assertEqual(Fraction(**saved["utility"]), score.utility)
        report["scores"].clear()
        self.assertEqual(len(result.scores), 8)

    def test_empty_validation_and_duplicate_columns_rejected(self):
        path = self.inputs / "shared_human_validation.csv"
        original = path.read_bytes()
        header = original.splitlines()[0]
        for contents in (header + b"\n", original.replace(b"f0,f1,f2", b"f0,f0,f2", 1)):
            path.write_bytes(contents)
            with self.assertRaises(RewardValidationError):
                _validation_matrix(self.inputs, self.repin_loader_inputs())

    def test_invalid_labels_human_flags_and_preprocessor_order(self):
        import pandas as pd

        original = (self.inputs / "shared_human_validation.csv").read_bytes()
        for column, value in (
            ("y_encoded", 0.5),
            ("y_encoded", 3),
            ("has_cadt_predicted", 1),
            ("has_human_rating", 0),
            ("split", "train"),
        ):
            frame = pd.read_csv(self.inputs / "shared_human_validation.csv")
            if isinstance(value, float):
                frame[column] = frame[column].astype(float)
            frame.loc[0, column] = value
            frame.to_csv(self.inputs / "shared_human_validation.csv", index=False)
            with (
                self.subTest(column=column, value=value),
                self.assertRaises((RewardValidationError, ValueError)),
            ):
                _validation_matrix(self.inputs, self.repin_loader_inputs())
            (self.inputs / "shared_human_validation.csv").write_bytes(original)
        schema = self.inputs / "feature_schema.json"
        schema.write_bytes(
            json_bytes(
                {"included_numeric": ["f1", "f0", "f2"], "included_categorical": []}
            )
        )
        with self.assertRaises(RewardValidationError):
            _validation_matrix(self.inputs, self.repin_loader_inputs())

    def test_no_refit_training_network_blockchain_or_writes(self):
        before = {
            str(p): p.read_bytes()
            for directory in (self.root, self.inputs)
            for p in directory.rglob("*")
            if p.is_file()
        }
        targets = (
            "xgboost.train",
            "src.client.FlowerClient.fit",
            "src.task.local_boost_and_slice",
            "src.task.evaluate_booster",
            "sklearn.preprocessing.StandardScaler.fit",
            "src.v7_runtime.server_components",
            "src.v7_runtime.V7Shapley.close_round",
            "src.v7_runtime.V7Shapley.create_coalitions",
            "src.server._safe_swarm_distribute",
            "src.server._submit_contract_transaction",
            "src.server._get_or_deploy_swarm",
            "web3.eth.Eth.send_transaction",
            "web3.eth.Eth.send_raw_transaction",
            "eth_account.Account.sign_transaction",
            "socket.socket.connect",
            "socket.socket.connect_ex",
            "urllib.request.urlopen",
        )
        import pandas as pd

        original = pd.read_csv

        def csv_guard(source, *args, **kwargs):
            self.assertTrue(hasattr(source, "read"), "unexpected dataset path read")
            return original(source, *args, **kwargs)

        with ExitStack() as stack:
            guards = [
                stack.enter_context(
                    patch(t, side_effect=AssertionError("forbidden: " + t))
                )
                for t in targets
            ]
            stack.enter_context(patch("pandas.read_csv", side_effect=csv_guard))
            self.assertIs(self.evaluate().status, EvaluationStatus.COMPLETE)
            for guard in guards:
                guard.assert_not_called()
        after = {
            str(p): p.read_bytes()
            for directory in (self.root, self.inputs)
            for p in directory.rglob("*")
            if p.is_file()
        }
        self.assertEqual(before, after)
