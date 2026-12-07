"""Metadata compatibility tests; real capture evidence is never modified."""

import math
import os
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from src.rewards.adapters.v7 import V7Adapter, _validate_stopping_configuration
from src.rewards.evidence import digest, json_bytes, read_json
from src.rewards.schema import RewardValidationError
from tests.test_reward_runner import make_bundle, synthetic_context


class StoppingMetadataTests(unittest.TestCase):
    def validate(self, value):
        _validate_stopping_configuration(
            {"patience": 15, "minimum_cycles": 15, "min_delta": value}
        )

    def test_explicit_supported(self):
        self.validate(1e-12)

    def test_historical_omission(self):
        _validate_stopping_configuration({"patience": 15, "minimum_cycles": 15})

    def test_invalid_thresholds(self):
        for value in (
            1e-11,
            0,
            0.0,
            -1e-12,
            float("nan"),
            float("inf"),
            float("-inf"),
            True,
            False,
            "1e-12",
            None,
            [],
            {},
            math.nextafter(1e-12, math.inf),
            math.nextafter(1e-12, 0.0),
        ):
            with self.subTest(value=value), self.assertRaises(RewardValidationError):
                self.validate(value)

    def test_unknown_field(self):
        with self.assertRaises(RewardValidationError):
            _validate_stopping_configuration(
                {"patience": 15, "minimum_cycles": 15, "other": 1}
            )

    def test_invalid_counters(self):
        for key in ("patience", "minimum_cycles"):
            for value in (0, -1, True, "15", 15.0):
                data = {"patience": 15, "minimum_cycles": 15}
                data[key] = value
                with self.subTest(key=key, value=value):
                    with self.assertRaises(RewardValidationError):
                        _validate_stopping_configuration(data)

    def state(self, patience=15, minimum=15):
        return SimpleNamespace(
            history=[],
            best_score=float("-inf"),
            best_round=None,
            best_model=None,
            no_improve=0,
            early_stop_min_rounds=minimum,
            early_stop_patience=patience,
            round_times=[],
            training_started=0,
        )

    def record(self, state, score):
        from src.v7_runtime import V7Strategy

        with patch("src.v7_runtime.checkpoint"):
            V7Strategy._record_central_validation_state(
                state,
                server_round=len(state.history) + 1,
                loss=0,
                metrics={"val_f1_macro": score},
                model_bytes=b"synthetic",
            )

    def test_strict_equality_not_improvement(self):
        state = self.state()
        self.record(state, 0.0)
        self.record(state, 1e-12)
        self.assertEqual((state.best_round, state.no_improve), (1, 1))

    def test_beyond_threshold_resets_counter(self):
        state = self.state()
        for score in (0.0, 0.0, math.nextafter(1e-12, math.inf)):
            self.record(state, score)
        self.assertEqual((state.best_round, state.no_improve), (3, 0))

    def test_nineteen_round_history(self):
        state = self.state()
        for r, score in enumerate([0.1, 0.2, 0.3, 0.4] + [0.39] * 15, 1):
            self.record(state, score)
            self.assertEqual(state.stopped_early, r == 19)
        self.assertEqual((state.best_round, state.no_improve), (4, 15))

    def test_minimum_cycles_gates_trigger(self):
        state = self.state(patience=1, minimum=4)
        for r in range(1, 5):
            self.record(state, 0.1)
            self.assertEqual(state.stopped_early, r == 4)

    def test_explicit_metadata_actual_capture(self):
        from src.rewards.runner import run_offline

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            bundle = root / "inputs"
            make_bundle(bundle, rounds=6, early_stop=True)
            manifest = read_json((bundle / "manifest.json").read_bytes())
            manifest["stopping"]["min_delta"] = 1e-12
            raw = json_bytes(manifest)
            (bundle / "manifest.json").write_bytes(raw)
            identity, registry = synthetic_context()
            with patch.dict(os.environ, {"V7_PHASE_GATEWAY": ""}):
                result = run_offline(
                    bundle_root=bundle,
                    expected_manifest_sha256=digest(raw),
                    identity=identity,
                    registry=registry,
                    output=root / "run",
                )
            adapter = V7Adapter(root / "run", bundle, registry)
            # Genuine captured models and terminal evidence, registered through
            # the normal ledger API; no reward coverage is invented.
            from src.rewards.adapters.v7 import participant_registry
            from src.rewards.framework import FrameworkPolicy, RoundRequest
            from src.rewards.storage import RewardLedger

            request = RoundRequest(
                identity,
                1,
                participant_registry(identity, registry),
                FrameworkPolicy(),
                adapter.adapter_id,
                result.run_manifest,
                result.round_manifests[0],
            )
            with RewardLedger(root / "ledger.sqlite3") as ledger:
                ledger.register_run(request)
                snapshot = ledger.read_run_snapshot(identity)
                termination = adapter.verify_completion(
                    snapshot, result.terminal_evidence
                )
            self.assertEqual(termination.selected_round, 1)
