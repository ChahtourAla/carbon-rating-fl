from __future__ import annotations

import importlib.util
import tempfile
import unittest
from pathlib import Path

import numpy as np
from flwr.common import ndarrays_to_parameters

XGBOOST_AVAILABLE = importlib.util.find_spec("xgboost") is not None

if XGBOOST_AVAILABLE:
    import xgboost as xgb

    from src.multiclass_fedxgb_bagging import CarbonFedXgbBagging


@unittest.skipUnless(XGBOOST_AVAILABLE, "xgboost is not installed in the active env")
class CentralValidationSelectionTests(unittest.TestCase):
    def _make_strategy(
        self,
        *,
        output_dir: Path,
        early_stop_enabled: bool = True,
        early_stop_patience: int = 2,
        early_stop_min_rounds: int = 3,
    ) -> CarbonFedXgbBagging:
        features = np.array(
            [
                [0.0, 0.0],
                [1.0, 1.0],
                [0.0, 1.0],
                [1.0, 0.0],
            ],
            dtype=np.float32,
        )
        labels = np.array([0, 1, 0, 1], dtype=np.int32)
        dmatrix = xgb.DMatrix(features, label=labels)
        params = {
            "objective": "multi:softprob",
            "num_class": 2,
            "eval_metric": "mlogloss",
            "tree_method": "hist",
            "max_depth": 1,
            "eta": 1.0,
            "verbosity": 0,
        }
        return CarbonFedXgbBagging(
            params=params,
            dval=dmatrix,
            dtest=dmatrix,
            num_class=2,
            output_dir=output_dir,
            experiment_name="rizemind-test",
            run_name="selection-test",
            partition_type="agency",
            active_agencies="calyx,bezero",
            agency_test_scope="all",
            agency_data_mode="default",
            agency_nodes_per_agency=1,
            num_rounds=50,
            local_epochs=1,
            early_stop_enabled=early_stop_enabled,
            early_stop_metric="val_f1_macro",
            early_stop_patience=early_stop_patience,
            early_stop_min_delta=0.0,
            early_stop_min_rounds=early_stop_min_rounds,
            fraction_fit=1.0,
            fraction_evaluate=1.0,
            min_fit_clients=1,
            min_evaluate_clients=1,
            min_available_clients=1,
            evaluate_metrics_aggregation_fn=lambda _: {},
            initial_parameters=ndarrays_to_parameters(
                [np.array([], dtype=np.uint8)]
            ),
        )

    def test_distributed_metrics_do_not_overwrite_central_history(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            strategy = self._make_strategy(output_dir=Path(tmpdir))

            strategy._record_central_validation_state(
                server_round=1,
                loss=0.4,
                metrics={
                    "val_accuracy": 0.7,
                    "val_f1_macro": 0.6,
                    "val_f1_weighted": 0.65,
                },
                model_bytes=b"central-round-1",
            )
            strategy.finalize_after_distributed_evaluate(
                server_round=1,
                loss=0.9,
                metrics={
                    "accuracy": 0.2,
                    "f1_macro": 0.1,
                    "f1_weighted": 0.15,
                },
            )

            self.assertEqual(len(strategy.history), 1)
            self.assertEqual(strategy.history[0]["val_f1_macro"], 0.6)
            self.assertEqual(len(strategy.decentralized_history), 1)
            self.assertEqual(strategy.decentralized_history[0]["val_f1_macro"], 0.1)
            self.assertEqual(strategy.best_round, 1)
            self.assertEqual(strategy.best_model, b"central-round-1")

    def test_empty_initial_parameters_skip_central_validation(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            strategy = self._make_strategy(output_dir=Path(tmpdir))

            result = strategy._evaluate_global_model(
                server_round=0,
                parameters=ndarrays_to_parameters(
                    [np.array([], dtype=np.uint8)]
                ),
                config={},
            )

            self.assertIsNone(result)
            self.assertEqual(strategy.history, [])

    def test_central_selection_ignores_pre_min_round_improvements(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            strategy = self._make_strategy(
                output_dir=Path(tmpdir),
                early_stop_enabled=False,
                early_stop_min_rounds=3,
            )

            strategy._record_central_validation_state(
                server_round=1,
                loss=0.6,
                metrics={
                    "val_accuracy": 0.4,
                    "val_f1_macro": 0.4,
                    "val_f1_weighted": 0.4,
                },
                model_bytes=b"round-1",
            )
            strategy._record_central_validation_state(
                server_round=2,
                loss=0.2,
                metrics={
                    "val_accuracy": 0.8,
                    "val_f1_macro": 0.8,
                    "val_f1_weighted": 0.8,
                },
                model_bytes=b"round-2",
            )

            self.assertEqual(strategy.best_round, 1)
            self.assertEqual(strategy.best_model, b"round-1")

            strategy._record_central_validation_state(
                server_round=3,
                loss=0.4,
                metrics={
                    "val_accuracy": 0.6,
                    "val_f1_macro": 0.6,
                    "val_f1_weighted": 0.6,
                },
                model_bytes=b"round-3",
            )

            self.assertEqual(strategy.best_round, 3)
            self.assertEqual(strategy.best_model, b"round-3")
            self.assertEqual(strategy.best_score, 0.6)

    def test_distributed_metrics_do_not_consume_early_stop_patience(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            strategy = self._make_strategy(
                output_dir=Path(tmpdir),
                early_stop_enabled=True,
                early_stop_patience=2,
                early_stop_min_rounds=2,
            )

            strategy._record_central_validation_state(
                server_round=1,
                loss=0.5,
                metrics={
                    "val_accuracy": 0.5,
                    "val_f1_macro": 0.5,
                    "val_f1_weighted": 0.5,
                },
                model_bytes=b"round-1",
            )
            strategy.finalize_after_distributed_evaluate(
                server_round=1,
                loss=0.9,
                metrics={
                    "accuracy": 0.1,
                    "f1_macro": 0.1,
                    "f1_weighted": 0.1,
                },
            )

            strategy._record_central_validation_state(
                server_round=2,
                loss=0.51,
                metrics={
                    "val_accuracy": 0.49,
                    "val_f1_macro": 0.49,
                    "val_f1_weighted": 0.49,
                },
                model_bytes=b"round-2",
            )
            self.assertEqual(strategy.no_improve, 1)
            self.assertFalse(strategy.stopped_early)

            strategy.finalize_after_distributed_evaluate(
                server_round=2,
                loss=0.95,
                metrics={
                    "accuracy": 0.05,
                    "f1_macro": 0.05,
                    "f1_weighted": 0.05,
                },
            )
            self.assertEqual(strategy.no_improve, 1)
            self.assertFalse(strategy.stopped_early)

            strategy._record_central_validation_state(
                server_round=3,
                loss=0.52,
                metrics={
                    "val_accuracy": 0.48,
                    "val_f1_macro": 0.48,
                    "val_f1_weighted": 0.48,
                },
                model_bytes=b"round-3",
            )
            self.assertEqual(strategy.no_improve, 2)
            self.assertTrue(strategy.stopped_early)


if __name__ == "__main__":
    unittest.main()
