from __future__ import annotations

import csv
import importlib.util
import json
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
class AuditOutputTests(unittest.TestCase):
    def test_strategy_exports_rizemind_audit_artifacts(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            output_dir = Path(tmpdir)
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
            booster = xgb.train(params, dmatrix, num_boost_round=1)
            model_bytes = booster.save_raw("json")

            strategy = CarbonFedXgbBagging(
                params=params,
                dval=dmatrix,
                dtest=dmatrix,
                num_class=2,
                output_dir=output_dir,
                experiment_name="rizemind-test",
                run_name="audit-test",
                partition_type="agency",
                active_agencies="calyx,bezero",
                agency_test_scope="all",
                agency_data_mode="default",
                agency_nodes_per_agency=1,
                num_rounds=2,
                local_epochs=1,
                early_stop_enabled=False,
                early_stop_metric="val_f1_macro",
                early_stop_patience=2,
                early_stop_min_delta=0.0,
                early_stop_min_rounds=1,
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
            strategy.best_model = model_bytes
            strategy.best_round = 1
            strategy.rounds_completed = 1
            strategy.history.append(
                {
                    "round": 1,
                    "val_accuracy": 0.75,
                    "val_f1_macro": 0.73,
                    "val_f1_weighted": 0.75,
                    "loss_aggregated": 0.27,
                }
            )
            strategy.set_rizemind_audit_metadata(
                {
                    "aggregator_address": "0x000000000000000000000000000000000000000a",
                    "trainer_addresses": [
                        "0x000000000000000000000000000000000000000b",
                        "0x000000000000000000000000000000000000000c",
                    ],
                    "swarm_address": "0x000000000000000000000000000000000000000d",
                }
            )
            strategy.record_contribution_round(
                round_id=1,
                trainer_scores=[
                    ("0x000000000000000000000000000000000000000b", 0.6),
                    ("0x000000000000000000000000000000000000000c", 0.4),
                ],
                model_score=0.73,
                total_contributions=1.0,
                loss=0.27,
                metrics={
                    "accuracy": 0.75,
                    "f1_macro": 0.73,
                    "f1_weighted": 0.75,
                },
                distribute_tx_hash="0xabc",
                next_round_tx_hash="0xdef",
            )

            strategy._write_outputs(model_bytes)

            run_summary = json.loads((output_dir / "run_summary.json").read_text())
            rizemind_audit = json.loads(
                (output_dir / "rizemind_audit.json").read_text()
            )
            with (output_dir / "rizemind_contributions.csv").open(
                newline="",
                encoding="utf-8",
            ) as handle:
                contribution_rows = list(csv.DictReader(handle))

            self.assertIn("rizemind", run_summary)
            self.assertEqual(
                run_summary["rizemind"]["swarm_address"],
                "0x000000000000000000000000000000000000000d",
            )
            self.assertEqual(
                rizemind_audit["blockchain"]["aggregator_address"],
                "0x000000000000000000000000000000000000000a",
            )
            self.assertEqual(len(rizemind_audit["contribution_rounds"]), 1)
            self.assertEqual(len(contribution_rows), 2)
            self.assertEqual(contribution_rows[0]["round"], "1")
            self.assertEqual(len(rizemind_audit["artifacts"]["final_model_sha256"]), 64)

    def test_distributed_finalize_writes_artifacts_for_last_round(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            output_dir = Path(tmpdir)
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
            booster = xgb.train(params, dmatrix, num_boost_round=1)
            model_bytes = booster.save_raw("json")

            strategy = CarbonFedXgbBagging(
                params=params,
                dval=dmatrix,
                dtest=dmatrix,
                num_class=2,
                output_dir=output_dir,
                experiment_name="rizemind-test",
                run_name="audit-test",
                partition_type="agency",
                active_agencies="calyx,bezero",
                agency_test_scope="all",
                agency_data_mode="default",
                agency_nodes_per_agency=1,
                num_rounds=2,
                local_epochs=1,
                early_stop_enabled=False,
                early_stop_metric="val_f1_macro",
                early_stop_patience=2,
                early_stop_min_delta=0.0,
                early_stop_min_rounds=1,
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
            strategy.global_model = model_bytes
            strategy.set_rizemind_audit_metadata(
                {
                    "aggregator_address": "0x000000000000000000000000000000000000000a",
                    "trainer_addresses": [
                        "0x000000000000000000000000000000000000000b",
                        "0x000000000000000000000000000000000000000c",
                    ],
                    "swarm_address": "0x000000000000000000000000000000000000000d",
                }
            )
            strategy.record_contribution_round(
                round_id=2,
                trainer_scores=[
                    ("0x000000000000000000000000000000000000000b", 0.5),
                    ("0x000000000000000000000000000000000000000c", 0.5),
                ],
                model_score=0.8,
                total_contributions=1.0,
                loss=0.2,
                metrics={
                    "accuracy": 0.8,
                    "f1_macro": 0.8,
                    "f1_weighted": 0.8,
                },
                distribute_tx_hash="0xabc",
                next_round_tx_hash="0xdef",
            )

            strategy.finalize_after_distributed_evaluate(
                server_round=2,
                loss=0.2,
                metrics={
                    "accuracy": 0.8,
                    "f1_macro": 0.8,
                    "f1_weighted": 0.8,
                },
            )
            strategy.finalize_if_ready(server_round=2)

            run_summary = json.loads((output_dir / "run_summary.json").read_text())
            self.assertTrue((output_dir / "final_model.json").exists())
            self.assertTrue((output_dir / "rizemind_audit.json").exists())
            self.assertTrue((output_dir / "rizemind_contributions.csv").exists())
            self.assertTrue((output_dir / "rizemind_evaluate_history.csv").exists())
            self.assertEqual(run_summary["rounds_completed"], 2)
            self.assertEqual(
                run_summary["rizemind"]["contribution_rounds_recorded"],
                1,
            )


if __name__ == "__main__":
    unittest.main()
