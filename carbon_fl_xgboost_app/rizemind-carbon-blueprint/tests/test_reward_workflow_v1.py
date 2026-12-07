"""New orchestration runs only tiny temporary synthetic training/evidence."""

import tempfile
import unittest
from fractions import Fraction
from pathlib import Path
from unittest.mock import patch

from scripts import aggregate_rewards_v1 as aggregate
from scripts import matched_baseline_v1 as baseline
from scripts import reward_analysis_v1 as analysis
from scripts import reward_workflow_v1 as wf
from src.rewards.schema import RewardValidationError
from tests.reward_workflow_fixtures import descriptor, fixture, save


class WorkflowIntegrationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.temp = tempfile.TemporaryDirectory()
        cls.addClassCleanup(cls.temp.cleanup)
        cls.root = Path(cls.temp.name)
        cls.normal = fixture(cls.root / "normal")
        cls.early = fixture(cls.root / "early", 123, early=True, prospective=True)
        cls.refs = [descriptor(cls.normal), descriptor(cls.early)]

    def test_maximum_completion(self):
        self.assertEqual(
            wf.read_json((self.normal["root"] / "results/status.json").read_bytes())[
                "actual_rounds"
            ],
            3,
        )

    def test_early_stopping_dynamic_rounds(self):
        self.assertEqual(
            wf.read_json((self.early["root"] / "results/status.json").read_bytes())[
                "actual_rounds"
            ],
            2,
        )

    def test_exact_budget(self):
        v = wf.read_json(
            (self.normal["root"] / "results/accumulation.json").read_bytes()
        )
        self.assertEqual(v["total_budget_units"], 30000)

    def test_prospective_resolution(self):
        v = wf.read_json(
            (
                self.early["root"] / "results/resolved_budget_schedule_v1.json"
            ).read_bytes()
        )
        self.assertEqual(v["payload"]["total_budget_units"], 20000)
        self.assertEqual(
            v["payload"]["prospective_reference"]["sha256"], self.early["auth_pin"]
        )

    def test_round_one_equal_no_shapley(self):
        v = wf.read_json(
            (self.normal["root"] / "results/round_000001_allocation.json").read_bytes()
        )
        self.assertEqual(sorted(n for _, n in v["payments"]), [3333, 3333, 3334])
        self.assertFalse(
            (self.normal["root"] / "results/round_000001_shapley.json").exists()
        )

    def test_exact_efficiency(self):
        v = wf.read_json(
            (self.normal["root"] / "results/round_000002_shapley.json").read_bytes()
        )
        self.assertTrue(v["efficiency_verified"])
        self.assertEqual(len(v["source_utilities"]["scores"]), 8)
        for score in v["source_utilities"]["scores"]:
            model = self.normal["root"] / "results" / score["model_reference"]["path"]
            self.assertEqual(
                wf.digest(model.read_bytes()), score["model_reference"]["sha256"]
            )

    def test_negative_signed_values_preserved(self):
        values = []
        for round_id in (2, 3):
            signed = wf.read_json(
                (
                    self.normal["root"] / f"results/round_{round_id:06d}_shapley.json"
                ).read_bytes()
            )
            allocation = wf.read_json(
                (
                    self.normal["root"]
                    / f"results/round_{round_id:06d}_allocation.json"
                ).read_bytes()
            )
            self.assertEqual(
                signed["contributions"],
                allocation["source_attribution"]["contributions"],
            )
            values.extend(
                c["signed_value"]["numerator"] for c in signed["contributions"]
            )
        self.assertTrue(any(value < 0 for value in values))

    def test_no_positive_fallback(self):
        v = wf.read_json(
            (self.early["root"] / "results/round_000002_allocation.json").read_bytes()
        )
        self.assertEqual(v["retained_units"], 8000)

    def test_all_downstream_reports_exported(self):
        for name in (
            "accumulation",
            "completion",
            "settlement",
            "fairness",
            "comparison",
        ):
            for extension in ("json", "md", "csv"):
                self.assertTrue(
                    (
                        self.normal["root"] / f"results/{name}_report.{extension}"
                    ).is_file()
                )

    def test_nonpayable_unapproved_draft(self):
        v = wf.read_json((self.normal["root"] / "results/settlement.json").read_bytes())
        self.assertEqual(v["status"], "draft_nonpayable")
        self.assertFalse(v["draft"]["payment_authorized"])

    def test_two_seed_source_bound_aggregation(self):
        result = aggregate.aggregate(self.refs)
        self.assertEqual(result["sample_size"], 2)
        self.assertEqual(result["missing_seeds"], (2026, 777, 1001))
        self.assertEqual([r["executed_rounds"] for r in result["seeds"]], [3, 2])
        self.assertEqual(result["statistics"]["retention_fraction"]["n"], 2)
        for row in result["seeds"]:
            self.assertEqual(
                row["allocation_percentage"], row["allocation_fraction"] * 100
            )
            self.assertEqual(
                row["allocation_percentage"] + row["retention_percentage"], 100
            )

    def test_five_seed_aggregation(self):
        others = [
            descriptor(fixture(self.root / f"other_{seed}", seed))
            for seed in (2026, 777, 1001)
        ]
        result = aggregate.aggregate(self.refs + others)
        self.assertEqual(result["sample_size"], 5)
        self.assertTrue(result["complete_study"])
        self.assertEqual(result["missing_seeds"], ())
        for count in (3, 4):
            subset = aggregate.aggregate((self.refs + others)[:count])
            self.assertEqual(subset["sample_size"], count)
            self.assertEqual(len(subset["missing_seeds"]), 5 - count)

    def test_statistics_exact(self):
        v = aggregate.statistics((Fraction(1, 2), Fraction(1, 4)))
        self.assertEqual(v["mean"], Fraction(3, 8))
        self.assertEqual(v["population_variance"], Fraction(1, 64))

    def test_empty_statistics_unknown(self):
        self.assertIsNone(aggregate.statistics((None,))["mean"])

    def test_statistics_decimal_context_independent(self):
        from decimal import ROUND_UP, localcontext

        values = (Fraction(1, 7), Fraction(1, 3))
        expected = aggregate.statistics(values)
        with localcontext() as ctx:
            ctx.prec, ctx.rounding = 3, ROUND_UP
            self.assertEqual(expected, aggregate.statistics(values))

    def test_baseline_independent_verification(self):
        c = self.normal
        result = baseline.verify(
            c["baseline_config"],
            c["baseline_pin"],
            c["config"]["baseline"]["inventory_reference"],
        )
        self.assertEqual(result["classification"], "verified_exact_comparable")

    def test_baseline_to_capture_binding(self):
        from scripts import guarded_reward_capture_v4 as guarded_driver

        c = fixture(self.root / "binding_2026", 2026, prospective=True, execute=False)
        attempt = self.root / "future_capture_2026"
        guarded = dict(
            schema_version="guarded_capture_v4",
            identity=c["config"]["identity"],
            bundle_root=c["config"]["bundle_root"],
            manifest_sha256=c["config"]["manifest_sha256"],
            source_sha256=c["config"]["source_sha256"],
            registry_reference=c["config"]["registry_reference"],
            baseline_root=c["config"]["baseline"]["root"],
            baseline_inventory_reference=c["config"]["baseline"]["inventory_reference"],
            prospective_reference=c["config"]["budget"]["reference"],
            attempt_directory=str(attempt),
            diagnostics_directory=str(attempt / "handle_diagnostics"),
            wrapper_sha256=wf.digest(Path(guarded_driver.__file__).read_bytes()),
            minimum_free_bytes=1,
            nonpayable=True,
        )
        result = baseline.bind_capture(
            c["baseline_config"],
            c["baseline_pin"],
            c["config"]["baseline"]["inventory_reference"],
            guarded,
        )
        self.assertFalse(result["execution_enabled"])
        self.assertTrue(result["guarded_runner_verified"])

    def test_baseline_cross_seed_binding_rejected(self):
        c = self.normal
        guarded = dict(identity={**c["config"]["identity"], "seed": 123})
        with self.assertRaises(RewardValidationError):
            baseline.bind_capture(
                c["baseline_config"],
                c["baseline_pin"],
                c["config"]["baseline"]["inventory_reference"],
                guarded,
            )


class WorkflowFailureTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.temp = tempfile.TemporaryDirectory()
        cls.addClassCleanup(cls.temp.cleanup)
        cls.root = Path(cls.temp.name)
        cls.case = fixture(cls.root / "case", execute=False)

    def config_case(self, mutate):
        import copy

        config = copy.deepcopy(self.case["config"])
        mutate(config)
        file = self.root / (self._testMethodName + ".json")
        return file, save(file, config)["sha256"]

    def fails(self, mutate):
        file, pin = self.config_case(mutate)
        with self.assertRaises((RewardValidationError, FileNotFoundError)):
            analysis.verify(file, pin)
        self.assertFalse((self.case["root"] / "results").exists())

    def test_missing_baseline(self):
        self.fails(lambda c: c["baseline"].update(root=str(self.root / "absent")))

    def test_wrong_seed(self):
        self.fails(lambda c: c["identity"].update(seed=123))

    def test_source_pin(self):
        self.fails(lambda c: c.update(source_sha256={}))

    def test_wrong_budget(self):
        self.fails(lambda c: c["budget"]["reference"].update(sha256="0" * 64))

    def test_wrong_registry(self):
        self.fails(lambda c: c["registry_reference"].update(sha256="0" * 64))

    def test_wrong_terminal(self):
        self.fails(lambda c: c["terminal_reference"].update(sha256="0" * 64))

    def test_wrong_run(self):
        self.fails(lambda c: c["identity"].update(run_id="other_run"))

    def test_unsafe_output(self):
        self.fails(lambda c: c.update(output=str(wf.PROJECT / "artifacts/unsafe")))

    def test_unknown_budget_kind(self):
        self.fails(lambda c: c["budget"].update(kind="implicit"))

    def test_payable_rejected(self):
        self.fails(lambda c: c.update(nonpayable=False))

    def test_unknown_config_field(self):
        self.fails(lambda c: c.update(blockchain=True))

    def test_analysis_requires_approval(self):
        with self.assertRaises(RewardValidationError):
            analysis.execute(
                self.case["config_file"],
                self.case["config_ref"]["sha256"],
                approved=True,
            )

    def test_analysis_requires_execute_flag(self):
        with self.assertRaises(RewardValidationError):
            analysis.execute(
                self.case["config_file"], self.case["config_ref"]["sha256"]
            )

    def test_baseline_requires_approval(self):
        with self.assertRaises(RewardValidationError):
            baseline.execute(
                self.case["baseline_config"], self.case["baseline_pin"], approved=True
            )

    def test_network_forbidden(self):
        import socket

        with (
            wf.analysis_safety(),
            socket.socket() as sock,
            self.assertRaises(RuntimeError),
        ):
            sock.connect(("127.0.0.1", 1))

    def test_training_forbidden_in_analysis(self):
        with wf.analysis_safety(), self.assertRaises(RuntimeError):
            wf.__dict__["_load_bundle"]  # Safety context does not import a live server.
            import xgboost

            xgboost.train({})

    def test_missing_seed_report_not_fabricated(self):
        with self.assertRaises(RewardValidationError):
            aggregate.aggregate([])

    def test_invalid_aggregate_source_hash(self):
        with self.assertRaises(RewardValidationError):
            aggregate.verify_result(
                dict(path=str(self.case["config_file"]), sha256="0" * 64)
            )

    def test_model_loss_rejected(self):
        with patch.object(wf, "inventory", return_value={}):
            with self.assertRaises(RewardValidationError):
                analysis.verify(
                    self.case["config_file"], self.case["config_ref"]["sha256"]
                )

    def test_duplicate_seeds_rejected(self):
        row = dict(seed=42)
        with (
            patch.object(aggregate, "verify_result", return_value=row),
            self.assertRaises(RewardValidationError),
        ):
            aggregate.aggregate([{}, {}])

    def test_unknown_expected_seeds_rejected(self):
        with self.assertRaises(RewardValidationError):
            aggregate.aggregate([], expected_seeds=(42, 42))

    def test_changed_configuration_hash(self):
        with self.assertRaises(RewardValidationError):
            analysis.verify(self.case["config_file"], "0" * 64)

    def test_locked_final_test_path_rejected_before_read(self):
        with patch.object(
            Path, "read_bytes", side_effect=AssertionError("file must not open")
        ):
            with self.assertRaises(RewardValidationError):
                wf.pinned(
                    dict(path=str(self.root / "locked_final_test.csv"), sha256="0" * 64)
                )

    def test_orchestration_source_pin_changed(self):
        self.fails(lambda c: c.update(orchestration_sha256={}))

    def test_baseline_disk_floor_preserved(self):
        c = self.case
        with self.assertRaises(RewardValidationError):
            baseline.prepare(
                identity=c["identity"],
                bundle_root=c["config"]["bundle_root"],
                manifest_sha256=c["config"]["manifest_sha256"],
                registry_reference=c["config"]["registry_reference"],
                output=self.root / "insufficient_floor",
                destination=self.root / "insufficient_floor.json",
                minimum_free_bytes=1,
            )

    def test_preparation_protects_source_directory(self):
        c = self.case
        with self.assertRaises(RewardValidationError):
            baseline.prepare(
                identity=c["identity"],
                bundle_root=c["config"]["bundle_root"],
                manifest_sha256=c["config"]["manifest_sha256"],
                registry_reference=c["config"]["registry_reference"],
                output=self.root / "new_baseline",
                destination=wf.PROJECT / "src/UNAUTHORIZED_BASELINE_CONFIG.json",
            )

    def test_baseline_prepare_cli_does_not_train(self):
        import subprocess
        import sys

        c = self.case
        spec = dict(
            schema_version="matched_baseline_preparation_v1",
            identity={**c["config"]["identity"], "run_id": "new_cli_baseline"},
            bundle_root=c["config"]["bundle_root"],
            manifest_sha256=c["config"]["manifest_sha256"],
            registry_reference=c["config"]["registry_reference"],
            output=str(self.root / "CLI_BASELINE_NOT_EXECUTED"),
            destination=str(self.root / "cli_baseline_config.json"),
        )
        ref = save(self.root / "cli_spec.json", spec)
        result = subprocess.run(
            [
                sys.executable,
                "-m",
                "scripts.matched_baseline_v1",
                "--config",
                ref["path"],
                "--config-sha256",
                ref["sha256"],
                "--prepare",
            ],
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertTrue((self.root / "cli_baseline_config.json").exists())
        self.assertFalse((self.root / "CLI_BASELINE_NOT_EXECUTED").exists())
