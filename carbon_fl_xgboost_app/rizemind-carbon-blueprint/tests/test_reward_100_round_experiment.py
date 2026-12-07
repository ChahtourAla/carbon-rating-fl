"""100-round engineering checks use generated inputs and temporary databases only."""

import copy
import tempfile
import unittest
from fractions import Fraction
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from scripts import matched_baseline_v1 as baseline
from scripts import reward_workflow_v1 as wf
from scripts import v7_experiment_v2 as upgrade
from src.rewards.evidence import json_bytes, read_json
from src.rewards.schema import RewardValidationError
from tests.reward_100_round_fixtures import capacity_case, v7_early_case


def manifest():
    return dict(
        seed=42,
        stopping=copy.deepcopy(upgrade.STOPPING),
        final_test_features_included=False,
        files={},
        resolved_run_config={
            "comparison-cycles": 60,
            "params": {"seed": 42},
            "budget": dict(
                client_count=3,
                clients_per_server_round=3,
                comparison_cycles=60,
                server_rounds=60,
                total_client_updates=180,
                total_local_boosting_steps=180,
            ),
        },
    )


class VersionConfigurationTests(unittest.TestCase):
    def test_maximum_propagates_to_original_strategy(self):
        from src.rewards.runner import _make_strategy
        from tests.test_reward_runner import synthetic_context

        bundle = SimpleNamespace(
            manifest=dict(stopping=upgrade.STOPPING),
            params={},
            validation=lambda: "generated_validation",
            config={"comparison-cycles": 100, "local-boosting-rounds": 1},
        )
        with patch("src.v7_runtime.V7Strategy") as strategy:
            _make_strategy(bundle, synthetic_context()[0], Path("generated_output"))
        args = strategy.call_args.kwargs
        self.assertEqual(args["num_rounds"], 100)
        self.assertEqual(
            (
                args["early_stop_patience"],
                args["early_stop_min_rounds"],
                args["early_stop_min_delta"],
            ),
            (15, 15, 1e-12),
        )
        self.assertIsNone(args["dtest"])

    def test_maximum_and_derived_capacity(self):
        new = upgrade.upgraded_manifest(manifest())
        self.assertEqual(new["resolved_run_config"]["comparison-cycles"], 100)
        self.assertEqual(
            new["resolved_run_config"]["budget"]["total_client_updates"], 300
        )

    def test_original_not_mutated(self):
        old = manifest()
        before = copy.deepcopy(old)
        upgrade.upgraded_manifest(old)
        self.assertEqual(old, before)

    def test_stopping_unchanged(self):
        self.assertEqual(
            upgrade.upgraded_manifest(manifest())["stopping"], upgrade.STOPPING
        )

    def test_parameters_unchanged(self):
        self.assertEqual(
            upgrade.upgraded_manifest(manifest())["resolved_run_config"]["params"],
            {"seed": 42},
        )

    def test_wrong_original_maximum_rejected(self):
        value = manifest()
        value["resolved_run_config"]["comparison-cycles"] = 100
        with self.assertRaises(RewardValidationError):
            upgrade.upgraded_manifest(value)

    def test_changed_patience_rejected(self):
        value = manifest()
        value["stopping"]["patience"] = 20
        with self.assertRaises(RewardValidationError):
            upgrade.upgraded_manifest(value)

    def test_final_test_inclusion_rejected(self):
        value = manifest()
        value["final_test_features_included"] = True
        with self.assertRaises(RewardValidationError):
            upgrade.upgraded_manifest(value)

    def test_unknown_seed_rejected(self):
        value = manifest()
        value["seed"] = 2
        with self.assertRaises(RewardValidationError):
            upgrade.upgraded_manifest(value)

    def test_inconsistent_capacity_rejected(self):
        value = manifest()
        value["resolved_run_config"]["budget"]["server_rounds"] = 59
        with self.assertRaises(RewardValidationError):
            upgrade.upgraded_manifest(value)

    def test_all_five_seeds(self):
        for seed in upgrade.SEEDS:
            value = manifest()
            value["seed"] = seed
            self.assertEqual(upgrade.upgraded_manifest(value)["seed"], seed)

    def test_execution_mode_not_exposed(self):
        import inspect

        source = inspect.getsource(upgrade.main)
        self.assertNotIn("execute-approved", source)
        self.assertNotIn("run_offline", source)

    def test_mixed_version_rejected_before_aggregation(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            (root / "manifest.json").write_bytes(json_bytes(manifest()))
            config = dict(
                identity=dict(experiment_id=upgrade.EXPERIMENT),
                bundle_root=str(root),
                manifest_sha256=wf.reference(root / "manifest.json")["sha256"],
            )
            (root / "analysis.json").write_bytes(json_bytes(config))
            (root / "descriptor.json").write_bytes(
                json_bytes(
                    dict(analysis_configuration=wf.reference(root / "analysis.json"))
                )
            )
            with patch.object(upgrade.aggregate, "aggregate") as run:
                with self.assertRaises(RewardValidationError):
                    upgrade.verified_group(
                        [wf.reference(root / "descriptor.json")],
                        100,
                        upgrade.EXPERIMENT,
                    )
                run.assert_not_called()

    def test_paired_reporting_normalizes_unequal_durations(self):
        def row(rounds, allocated):
            return dict(
                seed=42,
                executed_rounds=rounds,
                selected_round=4,
                validation_accuracy="0.6",
                validation_macro_f1="0.5",
                allocation_fraction=Fraction(allocated, rounds * 10000),
                retention_fraction=1 - Fraction(allocated, rounds * 10000),
                no_positive_fallback_frequency=Fraction(1, rounds - 1),
                reward_gini=dict(standard=Fraction(1, 10), normalized=Fraction(3, 20)),
            )

        with (
            patch.object(upgrade, "verify_paired_sources"),
            patch.object(
                upgrade,
                "verified_group",
                side_effect=[
                    dict(result=dict(seeds=[row(19, 174000)])),
                    dict(result=dict(seeds=[row(100, 920000)])),
                ],
            ),
        ):
            result = upgrade.paired_report([], [], "original")
        self.assertEqual(result["paired_seed_count"], 1)
        delta = result["pairs"][0]["new_minus_original"]["allocation_fraction"]
        self.assertEqual(
            Fraction(delta["numerator"], delta["denominator"]),
            Fraction(23, 25) - Fraction(87, 95),
        )

    def test_pairing_never_invents_missing_seeds(self):
        with patch.object(
            upgrade,
            "verified_group",
            side_effect=[
                dict(result=dict(seeds=[dict(seed=42)])),
                dict(result=dict(seeds=[])),
            ],
        ):
            result = upgrade.paired_report([], [], "original")
        self.assertEqual(result["paired_seed_count"], 0)

    def test_paired_source_parameter_change_rejected(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            rows = []
            old = manifest()
            old["files"]["execution.json"] = "1" * 64
            new = upgrade.upgraded_manifest(old, "2" * 64)
            new["resolved_run_config"]["params"]["seed"] = 123
            for name, frozen in (("old", old), ("new", new)):
                group = root / name
                group.mkdir()
                (group / "manifest.json").write_bytes(json_bytes(frozen))
                config = dict(
                    bundle_root=str(group),
                    manifest_sha256=wf.reference(group / "manifest.json")["sha256"],
                    registry_reference=dict(sha256="3" * 64),
                    reward_policy_reference=dict(sha256="4" * 64),
                )
                (group / "analysis.json").write_bytes(json_bytes(config))
                (group / "descriptor.json").write_bytes(
                    json_bytes(
                        dict(
                            analysis_configuration=wf.reference(group / "analysis.json")
                        )
                    )
                )
                rows.append(
                    dict(descriptor_reference=wf.reference(group / "descriptor.json"))
                )
            with self.assertRaises(RewardValidationError):
                upgrade.verify_paired_sources(*rows)


class HundredRoundIntegrationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.temp = tempfile.TemporaryDirectory()
        cls.addClassCleanup(cls.temp.cleanup)
        cls.root = Path(cls.temp.name)
        cls.case = v7_early_case(cls.root / "generated_v7")
        cls.capacity = capacity_case(cls.root / "capacity")

    def test_real_generated_v7_early_stops_before_100(self):
        self.assertEqual(self.case["trained"].completed_rounds, 16)
        self.assertEqual(self.case["trained"].best_round, 1)

    def test_v7_stopping_parameters(self):
        value = read_json((self.case["root"] / "inputs/manifest.json").read_bytes())
        self.assertEqual(value["stopping"], upgrade.STOPPING)
        self.assertEqual(value["resolved_run_config"]["comparison-cycles"], 100)

    def test_prospective_uses_actual_16_not_selected_or_maximum(self):
        value = read_json(
            (
                self.case["root"] / "results/resolved_budget_schedule_v1.json"
            ).read_bytes()
        )
        self.assertEqual(value["payload"]["total_budget_units"], 160000)

    def test_prospective_frozen_maximum_is_100(self):
        value = read_json((self.case["root"] / "budget.json").read_bytes())
        self.assertEqual(value["payload"]["maximum_permitted_rounds"], 100)
        self.assertEqual(value["payload"]["rate_units"], 10000)

    def test_baseline_exact_comparable(self):
        result = baseline.verify(
            self.case["baseline_config"],
            self.case["baseline_pin"],
            wf.reference(self.case["root"] / "baseline/baseline_inventory_v1.json"),
        )
        self.assertEqual(result["classification"], "verified_exact_comparable")

    def test_100_allocations_300_lines(self):
        self.assertEqual(
            (self.capacity["rounds"], self.capacity["participant_lines"]), (100, 300)
        )

    def test_99_exact_games_792_coalitions(self):
        self.assertEqual(
            (self.capacity["adaptive_games"], self.capacity["coalition_scores"]),
            (99, 792),
        )

    def test_million_unit_reconciliation(self):
        self.assertEqual(self.capacity["budget_units"], 1000000)
        self.assertEqual(
            self.capacity["allocated_units"] + self.capacity["retained_units"], 1000000
        )

    def test_nonpayable_draft(self):
        self.assertEqual(self.capacity["settlement_status"], "draft_nonpayable")
        self.assertFalse(self.capacity["payable"])

    def test_maximum_completion_and_reports(self):
        self.assertEqual(self.capacity["completion_status"], "verified_offline")
        for name in ("fairness", "comparison", "completion", "settlement"):
            self.assertTrue((self.root / "capacity" / (name + ".json")).is_file())

    def test_full_100_can_select_earlier_checkpoint(self):
        self.assertEqual(self.capacity["selected_round"], 90)
        self.assertEqual(self.capacity["rounds"], 100)

    def test_unauthorized_baseline_still_rejected(self):
        with self.assertRaises(RewardValidationError):
            baseline.execute(
                self.case["baseline_config"], self.case["baseline_pin"], approved=False
            )
