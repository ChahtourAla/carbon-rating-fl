"""Verified ledger/source integration, including the real synthetic V7 pipeline."""

import json
import os
import subprocess
import sys
import unittest
from contextlib import ExitStack
from dataclasses import FrozenInstanceError, replace
from fractions import Fraction as F
from pathlib import Path
from unittest.mock import patch

from src.rewards.fairness import analyze_fairness
from src.rewards.schema import CalculationScope, TrainingStatus
from src.rewards.storage import LedgerConflict, RewardLedger
from tests import test_reward_completion as completion_fixtures
from tests.test_reward_accumulation import adaptive, initial
from tests.test_reward_approval import action_for, policy, submit
from tests.test_reward_framework import observations, registry_for
from tests.test_reward_settlement import make_case, prepare


def analyze(helper, **kwargs):
    options = dict(terminal_reference=helper.pin)
    options.update(kwargs)
    return analyze_fairness(helper.ledger, helper.identity, helper.adapter, **options)


def risk(report, name):
    return next(r for r in report.manipulation_indicators if r.name == name)


class FairnessIntegrationTests(unittest.TestCase):
    def fixture(self, **kwargs):
        helper, prior = make_case(self, **kwargs)
        result = analyze(helper)
        self.assertEqual(result.status, "verified_descriptive", result.reasons)
        return helper, result.report

    def test_actual_finalized_rounds_and_cumulative_amounts(self):
        helper, report = self.fixture(maximum=3)
        self.assertEqual(report.accumulation.total_allocated_units, 30000)
        self.assertEqual(report.accumulation.included_round_ids, (1, 2, 3))
        self.assertEqual(
            tuple(p.participant_id for p in report.accumulation.participants),
            helper.registry.ids,
        )

    def test_reference_rewards_exact_gini_from_actual_calculator(self):
        helper, _ = make_case(self, maximum=2, omit=(2,))
        helper.ledger.save_allocation(
            adaptive(helper.registry, weights=(F(8, 100), F(1, 100), F(1, 100)))
        )
        report = analyze(helper).report
        r = report.rounds[1]
        self.assertEqual([p.total_units for p in r.lines], [6414, 1793, 1793])
        self.assertEqual(r.all_registered.standard, F(4621, 15000))
        self.assertEqual(r.all_registered.normalized, F(4621, 10000))

    def test_three_round_reference_cumulative(self):
        helper, _ = make_case(self, maximum=3, omit=(2, 3))
        helper.ledger.save_allocation(
            adaptive(helper.registry, 2, (F(8, 100), F(1, 100), F(1, 100)))
        )
        helper.ledger.save_allocation(
            adaptive(
                helper.registry,
                3,
                (F(41936, 1000000), F(29032, 1000000), F(29032, 1000000)),
            )
        )
        report = analyze(helper).report
        self.assertEqual(
            [p.total_units for p in report.accumulation.participants],
            [13748, 8126, 8126],
        )
        self.assertEqual(report.accumulation.total_budget_units, 30000)

    def test_primary_all_registered_includes_excluded_zero(self):
        helper, _ = make_case(self, maximum=1, omit=(1,))
        helper.ledger.save_allocation(
            initial(
                helper.registry,
                exclusions=((helper.registry.ids[0], "research exclusion"),),
            )
        )
        report = analyze(helper).report
        self.assertEqual(len(report.rounds[0].all_registered.amounts), 3)
        self.assertEqual(len(report.rounds[0].eligible_only.amounts), 2)
        self.assertEqual(report.rounds[0].all_registered.amounts[0][1], 0)

    def test_cumulative_eligible_population_union(self):
        helper, _ = make_case(self, maximum=2, omit=(1,))
        helper.ledger.save_allocation(
            initial(
                helper.registry,
                exclusions=((helper.registry.ids[0], "round-only exclusion"),),
            )
        )
        report = analyze(helper).report
        self.assertEqual(len(report.cumulative_eligible_only.amounts), 3)
        self.assertIn("at least one", report.eligible_population_definition)

    def test_basic_and_bonus_gini_separate(self):
        _, report = self.fixture(maximum=2, weights=(F(8, 100), F(1, 100), F(1, 100)))
        self.assertNotEqual(
            report.rounds[1].basic_only.standard, report.rounds[1].bonus_only.standard
        )

    def test_all_zero_reward_unavailable(self):
        _, report = self.fixture(maximum=2, budget=0)
        self.assertIsNone(report.cumulative_all_registered.standard)
        self.assertEqual(
            report.cumulative_all_registered.availability, "No rewards distributed"
        )

    def test_no_eligible_participants_retained(self):
        _, report = self.fixture(maximum=2, ineligible=True)
        self.assertEqual(report.accumulation.total_retained_units, 20000)
        self.assertEqual(
            report.cumulative_eligible_only.availability, "no_participants"
        )

    def test_negative_signed_value_basic_without_bonus(self):
        _, report = self.fixture(maximum=2, weights=(F(8, 100), F(1, 100), F(-2, 100)))
        negative = report.rounds[1].lines[-1]
        self.assertEqual(negative.signed_value, F(-2, 100))
        self.assertGreater(negative.basic_units, 0)
        self.assertEqual(negative.bonus_units, 0)
        self.assertEqual(
            report.rounds[1].alignment.signed_vs_total.inputs[-1][1], F(-2, 100)
        )

    def test_bonus_ineligible_positive_contributor(self):
        helper, _ = make_case(self, maximum=2, omit=(2,))
        decisions = list(observations(helper.registry, 2))
        decisions[0] = replace(decisions[0], bonus_allowed=False)
        helper.ledger.save_allocation(
            adaptive(helper.registry, decisions=tuple(decisions))
        )
        report = analyze(helper).report
        self.assertEqual(report.rounds[1].lines[0].bonus_units, 0)
        self.assertGreater(report.rounds[1].lines[0].signed_value, 0)
        self.assertEqual(len(report.rounds[1].alignment.payable_vs_bonus.inputs), 2)

    def test_round1_alignment_not_applicable(self):
        _, report = self.fixture(maximum=2)
        self.assertEqual(
            report.rounds[0].alignment.availability, "not_applicable_round1"
        )
        self.assertIsNone(report.rounds[0].alignment.signed_vs_total)
        self.assertIsNone(report.rounds[0].attribution_sha256)

    def test_constant_contribution_correlation_unavailable(self):
        _, report = self.fixture(maximum=2)
        self.assertIsNone(report.rounds[1].alignment.signed_vs_total.spearman)

    def test_reference_alignment_and_share_distance(self):
        _, report = self.fixture(maximum=2, weights=(F(8, 100), F(1, 100), F(1, 100)))
        a = report.rounds[1].alignment
        self.assertEqual(a.signed_vs_total.spearman, "1")
        self.assertEqual(a.payable_vs_total_shares.total_variation, F(793, 5000))
        self.assertEqual(a.payable_vs_bonus_shares.total_variation, 0)

    def test_exact_policy_entitlements_and_recorded_orders_preserved(self):
        _, report = self.fixture(maximum=2, weights=(F(8, 100), F(1, 100), F(1, 100)))
        r = report.rounds[1]
        self.assertEqual(r.exact_basic_pool_units, 3400)
        self.assertEqual(r.exact_bonus_pool_units, 6600)
        self.assertEqual(
            tuple(v for _, v in r.policy_basic_entitlements), (F(3400, 3),) * 3
        )
        self.assertEqual(
            tuple(v for _, v in r.policy_bonus_entitlements), (F(5280), F(660), F(660))
        )
        self.assertEqual(len(r.equal_treatment.basic_order), 3)

    def test_equal_treatment_rounding_all_rounds(self):
        _, report = self.fixture(maximum=3)
        self.assertTrue(all(r.equal_treatment.follows_rule for r in report.rounds))
        self.assertTrue(
            any(
                p.basic_adjustment
                for p in report.rounds[0].equal_treatment.groups[0].lines
            )
        )

    def test_negative_and_zero_share_equal_treatment_group(self):
        _, report = self.fixture(maximum=2, weights=(F(1, 100), F(-1, 100), F()))
        groups = report.rounds[1].equal_treatment.groups
        self.assertEqual(next(g.size for g in groups if not g.bonus_eligible), 2)

    def test_adaptive_stability_primary_and_full_secondary(self):
        _, report = self.fixture(maximum=3)
        self.assertEqual(
            tuple(p.round_id for p in report.adaptive_stability[0].points), (2, 3)
        )
        self.assertEqual(
            tuple(p.round_id for p in report.full_run_stability[0].points), (1, 2, 3)
        )

    def test_no_positive_fallback_stability_denominators(self):
        _, report = self.fixture(maximum=2, weights=(F(), F(), F()))
        point = report.adaptive_stability[0]
        self.assertNotEqual(point.full_budget.mean, point.distributed_budget.mean)
        self.assertEqual(report.accumulation.total_retained_units, 8000)

    def test_missing_middle_round_gap_reported(self):
        _, report = self.fixture(maximum=4, omit=(3,))
        self.assertEqual(report.accumulation.missing_round_ids, (3,))
        self.assertEqual(report.adaptive_stability[0].full_budget.changes, ())
        self.assertTrue(report.provisional)

    def test_terminal_missing_last_allocation_sets_observation_horizon(self):
        helper, _ = make_case(self, maximum=4, omit=(4,))
        result = analyze(helper)
        self.assertEqual(result.report.accumulation.missing_round_ids, (4,))
        again = analyze(
            helper, expected_snapshot_sha256=result.report.ledger_snapshot_sha256
        )
        self.assertEqual(again.status, "verified_descriptive", again.reasons)

    def test_no_finalized_allocations_does_not_invent_zero_rewards(self):
        helper, _ = make_case(self, maximum=2, omit=(1, 2))
        self.assertEqual(analyze(helper).status, "held")
        self.assertIsNone(analyze(helper).report)

    def test_held_middle_round_gap_reported(self):
        _, report = self.fixture(maximum=4, held=(3,))
        self.assertEqual(report.accumulation.held_rounds[0][0], 3)
        self.assertEqual(report.adaptive_stability[0].missing_round_ids, (3,))

    def test_failed_run_provisional_not_success(self):
        _, report = self.fixture(maximum=5, rounds=2, reason="failed")
        self.assertEqual(report.training_status, TrainingStatus.FAILED)
        self.assertFalse(report.completion_verified)
        self.assertTrue(report.provisional)

    def test_interrupted_run_provisional(self):
        _, report = self.fixture(maximum=5, rounds=2, reason="interrupted")
        self.assertEqual(report.training_status, TrainingStatus.INTERRUPTED)
        self.assertTrue(report.provisional)

    def test_successfully_early_stopped_rounds_only(self):
        _, report = self.fixture(maximum=8, rounds=4, reason="success_early_stop")
        self.assertEqual(report.training_status, TrainingStatus.SUCCESS_EARLY_STOP)
        self.assertFalse(report.provisional)
        self.assertEqual(report.accumulation.included_round_ids, (1, 2, 3, 4))

    def test_repeated_negative_history_used(self):
        _, report = self.fixture(maximum=4, weights=(F(-1, 100), F(1, 100), F()))
        indicator = risk(report, "repeated_negative_contributions")
        self.assertEqual(indicator.status, "observed_from_verified_records")
        self.assertEqual(indicator.observations[0][1], 3)

    def test_repeated_zero_history_used(self):
        _, report = self.fixture(maximum=4, weights=(F(-1, 100), F(1, 100), F()))
        indicator = risk(report, "repeated_zero_contributions")
        self.assertEqual(indicator.observations[-1][1], 3)

    def test_nonpositive_basic_risk_amount(self):
        _, report = self.fixture(maximum=2, weights=(F(),) * 3)
        indicator = risk(report, "basic_payments_without_positive_contribution")
        self.assertEqual(indicator.observations, (("basic_units", 2000),))

    def test_bonus_concentration_observed_not_attack_proof(self):
        _, report = self.fixture(maximum=2, weights=(F(1, 100), F(), F()))
        indicator = risk(report, "bonus_concentration")
        self.assertEqual(indicator.observations[0][1], 1)
        self.assertIn("no attack", indicator.limitation)

    def test_tiny_score_scale_characteristic_without_threshold(self):
        _, report = self.fixture(
            maximum=2, weights=(F(8, 10**30), F(1, 10**30), F(1, 10**30))
        )
        indicator = risk(report, "tiny_positive_scale_sensitivity")
        self.assertEqual(indicator.status, "requires_future_manipulation_experiment")
        self.assertEqual(indicator.observations[0][1], F(1, 10**29))

    def test_identity_splitting_not_claimed_detected(self):
        _, report = self.fixture(maximum=1)
        self.assertEqual(
            risk(report, "identity_splitting").status,
            "not_measurable_with_current_evidence",
        )

    def test_submission_incidents_not_fabricated(self):
        _, report = self.fixture(maximum=1)
        self.assertEqual(
            risk(report, "duplicate_or_conflicting_participation").status,
            "not_measurable_with_current_evidence",
        )

    def test_actual_duplicate_request_count_distinct_from_participation(self):
        helper, _ = make_case(self, maximum=2)
        helper.ledger.save_allocation(
            helper.ledger.get_allocation(helper.identity, 2).allocation
        )
        report = analyze(helper).report
        self.assertEqual(
            risk(report, "ledger_duplicate_or_conflict_requests").observations,
            (("count", 1),),
        )

    def test_actual_conflict_request_count(self):
        helper, _ = make_case(self, maximum=2)
        with self.assertRaises(LedgerConflict):
            helper.ledger.save_allocation(adaptive(helper.registry, budget=9999))
        self.assertEqual(
            risk(
                analyze(helper).report, "ledger_duplicate_or_conflict_requests"
            ).observations,
            (("count", 1),),
        )

    def test_dynamic_participant_counts(self):
        for n in (1, 2, 3, 4, 5, 10):
            with self.subTest(n=n):
                _, report = self.fixture(n=n, maximum=2)
                self.assertEqual(report.participant_count, n)
                self.assertEqual(len(report.adaptive_stability), n)

    def test_arbitrary_ids_and_nonnumeric_clients(self):
        helper, report = self.fixture(
            n=5, maximum=2, names=("a org", "b/org", "c-org", "d:org", "e_org")
        )
        self.assertEqual(
            tuple(p for p, _ in report.cumulative_all_registered.amounts),
            helper.registry.ids,
        )
        self.assertTrue(
            all(isinstance(p.client_id, str) for p in helper.registry.participants)
        )

    def test_report_exact_json_fraction_serialization(self):
        _, report = self.fixture(maximum=2)
        data = report.to_dict()
        self.assertEqual(data["participant_count"], 3)
        self.assertEqual(data["included_round_count"], 2)
        self.assertIn(
            "numerator",
            data["rounds"][1]["alignment"]["signed_vs_total"]["inputs"][0][1],
        )
        json.dumps(data, allow_nan=False)

    def test_deterministic_repeated_report_hash(self):
        helper, report = self.fixture(maximum=2)
        self.assertEqual(report, analyze(helper).report)
        self.assertEqual(report.content_sha256, analyze(helper).report.content_sha256)

    def test_report_immutable(self):
        _, report = self.fixture(maximum=1)
        with self.assertRaises(FrozenInstanceError):
            report.nonpayable = False

    def test_no_overall_fairness_or_manipulation_score(self):
        _, report = self.fixture(maximum=1)
        self.assertFalse(hasattr(report, "fairness_score"))
        self.assertFalse(hasattr(report, "manipulation_resistance_score"))

    def test_stale_expected_snapshot_holds(self):
        helper, _ = make_case(self, maximum=2)
        result = analyze(helper, expected_snapshot_sha256="0" * 64)
        self.assertEqual(result.status, "held")
        self.assertIsNone(result.report)

    def test_modified_terminal_holds(self):
        helper, _ = make_case(self, maximum=2)
        (helper.root / "terminal.json").write_text("{}", encoding="utf-8")
        self.assertEqual(analyze(helper).status, "held")

    def test_modified_model_evidence_holds(self):
        helper, _ = make_case(self, maximum=2)
        (helper.root / "model_1.json").write_text("{}", encoding="utf-8")
        self.assertIsNone(analyze(helper).report)

    def test_missing_evidence_holds(self):
        helper, _ = make_case(self, maximum=2)
        (helper.root / "round_2.json").unlink()
        self.assertEqual(analyze(helper).status, "held")

    def test_wrong_run_does_not_mix(self):
        helper, _ = make_case(self, maximum=2)
        identity = replace(helper.identity, run_id="another-attempt")
        result = analyze_fairness(
            helper.ledger, identity, helper.adapter, terminal_reference=helper.pin
        )
        self.assertEqual(result.status, "held")

    def test_wrong_policy_does_not_mix(self):
        helper, _ = make_case(self, maximum=2)
        identity = replace(helper.identity, policy_version="different-policy")
        self.assertIsNone(
            analyze_fairness(
                helper.ledger, identity, helper.adapter, terminal_reference=helper.pin
            ).report
        )

    def test_comparison_requires_explicit_scope(self):
        helper, _ = make_case(self, maximum=1)
        identity = replace(helper.identity, scope=CalculationScope.COMPARISON)
        self.assertEqual(
            analyze_fairness(
                helper.ledger, identity, helper.adapter, terminal_reference=helper.pin
            ).status,
            "held",
        )

    def test_explicit_comparison_report_stays_nonpayable_and_isolated(self):
        identity = replace(registry_for(2).identity, scope=CalculationScope.COMPARISON)
        helper, _ = make_case(self, maximum=2, n=2, identity=identity)
        result = analyze(helper, include_comparison=True)
        self.assertEqual(result.status, "verified_descriptive", result.reasons)
        self.assertEqual(result.report.identity.scope, CalculationScope.COMPARISON)
        self.assertTrue(result.report.nonpayable)

    def test_corrupt_ledger_detected_without_writing_audit(self):
        helper, _ = make_case(self, maximum=2)
        connection = helper.ledger._connection
        trigger = connection.execute(
            "SELECT sql FROM sqlite_master WHERE name='allocation_immutable'"
        ).fetchone()[0]
        connection.execute("DROP TRIGGER allocation_immutable")
        connection.execute("UPDATE allocations SET payload='{}'")
        connection.execute(trigger)
        before = tuple(connection.iterdump())
        self.assertEqual(analyze(helper).status, "held")
        self.assertEqual(before, tuple(connection.iterdump()))

    def test_missing_round_verifier_without_terminal_holds(self):
        helper, _ = make_case(self, maximum=2)
        self.assertEqual(analyze(helper, terminal_reference=None).status, "held")

    def test_unsupported_adapter_holds(self):
        helper, _ = make_case(self, maximum=1)
        result = analyze_fairness(
            helper.ledger, helper.identity, object(), terminal_reference=helper.pin
        )
        self.assertEqual(result.status, "held")

    def test_concurrent_new_allocation_fails_fence(self):
        helper, _ = make_case(self, maximum=3, omit=(3,))
        original = helper.adapter.verify_completion

        def changed(snapshot, terminal):
            result = original(snapshot, terminal)
            if not helper.ledger.get_allocation(helper.identity, 3):
                helper.ledger.save_allocation(adaptive(helper.registry, 3))
            return result

        with patch.object(helper.adapter, "verify_completion", side_effect=changed):
            self.assertEqual(analyze(helper).status, "held")

    def test_no_writes_to_ledger_or_sources(self):
        helper, _ = make_case(self, maximum=2)
        before = tuple(helper.ledger._connection.iterdump())
        files = {p: p.read_bytes() for p in helper.root.glob("*.json")}
        report = analyze(helper).report
        self.assertIsNotNone(report)
        self.assertEqual(before, tuple(helper.ledger._connection.iterdump()))
        self.assertEqual(files, {p: p.read_bytes() for p in helper.root.glob("*.json")})

    def test_generic_import_has_no_v7_or_xgboost_dependency(self):
        script = "import sys; import src.rewards.fairness; assert not any(n in sys.modules for n in ('xgboost','web3','src.v7_runtime','src.rewards.adapters.v7'))"
        result = subprocess.run(
            [sys.executable, "-c", script],
            capture_output=True,
            text=True,
            env=os.environ.copy(),
        )
        self.assertEqual(result.returncode, 0, result.stderr)

    def test_research_safety_guards(self):
        helper, _ = make_case(self, maximum=2)
        targets = (
            "src.rewards.shapley.calculate_shapley",
            "src.rewards.allocation.allocate_adaptive",
            "src.rewards.approval.submit_review",
            "src.rewards.settlement.prepare_settlement",
            "socket.socket.connect",
        )
        with ExitStack() as stack:
            mocks = [
                stack.enter_context(
                    patch(name, side_effect=AssertionError("forbidden"))
                )
                for name in targets
            ]
            result = analyze(helper)
            self.assertEqual(result.status, "verified_descriptive", result.reasons)
            for mocked in mocks:
                mocked.assert_not_called()


class V7FairnessIntegrationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        completion_fixtures.V7CompletionTests.setUpClass()
        cls.addClassCleanup(completion_fixtures.V7CompletionTests.doClassCleanups)

    def fixture(self, name="normal", omit=()):
        helper = completion_fixtures.V7CompletionTests()
        helper.setUp()
        self.addCleanup(helper.doCleanups)
        helper.load_case(name, omit)
        return helper

    def test_full_pipeline_training_to_settlement_to_fairness(self):
        helper = self.fixture()
        draft = prepare(helper).draft
        report = analyze(helper).report
        self.assertIsNotNone(draft)
        self.assertFalse(report.provisional)
        self.assertEqual(
            report.accumulation.total_allocated_units, draft.total_allocated_units
        )
        self.assertEqual(report.accumulation.included_round_ids, (1, 2, 3))

    def test_early_stop_earlier_checkpoint_all_executed_rewards(self):
        helper = self.fixture("early")
        draft = prepare(helper).draft
        report = analyze(helper).report
        self.assertEqual(draft.selected_round, 1)
        self.assertEqual(report.accumulation.included_round_ids, (1, 2))
        self.assertEqual(report.training_status, TrainingStatus.SUCCESS_EARLY_STOP)

    def test_round_evidence_without_terminal_is_provisional(self):
        helper = self.fixture()
        report = analyze(helper, terminal_reference=None).report
        self.assertIsNotNone(report)
        self.assertTrue(report.provisional)
        self.assertEqual(report.training_status, TrainingStatus.UNKNOWN)

    def test_missing_allocation_provisional_not_zero(self):
        helper = self.fixture(omit=(2,))
        report = analyze(helper).report
        self.assertEqual(report.accumulation.missing_round_ids, (2,))
        self.assertEqual(report.accumulation.included_round_ids, (1, 3))

    def test_existing_review_remains_unchanged(self):
        from src.rewards.approval import ReviewStore

        helper = self.fixture()
        draft = prepare(helper).draft
        with ReviewStore(helper.root / "review.sqlite3") as store:
            outcome = submit(store, helper, draft, action_for(draft), policy())
            self.assertTrue(outcome.accepted_for_offline_research)
            before = tuple(store._connection.iterdump())
            self.assertIsNotNone(analyze(helper).report)
            self.assertEqual(before, tuple(store._connection.iterdump()))

    def test_fairness_no_training_network_chain_final_test_or_source_writes(self):
        helper = self.fixture("early")
        evidence = {p: p.read_bytes() for p in helper.output.rglob("*") if p.is_file()}
        ledger = tuple(helper.ledger._connection.iterdump())
        original_open = Path.open

        def safe_open(path, *args, **kwargs):
            name = str(path).lower().replace("\\", "/")
            if "final_test" in name or "final-test" in name or "/clients/" in name:
                raise AssertionError("forbidden dataset")
            return original_open(path, *args, **kwargs)

        targets = (
            "xgboost.train",
            "src.client.FlowerClient.fit",
            "src.v7_runtime.server_components",
            "src.v7_runtime.V7Shapley.close_round",
            "src.server._safe_swarm_distribute",
            "src.server._submit_contract_transaction",
            "web3.eth.Eth.send_transaction",
            "web3.eth.Eth.send_raw_transaction",
            "eth_account.Account.sign_transaction",
            "socket.socket.connect",
            "socket.socket.connect_ex",
            "src.rewards.shapley.calculate_shapley",
            "src.rewards.allocation.allocate_adaptive",
            "src.rewards.approval.submit_review",
        )
        with ExitStack() as stack:
            mocks = [
                stack.enter_context(
                    patch(name, side_effect=AssertionError("forbidden"))
                )
                for name in targets
            ]
            stack.enter_context(patch.object(Path, "open", safe_open))
            result = analyze(helper)
            self.assertEqual(result.status, "verified_descriptive", result.reasons)
            for mocked in mocks:
                mocked.assert_not_called()
        self.assertEqual(ledger, tuple(helper.ledger._connection.iterdump()))
        self.assertEqual(
            evidence,
            {p: p.read_bytes() for p in helper.output.rglob("*") if p.is_file()},
        )

    def test_modified_v7_update_holds(self):
        helper = self.fixture()
        path = next((helper.output / "round_0002").glob("updates/*.json"), None)
        if path is None:
            path = next(
                p for p in helper.output.rglob("*.json") if "update" in str(p).lower()
            )
        path.write_bytes(b"{}")
        self.assertEqual(analyze(helper).status, "held")

    def test_v7_failed_run_preserves_accrued_rounds(self):
        from src.rewards.adapters.v7 import V7Adapter
        from src.rewards.evidence import digest
        from src.rewards.schema import ArtifactReference
        from tests.test_reward_runner import synthetic_context

        helper = completion_fixtures.V7CompletionTests()
        helper.setUp()
        self.addCleanup(helper.doCleanups)
        failed = helper.failure_case(RuntimeError)
        _, registry = synthetic_context()
        output, bundle = helper.root / "failure_run", helper.root / "failure_inputs"
        pin = ArtifactReference(
            "terminal.json", digest((output / "terminal.json").read_bytes())
        )
        with RewardLedger(helper.root / "failure.sqlite3") as ledger:
            report = analyze_fairness(
                ledger,
                failed.identity,
                V7Adapter(output, bundle, registry),
                terminal_reference=pin,
            ).report
            self.assertIsNotNone(report)
            self.assertEqual(report.training_status, TrainingStatus.FAILED)
            self.assertTrue(report.provisional)
            self.assertEqual(report.accumulation.total_budget_units, 10000)


if __name__ == "__main__":
    unittest.main()
