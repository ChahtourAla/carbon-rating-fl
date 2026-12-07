"""Current-source counterfactual research on real temporary ledger allocations."""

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

from src.rewards.comparison import compare_policies
from src.rewards.comparison_policies import project_policy
from src.rewards.fairness_metrics import reward_gini
from src.rewards.schema import CalculationScope, TrainingStatus
from src.rewards.settlement import validate_settlement_draft
from src.rewards.storage import RewardLedger
from tests import test_reward_completion as completion_fixtures
from tests.test_reward_accumulation import adaptive, initial
from tests.test_reward_approval import action_for, policy, submit
from tests.test_reward_framework import registry_for
from tests.test_reward_settlement import make_case, prepare


def compare(helper, **kwargs):
    options = dict(terminal_reference=helper.pin)
    options.update(kwargs)
    return compare_policies(helper.ledger, helper.identity, helper.adapter, **options)


def policies(view):
    return {p.policy_id: p for p in view.policies}


class ComparisonIntegrationTests(unittest.TestCase):
    def fixture(self, **kwargs):
        kwargs.setdefault("maximum", 2)
        helper, _ = make_case(self, **kwargs)
        result = compare(helper)
        self.assertIsNotNone(result.report, result.reasons)
        return helper, result.report

    def test_verified_source_allocations(self):
        helper, report = self.fixture()
        refs = report.source.accumulation.source_allocations
        self.assertEqual(
            refs,
            tuple(
                (a.request.round_id, a.content_hash)
                for a in helper.ledger.list_allocations(helper.identity)
            ),
        )

    def test_same_round_set_for_every_primary_policy(self):
        _, report = self.fixture(maximum=3)
        self.assertEqual(report.primary.included_round_ids, (2, 3))
        self.assertTrue(
            all(
                tuple(r.request.round_id for r in p.rounds) == (2, 3)
                for p in report.primary.policies
            )
        )

    def test_common_round1_secondary(self):
        _, report = self.fixture(maximum=3)
        self.assertEqual(report.secondary.included_round_ids, (1, 2, 3))
        self.assertEqual(len({p.rounds[0].lines for p in report.secondary.policies}), 1)
        self.assertTrue(
            all(
                p.rounds[0].source_attribution_sha256 is None
                for p in report.secondary.policies
            )
        )

    def test_round1_only_secondary_available(self):
        _, report = self.fixture(maximum=1)
        self.assertEqual(report.primary.status, "unavailable")
        self.assertEqual(report.secondary.status, "available")
        self.assertFalse(report.provisional)

    def test_primary_available_without_round1(self):
        _, report = self.fixture(maximum=3, omit=(1,))
        self.assertEqual(report.primary.status, "available")
        self.assertEqual(report.secondary.status, "unavailable")
        self.assertTrue(report.provisional)

    def test_missing_adaptive_round_default_holds(self):
        helper, _ = make_case(self, maximum=4, omit=(3,))
        result = compare(helper)
        self.assertEqual(result.status, "held")
        self.assertIsNone(result.report)

    def test_missing_middle_explicit_common_view(self):
        helper, _ = make_case(self, maximum=4, omit=(3,))
        report = compare(helper, mode="common_finalized").report
        self.assertEqual(report.primary.included_round_ids, (2, 4))
        self.assertTrue(report.provisional)
        self.assertTrue(
            all(
                p.stability[0].full_budget.changes == ()
                for p in report.primary.policies
            )
        )

    def test_held_round_not_assigned_zero(self):
        helper, _ = make_case(self, maximum=3, held=(2,))
        report = compare(helper, mode="common_finalized").report
        self.assertEqual(report.primary.included_round_ids, (3,))
        self.assertEqual(report.source.accumulation.held_rounds[0][0], 2)

    def test_terminal_last_missing_round_flagged(self):
        helper, _ = make_case(self, maximum=3, omit=(3,))
        report = compare(helper, mode="common_finalized").report
        self.assertEqual(report.source.accumulation.missing_round_ids, (3,))
        self.assertTrue(report.primary.provisional)

    def test_failed_run_provisional(self):
        _, report = self.fixture(maximum=8, rounds=3, reason="failed")
        self.assertEqual(report.source.training_status, TrainingStatus.FAILED)
        self.assertTrue(report.provisional)
        self.assertEqual(report.primary.included_round_ids, (2, 3))

    def test_interrupted_run_provisional(self):
        _, report = self.fixture(maximum=8, rounds=3, reason="interrupted")
        self.assertEqual(report.source.training_status, TrainingStatus.INTERRUPTED)

    def test_early_stop_future_planned_budgets_excluded(self):
        _, report = self.fixture(maximum=10, rounds=4, reason="success_early_stop")
        self.assertEqual(
            report.source.training_status, TrainingStatus.SUCCESS_EARLY_STOP
        )
        self.assertFalse(report.provisional)
        self.assertEqual(
            {p.total_budget_units for p in report.primary.policies}, {30000}
        )

    def test_reference_rewards_and_reward_gini(self):
        _, report = self.fixture(weights=(F(8, 100), F(1, 100), F(1, 100)))
        ps = policies(report.primary)
        self.assertEqual(
            [tuple(p.total_units for p in s.participants) for s in ps.values()],
            [
                (3334, 3333, 3333),
                (8000, 1000, 1000),
                (7067, 1467, 1466),
                (6414, 1793, 1793),
            ],
        )
        self.assertEqual(
            [s.all_registered_gini.normalized for s in ps.values()],
            [F(1, 10000), F(7, 10), F(5601, 10000), F(4621, 10000)],
        )

    def test_gini_reuses_step14(self):
        _, report = self.fixture()
        for p in report.primary.policies:
            self.assertEqual(
                p.all_registered_gini,
                reward_gini(
                    tuple((s.participant_id, s.total_units) for s in p.participants)
                ),
            )

    def test_registered_zero_recipients_stay_in_gini(self):
        _, report = self.fixture(weights=(F(1, 100), F(), F()))
        contribution = policies(report.primary)["contribution_only"]
        self.assertEqual(contribution.all_registered_gini.participant_count, 3)
        self.assertEqual(contribution.all_registered_gini.normalized, 1)

    def test_eligible_only_population(self):
        helper, _ = make_case(self, maximum=1, omit=(1,))
        helper.ledger.save_allocation(
            initial(helper.registry, exclusions=((helper.registry.ids[0], "excluded"),))
        )
        report = compare(helper).report
        self.assertTrue(
            all(
                len(p.eligible_only_gini.amounts) == 2
                and len(p.all_registered_gini.amounts) == 3
                for p in report.secondary.policies
            )
        )

    def test_exact_adaptive_selected_component_parity(self):
        helper, report = self.fixture(
            maximum=3, weights=(F(8, 100), F(1, 100), F(1, 100))
        )
        selected = policies(report.primary)["adaptive"]
        for r in selected.rounds:
            lines = helper.ledger.allocation_lines(helper.identity, r.request.round_id)
            self.assertEqual(r.lines, lines)
            self.assertTrue(r.factual_selected)
        self.assertTrue(
            all(
                not r.factual_selected for r in policies(report.primary)["equal"].rounds
            )
        )

    def test_all_policies_share_attribution_and_eligibility(self):
        _, report = self.fixture()
        sources = [p.rounds[0] for p in report.primary.policies]
        self.assertEqual(len({r.source_attribution_sha256 for r in sources}), 1)
        self.assertEqual(
            len(
                {
                    tuple(
                        (
                            p.participant_id,
                            p.signed_value,
                            p.basic_eligible,
                            p.bonus_eligible,
                            p.bonus_score,
                        )
                        for p in r.lines
                    )
                    for r in sources
                }
            ),
            1,
        )

    def test_undefined_equal_alignment_not_zero(self):
        _, report = self.fixture(budget=9999, weights=(F(8, 100), F(1, 100), F(1, 100)))
        equal = policies(report.primary)["equal"]
        self.assertIsNone(equal.cumulative_signed_vs_total.spearman)
        self.assertIsNone(equal.round_fairness[0].alignment.signed_vs_total.spearman)

    def test_equal_rounding_can_create_rank_alignment_artifact(self):
        _, report = self.fixture(weights=(F(8, 100), F(1, 100), F(1, 100)))
        equal = policies(report.primary)["equal"]
        self.assertEqual(equal.cumulative_signed_vs_total.spearman, "1")
        self.assertEqual(equal.all_registered_gini.normalized, F(1, 10000))

    def test_equal_treatment_every_policy(self):
        _, report = self.fixture(maximum=3)
        self.assertTrue(
            all(
                r.equal_treatment.follows_rule
                for p in report.secondary.policies
                for r in p.round_fairness
            )
        )

    def test_constant_primary_stability(self):
        _, report = self.fixture(maximum=3)
        self.assertTrue(
            all(
                s.full_budget.variance == 0
                for p in report.primary.policies
                for s in p.stability
            )
        )

    def test_changed_contributions_stability_and_differences(self):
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
        report = compare(helper).report
        self.assertGreater(
            policies(report.primary)["adaptive"].stability[0].full_budget.variance, 0
        )
        equal_diff = report.primary.differences_from_adaptive[0]
        self.assertLess(equal_diff.stability_variance[0][1], 0)
        self.assertIn("alternative minus adaptive", equal_diff.direction)

    def test_secondary_round1_changes_stability(self):
        _, report = self.fixture(maximum=3, weights=(F(8, 100), F(1, 100), F(1, 100)))
        p = policies(report.primary)["adaptive"].stability[0]
        s = policies(report.secondary)["adaptive"].stability[0]
        self.assertEqual(p.scope, "adaptive_primary")
        self.assertEqual(s.scope, "full_run_secondary")
        self.assertNotEqual(p.full_budget.variance, s.full_budget.variance)

    def test_no_positive_payout_rates_and_retention(self):
        _, report = self.fixture(weights=(F(),) * 3)
        self.assertEqual(
            [
                (p.total_allocated_units, p.total_retained_units, p.payout_rate)
                for p in report.primary.policies
            ],
            [
                (10000, 0, F(1)),
                (0, 10000, F()),
                (2000, 8000, F(1, 5)),
                (2000, 8000, F(1, 5)),
            ],
        )

    def test_no_positive_gini_unavailable_not_zero(self):
        _, report = self.fixture(weights=(F(),) * 3)
        contribution = policies(report.primary)["contribution_only"]
        self.assertIsNone(contribution.all_registered_gini.standard)
        self.assertIsNone(contribution.stability[0].distributed_budget.mean)

    def test_zero_budget_payout_unavailable(self):
        _, report = self.fixture(budget=0)
        self.assertTrue(
            all(
                p.payout_rate is None and p.payout_availability == "zero_budget"
                for p in report.primary.policies
            )
        )

    def test_differences_direction_and_exact_values(self):
        _, report = self.fixture(weights=(F(8, 100), F(1, 100), F(1, 100)))
        equal = report.primary.differences_from_adaptive[0]
        self.assertEqual(
            tuple(v for _, v in equal.participant_reward_units), (-3080, 1540, 1540)
        )
        self.assertEqual(equal.normalized_reward_gini, F(-4620, 10000))

    def test_fallback_retained_differences(self):
        _, report = self.fixture(weights=(F(),) * 3)
        diffs = {d.policy_id: d for d in report.primary.differences_from_adaptive}
        self.assertEqual(diffs["equal"].retained_units, -8000)
        self.assertEqual(diffs["contribution_only"].retained_units, 2000)
        self.assertTrue(diffs["contribution_only"].unavailable_reasons)

    def test_dynamic_counts(self):
        for n in (1, 2, 3, 4, 5, 10):
            with self.subTest(n=n):
                _, report = self.fixture(n=n)
                self.assertTrue(
                    all(len(p.participants) == n for p in report.primary.policies)
                )

    def test_five_participants_string_client_provenance(self):
        helper, report = self.fixture(
            n=5, names=("a/team", "b/team", "c/team", "d/team", "e/team")
        )
        self.assertEqual(report.source.accumulation.adapter_id, "exact_game_fixture")
        self.assertTrue(
            all(isinstance(p.client_id, str) for p in helper.registry.participants)
        )

    def test_repeated_hash_and_json_exactness(self):
        helper, report = self.fixture()
        again = compare(helper).report
        self.assertEqual(report.content_sha256, again.content_sha256)
        data = report.to_dict()
        self.assertEqual(data["scope"], "comparison")
        json.dumps(data, allow_nan=False)

    def test_immutable_report(self):
        _, report = self.fixture()
        with self.assertRaises(FrozenInstanceError):
            report.scope = CalculationScope.SIMULATION

    def test_unknown_mode_holds(self):
        helper, _ = make_case(self, maximum=2)
        self.assertEqual(compare(helper, mode="silently_skip").status, "held")

    def test_wrong_run_holds(self):
        helper, _ = make_case(self, maximum=2)
        wrong = replace(helper.identity, run_id="different-attempt")
        self.assertIsNone(
            compare_policies(
                helper.ledger, wrong, helper.adapter, terminal_reference=helper.pin
            ).report
        )

    def test_wrong_policy_holds(self):
        helper, _ = make_case(self, maximum=2)
        wrong = replace(helper.identity, policy_version="other-policy")
        self.assertEqual(
            compare_policies(
                helper.ledger, wrong, helper.adapter, terminal_reference=helper.pin
            ).status,
            "held",
        )

    def test_comparison_scope_not_selected_source(self):
        identity = replace(registry_for(2).identity, scope=CalculationScope.COMPARISON)
        helper, _ = make_case(self, n=2, maximum=2, identity=identity)
        self.assertEqual(compare(helper).status, "held")

    def test_expected_snapshot_mismatch_holds(self):
        helper, _ = make_case(self, maximum=2)
        self.assertEqual(
            compare(helper, expected_snapshot_sha256="0" * 64).status, "held"
        )

    def test_tampered_terminal_holds(self):
        helper, _ = make_case(self, maximum=2)
        (helper.root / "terminal.json").write_bytes(b"{}")
        self.assertIsNone(compare(helper).report)

    def test_tampered_model_holds(self):
        helper, _ = make_case(self, maximum=2)
        (helper.root / "model_2.json").write_bytes(b"{}")
        self.assertEqual(compare(helper).status, "held")

    def test_corrupt_sqlite_allocation_holds_without_audit_write(self):
        helper, _ = make_case(self, maximum=2)
        c = helper.ledger._connection
        trigger = c.execute(
            "SELECT sql FROM sqlite_master WHERE name='allocation_immutable'"
        ).fetchone()[0]
        c.execute("DROP TRIGGER allocation_immutable")
        c.execute("UPDATE allocations SET payload='{}'")
        c.execute(trigger)
        before = tuple(c.iterdump())
        self.assertEqual(compare(helper).status, "held")
        self.assertEqual(tuple(c.iterdump()), before)

    def test_source_change_during_comparison_holds(self):
        helper, _ = make_case(self, maximum=2)
        changed = False

        def mutate(source, pid, **kwargs):
            nonlocal changed
            result = project_policy(source, pid, **kwargs)
            if not changed:
                changed = True
                helper.ledger.save_allocation(adaptive(helper.registry, 3))
            return result

        with patch("src.rewards.comparison.project_policy", side_effect=mutate):
            self.assertEqual(compare(helper).status, "held")

    def test_evidence_change_during_comparison_holds(self):
        helper, _ = make_case(self, maximum=2)

        def mutate(source, pid, **kwargs):
            result = project_policy(source, pid, **kwargs)
            (helper.root / "model_2.json").write_bytes(b"{}")
            return result

        with patch("src.rewards.comparison.project_policy", side_effect=mutate):
            self.assertIsNone(compare(helper).report)

    def test_read_only_ledger_and_selected_totals(self):
        helper, report = self.fixture()
        before = tuple(helper.ledger._connection.iterdump())
        files = {p: p.read_bytes() for p in helper.root.glob("*.json")}
        again = compare(helper).report
        self.assertEqual(before, tuple(helper.ledger._connection.iterdump()))
        self.assertEqual(files, {p: p.read_bytes() for p in helper.root.glob("*.json")})
        self.assertEqual(report.source.accumulation, again.source.accumulation)

    def test_counterfactual_not_a_settlement_draft(self):
        helper, report = self.fixture()
        result = validate_settlement_draft(
            report.to_dict(),
            helper.ledger,
            helper.identity,
            helper.adapter,
            terminal_reference=helper.pin,
        )
        self.assertIsNone(result.draft)
        alternative = report.primary.policies[0].rounds[0]
        result = validate_settlement_draft(
            alternative.to_dict(),
            helper.ledger,
            helper.identity,
            helper.adapter,
            terminal_reference=helper.pin,
        )
        self.assertIsNone(result.draft)

    def test_no_overall_winner_or_unimplemented_fairness_index(self):
        _, report = self.fixture()
        self.assertFalse(hasattr(report, "winner"))
        self.assertFalse(hasattr(report, "fairness_score"))
        self.assertTrue(
            all(
                any(
                    r.status == "requires_future_manipulation_experiment"
                    for r in p.manipulation_indicators
                )
                for p in report.primary.policies
            )
        )

    def test_reuse_fairness_helpers_and_no_training_or_shapley(self):
        helper, _ = make_case(self, maximum=2)
        targets = (
            "src.rewards.shapley.calculate_shapley",
            "src.rewards.allocation.allocate_adaptive",
            "src.rewards.settlement.prepare_settlement",
            "src.rewards.approval.submit_review",
            "socket.socket.connect",
        )
        with ExitStack() as stack:
            mocks = [
                stack.enter_context(
                    patch(name, side_effect=AssertionError("forbidden"))
                )
                for name in targets
            ]
            result = compare(helper)
            self.assertIsNotNone(result.report, result.reasons)
            for mocked in mocks:
                mocked.assert_not_called()

    def test_generic_module_no_model_or_network_import(self):
        script = "import sys; import src.rewards.comparison; assert not any(n in sys.modules for n in ('xgboost','web3','src.rewards.adapters.v7','src.v7_runtime'))"
        result = subprocess.run(
            [sys.executable, "-c", script],
            capture_output=True,
            text=True,
            env=os.environ.copy(),
        )
        self.assertEqual(result.returncode, 0, result.stderr)


class V7ComparisonIntegrationTests(unittest.TestCase):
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

    def test_full_normal_pipeline(self):
        helper = self.fixture()
        report = compare(helper).report
        self.assertIsNotNone(report)
        self.assertFalse(report.provisional)
        self.assertEqual(report.primary.included_round_ids, (2, 3))
        for r in policies(report.primary)["adaptive"].rounds:
            self.assertEqual(
                r.lines,
                helper.ledger.allocation_lines(helper.identity, r.request.round_id),
            )

    def test_valid_early_stop(self):
        helper = self.fixture("early")
        report = compare(helper).report
        self.assertEqual(report.primary.included_round_ids, (2,))
        self.assertEqual(report.secondary.included_round_ids, (1, 2))
        self.assertFalse(report.provisional)
        self.assertEqual(
            report.source.training_status, TrainingStatus.SUCCESS_EARLY_STOP
        )

    def test_partial_common_rounds(self):
        helper = self.fixture(omit=(2,))
        self.assertEqual(compare(helper).status, "held")
        report = compare(helper, mode="common_finalized").report
        self.assertEqual(report.primary.included_round_ids, (3,))
        self.assertTrue(report.provisional)

    def test_existing_settlement_and_review_unchanged(self):
        from src.rewards.approval import ReviewStore

        helper = self.fixture()
        draft = prepare(helper).draft
        with ReviewStore(helper.root / "reviews.sqlite3") as store:
            review = submit(store, helper, draft, action_for(draft), policy())
            self.assertTrue(review.accepted_for_offline_research)
            before = tuple(store._connection.iterdump())
            self.assertIsNotNone(compare(helper).report)
            self.assertEqual(before, tuple(store._connection.iterdump()))
            self.assertEqual(draft, prepare(helper).draft)

    def test_no_training_network_chain_final_test_or_evidence_mutation(self):
        helper = self.fixture("early")
        before = tuple(helper.ledger._connection.iterdump())
        files = {p: p.read_bytes() for p in helper.output.rglob("*") if p.is_file()}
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
            result = compare(helper)
            self.assertIsNotNone(result.report, result.reasons)
            for mocked in mocks:
                mocked.assert_not_called()
        self.assertEqual(before, tuple(helper.ledger._connection.iterdump()))
        self.assertEqual(
            files, {p: p.read_bytes() for p in helper.output.rglob("*") if p.is_file()}
        )

    def test_failed_v7_provisional(self):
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
            result = compare_policies(
                ledger,
                failed.identity,
                V7Adapter(output, bundle, registry),
                terminal_reference=pin,
            )
            self.assertIsNotNone(result.report, result.reasons)
            self.assertTrue(result.report.provisional)
            self.assertEqual(
                result.report.source.training_status, TrainingStatus.FAILED
            )


if __name__ == "__main__":
    unittest.main()
