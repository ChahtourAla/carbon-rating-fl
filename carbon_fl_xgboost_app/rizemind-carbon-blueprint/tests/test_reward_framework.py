"""General engine tests plus a deliberately small non-FL prediction fixture adapter."""

import os
import tempfile
import unittest
from dataclasses import replace
from decimal import Decimal
from fractions import Fraction
from pathlib import Path
from unittest.mock import patch

from src.rewards.evidence import digest, document, json_bytes, read_json, read_reference
from src.rewards.framework import (
    ApproximationSettings,
    CoalitionArtifact,
    ExactLimits,
    FrameworkPolicy,
    Participant,
    ParticipantRegistry,
    Participation,
    RoundRequest,
    UtilityScore,
    UtilitySet,
    VerifiedRound,
    allocate_initial_round,
    canonical_coalition,
    check_participation,
    coalition_id,
    enumerate_coalitions,
    evaluate_round,
    reconstruct_round,
)
from src.rewards.metrics import (
    EvaluationSpec,
    MetricDirection,
    confusion_and_macro_f1,
    directed_utility,
    macro_f1_from_counts,
)
from src.rewards.schema import (
    ArtifactReference,
    CalculationScope,
    IdentityEvidenceKind,
    RewardValidationError,
    RunIdentity,
)


def registry_for(n, identity=None):
    identity = identity or RunIdentity(
        "generic", "attempt_1", "adaptive_v1", CalculationScope.SIMULATION, 10
    )
    return ParticipantRegistry(
        identity,
        "generic_registry_v1",
        tuple(
            Participant(
                f"participant-{i:02d}",
                f"simulated:org-{i}",
                f"Organization {i}",
                f"client-{i}",
            )
            for i in range(n)
        ),
    )


def observations(registry, round_id=1):
    ref = ArtifactReference("synthetic.json", "1" * 64)
    return tuple(
        Participation(
            registry.identity,
            round_id,
            registry.registry_version,
            p.participant_id,
            p.expected_identity,
            IdentityEvidenceKind.SIMULATED,
            ref,
            ref,
            True,
            True,
        )
        for p in registry.participants
    )


class LabelFixtureAdapter:
    """Test only: frozen label-vector models, not a production FL algorithm."""

    adapter_id = "synthetic_label_fixture_v1"

    def __init__(self, root, request, spec):
        self.root, self.request, self.spec = root, request, spec

    def verify_round(self, request):
        payload = read_json(read_reference(self.root, request.evidence_reference))
        read_reference(self.root, request.run_reference)
        if payload != {
            "identity": document(request.identity),
            "round_id": request.round_id,
            "ids": list(request.registry.ids),
            "completed": True,
            "policy": request.policy.policy_version,
        }:
            raise RewardValidationError(
                "fixture evidence binding or completion mismatch"
            )
        if request != self.request:
            raise RewardValidationError("fixture configured for another request")
        return VerifiedRound(
            request,
            request.evidence_reference,
            request.evidence_reference,
            observations(request.registry, request.round_id),
        )

    def reconstruct_round(self, request, limits):
        self.verify_round(request)
        truth = tuple(self.spec.labels) * 2
        models = []
        for group in enumerate_coalitions(request.registry.ids, limits):
            predictions = (
                truth if len(group) % 2 else tuple(self.spec.labels[0] for _ in truth)
            )
            raw = json_bytes(predictions)
            models.append(
                CoalitionArtifact(group, "synthetic_label_vector", raw, digest(raw))
            )
        return tuple(models)

    def evaluate_round(self, request, spec, limits):
        if spec != self.spec:
            raise RewardValidationError("unsupported fixture metric")
        evidence = self.verify_round(request)
        truth = tuple(spec.labels) * 2
        scores = []
        baseline = None
        for members in enumerate_coalitions(request.registry.ids, limits):
            # The fixture models are deterministic label vectors, not trained models.
            predictions = (
                truth if len(members) % 2 else tuple(spec.labels[0] for _ in truth)
            )
            counts, metric = confusion_and_macro_f1(truth, predictions, spec)
            baseline = metric if baseline is None else baseline
            ref = ArtifactReference(
                "fixture_model.json", digest(json_bytes(predictions))
            )
            scores.append(
                UtilityScore(
                    members,
                    ref,
                    metric,
                    directed_utility(metric, baseline, spec.direction),
                    counts,
                )
            )
        data_ref = ArtifactReference(
            "frozen_fixture_labels.json", digest(json_bytes(truth))
        )
        return UtilitySet(
            evidence,
            spec,
            data_ref,
            data_ref,
            digest(json_bytes(truth)),
            tuple(scores),
            limits,
        )


class GenericFrameworkTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name)

    def fixture(self, n=4, round_id=1, registry=None):
        registry = registry or registry_for(n)
        payload = {
            "identity": document(registry.identity),
            "round_id": round_id,
            "ids": list(registry.ids),
            "completed": True,
            "policy": "adaptive_v1",
        }
        raw = json_bytes(payload)
        path = self.root / f"round-{round_id}.json"
        path.write_bytes(raw)
        ref = ArtifactReference(path.name, digest(raw))
        request = RoundRequest(
            registry.identity,
            round_id,
            registry,
            FrameworkPolicy(),
            LabelFixtureAdapter.adapter_id,
            ref,
            ref,
        )
        adapter = LabelFixtureAdapter(
            self.root, request, EvaluationSpec("macro_f1", (0, 1, 2, 3, 4))
        )
        return adapter, request

    def test_dynamic_registries(self):
        for n in (0, 1, 2, 3, 4, 5, 10):
            with self.subTest(n=n):
                registry = registry_for(n)
                self.assertEqual(registry.count, n)
                self.assertEqual(
                    len(check_participation(registry, 1, observations(registry))), n
                )

    def test_optional_non_numeric_clients(self):
        reg = registry_for(2)
        changed = replace(
            reg,
            participants=tuple(replace(p, client_id=None) for p in reg.participants),
        )
        self.assertEqual(changed.count, 2)

    def test_duplicate_ids_identity_and_client_rejected(self):
        registry = registry_for(2)
        first, second = registry.participants
        for change in (
            {"participant_id": first.participant_id},
            {"expected_identity": first.expected_identity.upper()},
            {"client_id": first.client_id},
        ):
            with self.subTest(change=change), self.assertRaises(RewardValidationError):
                replace(registry, participants=(first, replace(second, **change)))

    def test_alias_unknown_and_wrong_run_rejected(self):
        reg = registry_for(2)
        seen = observations(reg)
        for change in (
            {"participant_id": "alias"},
            {"round_id": 2},
            {"identity": replace(reg.identity, run_id="other")},
        ):
            with self.subTest(change=change), self.assertRaises(RewardValidationError):
                check_participation(reg, 1, (replace(seen[0], **change), seen[1]))

    def test_missing_untrusted_or_claimed_identity_rejected(self):
        reg = registry_for(2)
        seen = observations(reg)
        for change in (
            {"identity_reference": None},
            {"observed_identity": None},
            {"identity_kind": IdentityEvidenceKind.CLAIMED},
            {"identity_kind": IdentityEvidenceKind.EXTERNALLY_VERIFIED},
            {"accepted": False},
        ):
            with self.subTest(change=change), self.assertRaises(RewardValidationError):
                check_participation(reg, 1, (replace(seen[0], **change), seen[1]))
        with self.assertRaises(RewardValidationError):
            check_participation(reg, 1, seen[:1])

    def test_identical_and_conflicting_duplicates(self):
        reg = registry_for(2)
        seen = observations(reg)
        self.assertEqual(check_participation(reg, 1, seen + seen), seen)
        with self.assertRaises(RewardValidationError):
            check_participation(
                reg, 1, seen + (replace(seen[0], basic_eligible=False),)
            )

    def test_generic_round1_all_counts(self):
        for n in (0, 1, 2, 3, 4, 5, 10):
            with self.subTest(n=n):
                adapter, request = self.fixture(n)
                result = allocate_initial_round(adapter, request, 10000)
                self.assertEqual(result.status, "finalized_unpaid", result.reason)
                self.assertEqual(
                    sum(v for _, v in result.payments) + result.retained_units, 10000
                )
                self.assertEqual(result.retained_units, 0 if n else 10000)
                if n:
                    values = [v for _, v in result.payments]
                    self.assertLessEqual(max(values) - min(values), 1)
                self.assertTrue(all(v == 0 for _, v in result.bonus_payments))

    def test_four_and_five_equal_payments(self):
        for n, expected in ((4, 2500), (5, 2000)):
            adapter, request = self.fixture(n)
            self.assertEqual(
                [
                    v
                    for _, v in allocate_initial_round(adapter, request, 10000).payments
                ],
                [expected] * n,
            )

    def test_small_zero_large_budget_and_precision(self):
        adapter, request = self.fixture(5)
        for budget in (0, 2, 10**50):
            result = allocate_initial_round(adapter, request, budget)
            self.assertEqual(sum(v for _, v in result.payments), budget)
            self.assertTrue(all(v >= 0 for _, v in result.payments))
        request = replace(request, policy=FrameworkPolicy(precision=Decimal("0.001")))
        adapter.request = request
        self.assertEqual(
            allocate_initial_round(adapter, request, 7).status, "finalized_unpaid"
        )

    def test_no_eligible_and_exclusions(self):
        adapter, request = self.fixture(4)
        all_excluded = tuple(
            (p, "declared research exclusion") for p in request.registry.ids
        )
        result = allocate_initial_round(
            adapter, request, 10000, exclusions=all_excluded
        )
        self.assertEqual(result.retained_units, 10000)
        one = allocate_initial_round(
            adapter, request, 10000, exclusions=all_excluded[:3]
        )
        self.assertEqual([v for _, v in one.payments], [0, 0, 0, 10000])

    def test_order_and_display_names_do_not_change_priority(self):
        adapter, request = self.fixture(5)
        original = allocate_initial_round(adapter, request, 3)
        registry = replace(
            request.registry,
            participants=tuple(
                replace(p, display_name="Renamed")
                for p in reversed(request.registry.participants)
            ),
        )
        other = replace(request, registry=registry)
        adapter.request = other
        changed = allocate_initial_round(adapter, other, 3)
        self.assertEqual(original.payments, changed.payments)
        self.assertEqual(original.allocation_id, changed.allocation_id)

    def test_missing_modified_evidence_holds_zero_budget_too(self):
        adapter, request = self.fixture(4)
        path = self.root / request.evidence_reference.path
        path.write_text("changed")
        for budget in (0, 100):
            result = allocate_initial_round(adapter, request, budget)
            self.assertEqual(result.status, "held")
            self.assertEqual(result.payments, ())

    def test_adapter_cannot_return_another_round(self):
        adapter, request = self.fixture(4)
        evidence = adapter.verify_round(request)
        with patch.object(
            adapter,
            "verify_round",
            return_value=replace(
                evidence, request=replace(request, adapter_id="other")
            ),
        ):
            self.assertEqual(
                allocate_initial_round(adapter, request, 100).status, "held"
            )

    def test_coalition_counts_empty_full_and_uniqueness(self):
        for n in (0, 1, 2, 3, 4, 5, 10):
            ids = registry_for(n).ids
            groups = enumerate_coalitions(ids)
            with self.subTest(n=n):
                self.assertEqual(len(groups), 2**n)
                self.assertEqual(groups[0], ())
                self.assertEqual(groups[-1], ids)
                self.assertEqual(len({coalition_id(g) for g in groups}), 2**n)
                self.assertEqual(groups, enumerate_coalitions(tuple(reversed(ids))))

    def test_coalition_unknown_duplicate_and_ambiguous_names(self):
        with self.assertRaises(RewardValidationError):
            canonical_coalition(("a", "b"), ("alias",))
        with self.assertRaises(RewardValidationError):
            canonical_coalition(("a", "b"), ("a", "a"))
        self.assertNotEqual(coalition_id(("a+b",)), coalition_id(("a", "b")))

    def test_resource_limits_and_disabled_approximation(self):
        with self.assertRaises(RewardValidationError):
            enumerate_coalitions(registry_for(13).ids)
        with self.assertRaises(RewardValidationError):
            enumerate_coalitions(registry_for(10).ids, ExactLimits(max_coalitions=1000))
        for kwargs in ({"method": "approximate"}, {"approximation_enabled": True}):
            with self.assertRaises(RewardValidationError):
                ExactLimits(**kwargs)

    def test_approximation_settings_are_separate_and_disabled(self):
        self.assertFalse(ApproximationSettings().enabled)
        for changes in (
            {"enabled": True},
            {"seed": 42},
            {"permutations": 100},
            {"method": "permutation"},
        ):
            with self.assertRaises(RewardValidationError):
                ApproximationSettings(**changes)

    def test_changed_payment_record_cannot_bypass_eligibility(self):
        adapter, request = self.fixture(2)
        result = allocate_initial_round(adapter, request, 3)
        with self.assertRaises(RewardValidationError):
            replace(
                result,
                payments=((request.registry.ids[0], 0), (request.registry.ids[1], 3)),
            )

    def test_generic_module_import_does_not_load_fl_or_blockchain(self):
        import subprocess
        import sys

        code = "import sys; import src.rewards.framework; forbidden={'xgboost','flwr','web3','rizemind','src.client','src.v7_runtime'}; assert not forbidden.intersection(sys.modules), forbidden.intersection(sys.modules)"
        completed = subprocess.run(
            [sys.executable, "-c", code], capture_output=True, text=True, check=False
        )
        self.assertEqual(completed.returncode, 0, completed.stderr)

    def test_synthetic_non_v7_full_utility_interfaces(self):
        adapter, request = self.fixture(4, 2)
        result = evaluate_round(adapter, request, adapter.spec)
        self.assertEqual(len(result.scores), 16)
        self.assertEqual(result.scores[0].utility, Fraction())
        self.assertTrue(any(s.utility > 0 for s in result.scores))
        self.assertEqual(result.evidence.request.registry.count, 4)
        self.assertEqual(result, evaluate_round(adapter, request, adapter.spec))

    def test_non_v7_aggregation_interface_is_separate_from_enumeration(self):
        adapter, request = self.fixture(4, 2)
        models = reconstruct_round(adapter, request)
        self.assertEqual(len(models), 16)
        self.assertTrue(all(m.model_format == "synthetic_label_vector" for m in models))
        with patch.object(adapter, "reconstruct_round", return_value=models[:-1]):
            with self.assertRaises(RewardValidationError):
                reconstruct_round(adapter, request)

    def test_incomplete_utilities_cannot_be_accepted(self):
        adapter, request = self.fixture(4, 2)
        result = evaluate_round(adapter, request, adapter.spec)
        with self.assertRaises(RewardValidationError):
            replace(result, scores=result.scores[:-1])
        with self.assertRaises(RewardValidationError):
            replace(
                result,
                scores=(replace(result.scores[0], utility=Fraction(1)),)
                + result.scores[1:],
            )

    def test_unsupported_adapter_and_spec_fail_explicitly(self):
        adapter, request = self.fixture(4, 2)
        with self.assertRaises(RewardValidationError):
            evaluate_round(
                adapter, replace(request, adapter_id="unsupported"), adapter.spec
            )
        with self.assertRaises(RewardValidationError):
            evaluate_round(adapter, request, EvaluationSpec("macro_f1", (0, 1)))

    def test_fixed_version_one_policy(self):
        policy = FrameworkPolicy()
        self.assertEqual(
            (policy.basic_min, policy.basic_max, policy.gini_weight),
            (Fraction(1, 5), Fraction(2, 5), Fraction(1, 5)),
        )
        for changes in (
            {"blockchain_execution": True},
            {"automatic_penalties": True},
            {"minimum_contribution": Fraction(1, 1000)},
            {"no_positive_retained": Fraction(0)},
            {"approximation_enabled": True},
        ):
            with self.assertRaises(RewardValidationError):
                replace(policy, **changes)


class GeneralMetricTests(unittest.TestCase):
    def test_two_three_five_classes_and_noncontiguous_labels(self):
        for labels in ((0, 1), (0, 1, 2), (0, 1, 2, 3, 4), (3, 7, 10)):
            spec = EvaluationSpec("macro_f1", labels)
            counts, score = confusion_and_macro_f1(labels, labels, spec)
            self.assertEqual(score, Fraction(1))
            self.assertEqual(len(counts), len(labels))

    def test_missing_classes_keep_declared_denominator(self):
        for n in (2, 3, 5):
            spec = EvaluationSpec("macro_f1", tuple(range(n)))
            self.assertEqual(
                confusion_and_macro_f1([0, 0], [0, 0], spec)[1], Fraction(1, n)
            )

    def test_metric_direction_without_unsupported_metric_implementations(self):
        value, base = Fraction(2, 3), Fraction(1, 2)
        self.assertEqual(
            directed_utility(value, base, MetricDirection.MAXIMIZE), Fraction(1, 6)
        )
        self.assertEqual(
            directed_utility(value, base, MetricDirection.MINIMIZE), Fraction(-1, 6)
        )
        with self.assertRaises(RewardValidationError):
            EvaluationSpec("rmse", ())
        with self.assertRaises(RewardValidationError):
            EvaluationSpec("macro_f1", (0, 1), MetricDirection.MINIMIZE)

    def test_exact_small_positive_and_negative_changes(self):
        spec = EvaluationSpec("macro_f1", (0, 1))
        n = 10**15
        baseline = macro_f1_from_counts(((n, 1), (0, n)), spec)
        better = macro_f1_from_counts(((n, 0), (0, n)), spec)
        self.assertGreater(better - baseline, 0)
        self.assertLess(better - baseline, Fraction(1, 10**10))
        self.assertLess(baseline - better, 0)

    def test_invalid_specs_and_labels(self):
        for labels in ((0,), (0, 0), (False, 1)):
            with self.assertRaises(RewardValidationError):
                EvaluationSpec("macro_f1", labels)
        with self.assertRaises(RewardValidationError):
            confusion_and_macro_f1([0, 2], [0, 0], EvaluationSpec("macro_f1", (0, 1)))


class V7AdapterTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from src.rewards.runner import run_offline
        from tests.test_reward_runner import make_bundle, synthetic_context

        cls.temporary = tempfile.TemporaryDirectory()
        root = Path(cls.temporary.name)
        cls.bundle = root / "inputs"
        cls.pin = make_bundle(cls.bundle, rounds=3)
        cls.identity, cls.registry = synthetic_context()
        cls.output = root / "output"
        with patch.dict(os.environ, {"V7_PHASE_GATEWAY": ""}):
            cls.result = run_offline(
                bundle_root=cls.bundle,
                expected_manifest_sha256=cls.pin,
                identity=cls.identity,
                registry=cls.registry,
                output=cls.output,
            )

    @classmethod
    def tearDownClass(cls):
        cls.temporary.cleanup()

    def adapter_request(self, round_id):
        from src.rewards.adapters.v7 import V7Adapter, participant_registry

        adapter = V7Adapter(self.output, self.bundle, self.registry)
        request = RoundRequest(
            self.identity,
            round_id,
            participant_registry(self.identity, self.registry),
            FrameworkPolicy(),
            adapter.adapter_id,
            self.result.run_manifest,
            self.result.round_manifests[round_id - 1],
        )
        return adapter, request

    def test_v7_round1_matches_original_reference(self):
        adapter, request = self.adapter_request(1)
        result = allocate_initial_round(
            adapter, request, 10000, reference_order=("calyx", "bezero", "sylvera")
        )
        self.assertEqual(result.status, "finalized_unpaid", result.reason)
        self.assertEqual(
            dict(result.payments), {"calyx": 3334, "bezero": 3333, "sylvera": 3333}
        )

    def test_v7_opaque_model_adapter_preserves_full_and_empty_bytes(self):
        adapter, request = self.adapter_request(2)
        models = reconstruct_round(adapter, request)
        self.assertEqual(len(models), 8)
        directory = self.output / "rounds/round_000002"
        self.assertEqual(
            models[0].payload, (directory / "starting_model.json").read_bytes()
        )
        self.assertEqual(
            models[-1].payload, (directory / "aggregated_model.json").read_bytes()
        )

    def test_v7_round2_and_round3_metric_values_unchanged(self):
        from src.rewards.coalitions import reconstruct_coalitions
        from src.rewards.evaluation import evaluate_coalitions

        for round_id in (2, 3):
            adapter, request = self.adapter_request(round_id)
            generic = evaluate_round(
                adapter, request, EvaluationSpec("macro_f1", (0, 1, 2))
            )
            self.assertEqual(len(generic.scores), 8)
            coalitions = reconstruct_coalitions(
                evidence_root=self.output,
                identity=self.identity,
                registry=self.registry,
                round_id=round_id,
                expected_run_manifest_sha256=self.result.run_manifest.sha256,
                expected_round_manifest_sha256=self.result.round_manifests[
                    round_id - 1
                ].sha256,
            )
            legacy = evaluate_coalitions(
                coalitions=coalitions,
                evidence_root=self.output,
                bundle_root=self.bundle,
                registry=self.registry,
            )
            original = {tuple(sorted(s.agency_ids)): s for s in legacy.scores}
            for score in generic.scores:
                self.assertEqual(score.metric, original[score.members].macro_f1)
                self.assertEqual(score.utility, original[score.members].utility)

    def test_v7_rejects_other_registry_and_metric(self):
        adapter, request = self.adapter_request(2)
        with self.assertRaises(RewardValidationError):
            adapter.verify_round(
                replace(request, registry=registry_for(4, self.identity))
            )
        with self.assertRaises(RewardValidationError):
            evaluate_round(
                adapter, request, EvaluationSpec("macro_f1", (0, 1, 2, 3, 4))
            )

    def test_v7_missing_or_wrong_evidence_is_not_bypassed(self):
        adapter, request = self.adapter_request(1)
        request = replace(
            request,
            evidence_reference=replace(request.evidence_reference, sha256="0" * 64),
        )
        self.assertEqual(allocate_initial_round(adapter, request, 10000).status, "held")

    def test_v7_adapter_no_training_network_blockchain_or_source_mutation(self):
        from contextlib import ExitStack

        adapter, request = self.adapter_request(2)
        before = {p: p.read_bytes() for p in self.output.rglob("*") if p.is_file()}
        targets = (
            "xgboost.train",
            "src.client.FlowerClient.fit",
            "src.task.evaluate_booster",
            "src.v7_runtime.server_components",
            "src.v7_runtime.V7Shapley.close_round",
            "src.server._safe_swarm_distribute",
            "src.server._submit_contract_transaction",
            "web3.eth.Eth.send_transaction",
            "web3.eth.Eth.send_raw_transaction",
            "eth_account.Account.sign_transaction",
            "socket.socket.connect",
            "socket.socket.connect_ex",
        )
        with ExitStack() as stack:
            mocks = [
                stack.enter_context(patch(t, side_effect=AssertionError("forbidden")))
                for t in targets
            ]
            evaluate_round(adapter, request, EvaluationSpec("macro_f1", (0, 1, 2)))
            for mocked in mocks:
                mocked.assert_not_called()
        self.assertEqual(
            before, {p: p.read_bytes() for p in self.output.rglob("*") if p.is_file()}
        )


if __name__ == "__main__":
    unittest.main()
