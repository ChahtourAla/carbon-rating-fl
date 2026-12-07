"""Synthetic evidence only; authorization tests never train real research data."""

import json
import shutil
import tempfile
import unittest
from dataclasses import replace
from pathlib import Path
from unittest.mock import patch

from src.rewards.accumulation import accumulate_unpaid
from src.rewards.adapters.v7 import V7Adapter
from src.rewards.budget import canonical_hash
from src.rewards.completion import verify_completion
from src.rewards.evidence import digest, document, json_bytes
from src.rewards.framework import allocate_initial_round
from src.rewards.prospective import (
    AUTH_VERSION,
    ProspectiveAuthorization,
    load_resolved_budget,
    resolve_budget_schedule,
)
from src.rewards.schema import ArtifactReference, RewardValidationError
from src.rewards.settlement import prepare_settlement, validate_settlement_draft
from src.rewards.storage import RewardLedger, canonical_record, decode_record
from tests import test_reward_completion as completion_fixtures


def ref(path):
    return dict(path=str(path.resolve()), sha256=digest(path.read_bytes()))


def authorization_payload(identity, bundle, registry_path, *, rate=10000):
    manifest = json.loads((bundle / "manifest.json").read_text())
    return dict(
        schema_version=AUTH_VERSION,
        source_identity=document(identity),
        adapter_id="v7_xgboost_v1",
        training_policy_reference=ref(bundle / "manifest.json"),
        reward_policy_reference=dict(
            path="reward_configs/adaptive_v1.json",
            sha256=digest(Path("reward_configs/adaptive_v1.json").read_bytes()),
        ),
        registry_reference=ref(registry_path),
        input_references=[ref(bundle / name) for name in manifest["files"]]
        + [ref(bundle / "manifest.json")],
        source_references=[
            ref(Path("src") / name)
            for name in (
                "v7_runtime.py",
                "multiclass_fedxgb_bagging.py",
                "task.py",
                "client.py",
                "v7_bundle.py",
            )
        ],
        rate_units=rate,
        precision="0.01",
        minimum_executed_rounds=1,
        maximum_permitted_rounds=manifest["resolved_run_config"]["comparison-cycles"],
        maximum_rounds_path=["resolved_run_config", "comparison-cycles"],
        calculation_scope="simulation",
        nonpayable=True,
        unit_definition="virtual research units",
        approval_basis="Explicit synthetic fixture approval; never real payment authority",
    )


class ProspectiveBudgetTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        completion_fixtures.V7CompletionTests.setUpClass()
        cls.addClassCleanup(completion_fixtures.V7CompletionTests.doClassCleanups)

    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        old, self.identity, self.registry, self.training, self.requests, _ = (
            completion_fixtures.V7CompletionTests.cases["normal"]
        )
        self.bundle = self.root / "inputs"
        self.source = self.root / "capture"
        shutil.copytree(old / "inputs", self.bundle)
        shutil.copytree(old / "run", self.source)
        self.registry_path = self.root / "prospective_registry.json"
        self.registry_path.write_bytes((self.source / "registry.json").read_bytes())
        self.payload = authorization_payload(
            self.identity, self.bundle, self.registry_path
        )
        self.auth_path = self.root / "authorization.json"
        self.auth = self.write_auth()
        self.resolved_path = self.root / "resolved.json"
        self.adapter = V7Adapter(self.source, self.bundle, self.registry)

    def write_auth(self):
        pin = canonical_hash(self.payload)
        self.auth_path.write_text(
            json.dumps(dict(payload=self.payload, canonical_sha256=pin))
        )
        return ProspectiveAuthorization(str(self.auth_path), pin, self.identity)

    def resolve(self, auth=None, terminal=None):
        return resolve_budget_schedule(
            auth or self.auth,
            evidence_root=self.source,
            run_reference=self.training.run_manifest,
            terminal_reference=terminal or self.training.terminal_evidence,
            destination=self.resolved_path,
        )

    def request(self, binding, index=0):
        return replace(
            self.requests[index],
            schema_version="framework_prospective_v3",
            budget_binding=binding,
        )

    def invalid(self, key, value):
        self.payload[key] = value
        with self.assertRaises(
            (RewardValidationError, ValueError, TypeError, KeyError)
        ):
            self.write_auth()

    def test_authorization_has_no_executed_count_or_total(self):
        self.assertNotIn("executed_round_ids", self.auth.payload)
        self.assertNotIn("total_budget_units", self.auth.payload)
        self.assertFalse((self.root / "future_capture").exists())

    def test_resolved_declared_registry_matches_typed_binding(self):
        binding = self.resolve()
        envelope = json.loads(self.resolved_path.read_text())
        envelope["payload"]["registry_reference"]["sha256"] = "0" * 64
        pin = canonical_hash(envelope["payload"])
        envelope["canonical_sha256"] = pin
        self.resolved_path.write_text(json.dumps(envelope))
        with self.assertRaises(RewardValidationError):
            replace(binding, canonical_sha256=pin)

    def test_resolved_unknown_payment_field_rejected(self):
        binding = self.resolve()
        envelope = json.loads(self.resolved_path.read_text())
        envelope["payload"]["paid"] = True
        pin = canonical_hash(envelope["payload"])
        envelope["canonical_sha256"] = pin
        self.resolved_path.write_text(json.dumps(envelope))
        with self.assertRaises(RewardValidationError):
            replace(binding, canonical_sha256=pin)

    def test_positive_rate(self):
        self.assertEqual(self.auth.payload["rate_units"], 10000)

    def test_zero_rate(self):
        self.invalid("rate_units", 0)

    def test_negative_rate(self):
        self.invalid("rate_units", -1)

    def test_fractional_rate(self):
        self.invalid("rate_units", 1.5)

    def test_boolean_rate(self):
        self.invalid("rate_units", True)

    def test_rate_bound_overflow(self):
        self.invalid("rate_units", 2**63 - 1)

    def test_invalid_precision(self):
        self.invalid("precision", "0")

    def test_wrong_precision(self):
        self.invalid("precision", "0.001")

    def test_wrong_seed(self):
        with self.assertRaises(RewardValidationError):
            replace(self.auth, identity=replace(self.identity, seed=123))

    def test_wrong_run(self):
        with self.assertRaises(RewardValidationError):
            replace(self.auth, identity=replace(self.identity, run_id="wrong"))

    def test_wrong_policy_reference(self):
        self.invalid(
            "reward_policy_reference",
            dict(path="reward_configs/adaptive_v1.json", sha256="0" * 64),
        )

    def test_wrong_registry(self):
        other = self.root / "other_registry.json"
        data = json.loads(self.registry_path.read_text())
        data["registry_version"] = "different"
        other.write_bytes(json_bytes(data))
        self.payload["registry_reference"] = ref(other)
        auth = self.write_auth()
        with self.assertRaises(RewardValidationError):
            self.resolve(auth)

    def test_missing_maximum(self):
        del self.payload["maximum_permitted_rounds"]
        with self.assertRaises(RewardValidationError):
            self.write_auth()

    def test_increased_maximum(self):
        self.invalid("maximum_permitted_rounds", 4)

    def test_boolean_maximum(self):
        self.invalid("maximum_permitted_rounds", True)

    def test_wrong_bound_source(self):
        self.invalid("maximum_rounds_path", ["seed"])

    def test_unknown_terminal_pin(self):
        with self.assertRaises(RewardValidationError):
            self.resolve(terminal=ArtifactReference("terminal.json", "0" * 64))

    def test_missing_round_evidence(self):
        (self.source / "rounds/round_000002/manifest.json").unlink()
        with self.assertRaises((RewardValidationError, FileNotFoundError)):
            self.resolve()

    def test_noncontiguous_terminal(self):
        path = self.source / "terminal.json"
        data = json.loads(path.read_text())
        del data["round_manifests"][1]
        path.write_bytes(json_bytes(data))
        with self.assertRaises(RewardValidationError):
            self.resolve(
                terminal=ArtifactReference("terminal.json", digest(path.read_bytes()))
            )

    def test_at_maximum_exact_total(self):
        binding = self.resolve()
        self.assertEqual(binding.schedule, ((1, 10000), (2, 10000), (3, 10000)))
        self.assertEqual(binding.total_units, 30000)

    def test_below_maximum_uses_actual_rounds(self):
        old, identity, registry, training, _, _ = (
            completion_fixtures.V7CompletionTests.cases["early"]
        )
        auth_path = self.root / "early_authorization.json"
        payload = authorization_payload(
            identity, old / "inputs", old / "run/registry.json"
        )
        pin = canonical_hash(payload)
        auth_path.write_text(json.dumps(dict(payload=payload, canonical_sha256=pin)))
        auth = ProspectiveAuthorization(str(auth_path), pin, identity)
        binding = resolve_budget_schedule(
            auth,
            evidence_root=old / "run",
            run_reference=training.run_manifest,
            terminal_reference=training.terminal_evidence,
            destination=self.root / "early_resolved.json",
        )
        self.assertEqual(binding.total_units, 20000)
        self.assertEqual(len(binding.schedule), 2)
        self.assertEqual(payload["maximum_permitted_rounds"], 6)

    def test_changed_authorization(self):
        self.payload["rate_units"] = 10001
        self.auth_path.write_text(
            json.dumps(
                dict(
                    payload=self.payload, canonical_sha256=canonical_hash(self.payload)
                )
            )
        )
        with self.assertRaises(RewardValidationError):
            self.resolve()

    def test_changed_resolved_schedule(self):
        binding = self.resolve()
        data = json.loads(self.resolved_path.read_text())
        data["payload"]["budget_schedule"][0]["budget_units"] += 1
        self.resolved_path.write_text(json.dumps(data))
        with self.assertRaises(RewardValidationError):
            binding.__post_init__()

    def test_resigned_wrong_schedule_rejected(self):
        binding = self.resolve()
        data = json.loads(self.resolved_path.read_text())
        data["payload"]["budget_schedule"][0]["budget_units"] += 1
        data["payload"]["total_budget_units"] += 1
        data["canonical_sha256"] = canonical_hash(data["payload"])
        self.resolved_path.write_text(json.dumps(data))
        with self.assertRaises(RewardValidationError):
            load_resolved_budget(
                self.resolved_path,
                expected_canonical_sha256=data["canonical_sha256"],
                authorization=self.auth,
                evidence_root=self.source,
            )
        self.assertEqual(binding.total_units, 30000)

    def test_deterministic_idempotent_resolution(self):
        first = self.resolve()
        before = self.resolved_path.read_bytes()
        self.assertEqual(first, self.resolve())
        self.assertEqual(before, self.resolved_path.read_bytes())

    def test_conflicting_resolution_preserves_original(self):
        self.resolve()
        before = self.resolved_path.read_bytes()
        self.payload["rate_units"] = 10001
        auth = self.write_auth()
        with self.assertRaises(RewardValidationError):
            self.resolve(auth)
        self.assertEqual(before, self.resolved_path.read_bytes())

    def test_no_legacy_request_downgrade(self):
        binding = self.resolve()
        with self.assertRaises(RewardValidationError):
            replace(self.request(binding), schema_version="framework_budget_v2")
        with patch(
            "src.rewards.prospective.required_prospective_pin",
            return_value=self.auth.canonical_sha256,
        ):
            with self.assertRaises(RewardValidationError):
                replace(self.requests[0])

    def test_no_legacy_round1_allocator_downgrade(self):
        from src.rewards.allocation import allocate_round1

        with patch(
            "src.rewards.prospective.required_prospective_pin",
            return_value=self.auth.canonical_sha256,
        ):
            with self.assertRaises(RewardValidationError):
                allocate_round1(
                    evidence_root=self.source,
                    identity=self.identity,
                    registry=self.registry,
                    budget_units=10000,
                    expected_run_manifest_sha256=self.training.run_manifest.sha256,
                    expected_round_manifest_sha256=self.training.round_manifests[
                        0
                    ].sha256,
                )

    def test_new_allocation_hash_preserves_both_references(self):
        binding = self.resolve()
        encoded = canonical_record(self.request(binding))
        self.assertIn(binding.canonical_sha256, encoded)
        self.assertIn(self.auth.canonical_sha256, encoded)
        self.assertEqual(decode_record(encoded), self.request(binding))

    def test_missing_binding_v3(self):
        with self.assertRaises(RewardValidationError):
            replace(self.requests[0], schema_version="framework_prospective_v3")

    def test_out_of_schedule_budget(self):
        binding = self.resolve()
        with self.assertRaises(RewardValidationError):
            binding.validate_request(self.request(binding), 10001)

    def test_ledger_reopen_and_read_time_change_detection(self):
        binding = self.resolve()
        request = self.request(binding)
        allocation = allocate_initial_round(self.adapter, request, 10000)
        db = self.root / "ledger.sqlite3"
        with RewardLedger(db) as ledger:
            first = ledger.save_allocation(allocation)
            self.assertEqual(first, ledger.save_allocation(allocation))
        with RewardLedger(db, read_only=True) as ledger:
            self.assertEqual(
                ledger.read_run_snapshot(self.identity).budget_binding, binding
            )
            self.assertEqual(
                accumulate_unpaid(ledger, self.identity).total_allocated_units, 10000
            )
            result = verify_completion(
                ledger,
                self.identity,
                self.adapter,
                terminal_reference=self.training.terminal_evidence,
            )
            self.assertTrue(result.training_completion_verified, result.messages)
            self.assertFalse(result.reward_coverage_verified)
            self.assertIsNone(
                prepare_settlement(
                    ledger,
                    self.identity,
                    self.adapter,
                    terminal_reference=self.training.terminal_evidence,
                ).draft
            )
        self.payload["rate_units"] = 10001
        self.auth_path.write_text(
            json.dumps(
                dict(
                    payload=self.payload, canonical_sha256=canonical_hash(self.payload)
                )
            )
        )
        with self.assertRaises(RewardValidationError):
            RewardLedger(db, read_only=True)

    def test_cache_does_not_hide_modified_model(self):
        binding = self.resolve()
        path = self.source / "selected_model.json"
        path.write_bytes(path.read_bytes() + b" ")
        with self.assertRaises(RewardValidationError):
            binding.__post_init__()

    def test_input_change_after_approval(self):
        path = self.bundle / "shared_human_validation.csv"
        path.write_bytes(path.read_bytes() + b"\n")
        with self.assertRaises(RewardValidationError):
            self.resolve()

    def test_no_network_or_training_during_resolution(self):
        with (
            patch("xgboost.train", side_effect=AssertionError("no training")),
            patch("socket.socket.connect", side_effect=AssertionError("no network")),
        ):
            self.resolve()

    def test_original_historical_request_hash_unchanged(self):
        before = canonical_record(self.requests[0])
        self.resolve()
        self.assertEqual(before, canonical_record(self.requests[0]))
        self.assertNotIn("budget_binding", before)

    def test_verification_scope_rechecks_after_mid_operation_change(self):
        from src.rewards.prospective import verification_scope

        binding = self.resolve()
        with self.assertRaises(RewardValidationError):
            with verification_scope():
                binding.__post_init__()
                self.payload["rate_units"] = 10001
                self.auth_path.write_text(
                    json.dumps(
                        dict(
                            payload=self.payload,
                            canonical_sha256=canonical_hash(self.payload),
                        )
                    )
                )
                binding.__post_init__()

    def test_verification_scope_never_survives_an_operation(self):
        from src.rewards.prospective import verification_scope

        binding = self.resolve()
        with verification_scope():
            binding.__post_init__()
        path = self.source / "selected_model.json"
        path.write_bytes(path.read_bytes() + b" ")
        with self.assertRaises(RewardValidationError):
            with verification_scope():
                binding.__post_init__()

    def test_atomic_resolved_publication_failure(self):
        with patch(
            "os.link", side_effect=PermissionError("injected publication failure")
        ):
            with self.assertRaises(PermissionError):
                self.resolve()
        self.assertFalse(self.resolved_path.exists())
        self.assertFalse(list(self.root.glob(".budget_*.tmp")))

    def test_failed_run_resolution_keeps_failure_and_cannot_settle(self):
        helper = completion_fixtures.V7CompletionTests()
        helper.root = self.root
        helper.failure_case(RuntimeError)
        source, bundle = self.root / "failure_run", self.root / "failure_inputs"
        payload = authorization_payload(self.identity, bundle, source / "registry.json")
        pin = canonical_hash(payload)
        path = self.root / "failed_authorization.json"
        path.write_text(json.dumps(dict(payload=payload, canonical_sha256=pin)))
        auth = ProspectiveAuthorization(str(path), pin, self.identity)
        run_ref = ArtifactReference(
            "run_manifest.json", digest((source / "run_manifest.json").read_bytes())
        )
        terminal = ArtifactReference(
            "terminal.json", digest((source / "terminal.json").read_bytes())
        )
        binding = resolve_budget_schedule(
            auth,
            evidence_root=source,
            run_reference=run_ref,
            terminal_reference=terminal,
            destination=self.root / "failed_resolved.json",
        )
        data = json.loads((self.root / "failed_resolved.json").read_text())
        self.assertEqual(data["payload"]["terminal_status"], "failed")
        self.assertEqual(binding.schedule, ((1, 10000),))
        from src.rewards.adapters.v7 import participant_registry
        from src.rewards.framework import FrameworkPolicy, RoundRequest

        request = RoundRequest(
            self.identity,
            1,
            participant_registry(self.identity, self.registry),
            FrameworkPolicy(),
            "v7_xgboost_v1",
            run_ref,
            ArtifactReference(
                "rounds/round_000001/manifest.json",
                digest((source / "rounds/round_000001/manifest.json").read_bytes()),
            ),
            "framework_prospective_v3",
            binding,
        )
        adapter = V7Adapter(source, bundle, self.registry)
        with RewardLedger(self.root / "failed_bound.sqlite3") as ledger:
            ledger.save_allocation(allocate_initial_round(adapter, request, 10000))
            outcome = prepare_settlement(
                ledger, self.identity, adapter, terminal_reference=terminal
            )
            self.assertIsNone(outcome.draft)
            self.assertEqual(outcome.completion.status, "failed")

    def test_unknown_adapter_explicitly_rejected(self):
        self.invalid("adapter_id", "unimplemented_regressor")

    def test_actual_rounds_above_maximum_rejected(self):
        terminal_path = self.source / "terminal.json"
        data = json.loads(terminal_path.read_text())
        data["round_manifests"].append(data["round_manifests"][-1])
        terminal_path.write_bytes(json_bytes(data))
        with self.assertRaises(RewardValidationError):
            self.resolve(
                terminal=ArtifactReference(
                    "terminal.json", digest(terminal_path.read_bytes())
                )
            )

    def test_full_lifecycle_uses_new_binding(self):
        from src.rewards.comparison import compare_policies
        from src.rewards.fairness import analyze_fairness
        from src.rewards.framework import evaluate_round
        from src.rewards.metrics import EvaluationSpec
        from src.rewards.shapley import calculate_shapley, utility_set_sha256
        from tests.test_reward_adaptive import allocate

        binding = self.resolve()
        with RewardLedger(self.root / "complete.sqlite3") as ledger:
            for i in range(3):
                request = self.request(binding, i)
                if i == 0:
                    allocation = allocate_initial_round(self.adapter, request, 10000)
                else:
                    utilities = evaluate_round(
                        self.adapter, request, EvaluationSpec("macro_f1", (0, 1, 2))
                    )
                    allocation = allocate(
                        calculate_shapley(
                            utilities,
                            expected_request=request,
                            expected_utility_sha256=utility_set_sha256(utilities),
                        )
                    )
                ledger.save_allocation(allocation)
            completion = verify_completion(
                ledger,
                self.identity,
                self.adapter,
                terminal_reference=self.training.terminal_evidence,
            )
            self.assertEqual(completion.status, "verified_offline", completion.messages)
            prepared = prepare_settlement(
                ledger,
                self.identity,
                self.adapter,
                terminal_reference=self.training.terminal_evidence,
            )
            self.assertIsNotNone(prepared.draft, prepared.messages)
            checked = validate_settlement_draft(
                prepared.draft,
                ledger,
                self.identity,
                self.adapter,
                terminal_reference=self.training.terminal_evidence,
            )
            self.assertEqual(checked.draft, prepared.draft)
            self.assertIsNotNone(
                analyze_fairness(
                    ledger,
                    self.identity,
                    self.adapter,
                    terminal_reference=self.training.terminal_evidence,
                ).report
            )
            self.assertIsNotNone(
                compare_policies(
                    ledger,
                    self.identity,
                    self.adapter,
                    terminal_reference=self.training.terminal_evidence,
                ).report
            )
            from src.rewards.reporting import make_report

            report = make_report(
                "settlement",
                prepared,
                identity=self.identity,
                snapshot=ledger.read_run_snapshot(self.identity),
                adapter=self.adapter,
                evidence_kind="verified_synthetic_test_data",
                status="verified_current_nonpayable",
                included_rounds=(1, 2, 3),
            )
            self.assertIn(
                self.auth.canonical_sha256, report.to_dict()["budget_provenance"]
            )
            self.payload["rate_units"] += 1
            self.auth_path.write_text(
                json.dumps(
                    dict(
                        payload=self.payload,
                        canonical_sha256=canonical_hash(self.payload),
                    )
                )
            )
            with self.assertRaises(RewardValidationError):
                report.to_dict()
            self.assertIsNone(
                validate_settlement_draft(
                    prepared.draft,
                    ledger,
                    self.identity,
                    self.adapter,
                    terminal_reference=self.training.terminal_evidence,
                ).draft
            )

    def test_atomic_prospective_creation_and_no_overwrite(self):
        from src.rewards.prospective import create_prospective_authorization

        path = self.root / "new_prospective.json"
        auth = create_prospective_authorization(
            self.payload, identity=self.identity, destination=path
        )
        self.assertEqual(auth.canonical_sha256, self.auth.canonical_sha256)
        before = path.read_bytes()
        create_prospective_authorization(
            self.payload, identity=self.identity, destination=path
        )
        self.assertEqual(before, path.read_bytes())
        changed = dict(self.payload, rate_units=10001)
        with self.assertRaises(RewardValidationError):
            create_prospective_authorization(
                changed, identity=self.identity, destination=path
            )
        self.assertEqual(before, path.read_bytes())

    def test_concurrent_identical_schedule_resolution(self):
        from concurrent.futures import ThreadPoolExecutor

        self.resolve()
        before = self.resolved_path.read_bytes()
        with ThreadPoolExecutor(max_workers=2) as pool:
            bindings = list(pool.map(lambda _: self.resolve(), range(2)))
        self.assertEqual(bindings[0], bindings[1])
        self.assertEqual(before, self.resolved_path.read_bytes())

    def test_concurrent_ledger_registration_is_idempotent(self):
        from concurrent.futures import ThreadPoolExecutor

        request = self.request(self.resolve())
        db = self.root / "concurrent.sqlite3"
        with RewardLedger(db):
            pass

        def register(_):
            with RewardLedger(db) as ledger:
                ledger.register_run(request)

        with ThreadPoolExecutor(max_workers=2) as pool:
            list(pool.map(register, range(2)))
        with RewardLedger(db, read_only=True) as ledger:
            self.assertEqual(
                ledger.read_run_snapshot(self.identity).budget_binding,
                request.budget_binding,
            )

    def test_transaction_failure_rolls_back_new_binding_and_lines(self):
        request = self.request(self.resolve())
        allocation = allocate_initial_round(self.adapter, request, 10000)
        with RewardLedger(self.root / "rollback.sqlite3") as ledger:
            with patch.object(
                ledger,
                "_insert_line",
                side_effect=RuntimeError("injected line failure"),
            ):
                with self.assertRaises(RewardValidationError):
                    ledger.save_allocation(allocation)
            self.assertEqual(ledger.list_allocations(self.identity), ())

    def test_inconsistent_frozen_ledger_registration_rejected(self):
        from src.rewards.prospective import create_prospective_authorization

        first = self.resolve()
        changed = create_prospective_authorization(
            dict(self.payload, rate_units=10001),
            identity=self.identity,
            destination=self.root / "alternate_authorization.json",
        )
        other = resolve_budget_schedule(
            changed,
            evidence_root=self.source,
            run_reference=self.training.run_manifest,
            terminal_reference=self.training.terminal_evidence,
            destination=self.root / "alternate_resolved.json",
        )
        with RewardLedger(self.root / "frozen.sqlite3") as ledger:
            ledger.register_run(self.request(first))
            with self.assertRaises(RewardValidationError):
                ledger.register_run(self.request(other))
            self.assertEqual(
                ledger.read_run_snapshot(self.identity).budget_binding, first
            )
