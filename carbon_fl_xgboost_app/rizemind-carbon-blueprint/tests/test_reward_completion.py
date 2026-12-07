"""Controller-pinned synthetic adapters and genuine offline V7 capture."""

import os
import shutil
import subprocess
import sys
import tempfile
import unittest
from dataclasses import FrozenInstanceError, replace
from pathlib import Path
from unittest.mock import patch

from src.rewards.completion import (
    CompletedRound,
    VerifiedTermination,
    verify_completion,
)
from src.rewards.evidence import digest, document, json_bytes, read_json, read_reference
from src.rewards.schema import (
    ArtifactReference,
    CalculationScope,
    TrainingStatus,
    require,
)
from src.rewards.storage import RewardLedger
from tests.test_reward_accumulation import adaptive, hold, initial
from tests.test_reward_framework import observations, registry_for


def write(root, name, data):
    raw = json_bytes(data)
    (root / name).write_bytes(raw)
    return ArtifactReference(name, digest(raw))


class FixtureCompletionAdapter:
    """Test only: explicit hash-chained fixture records, not another real FL adapter."""

    adapter_id = "exact_game_fixture"
    completion_version = "synthetic_completion_v1"

    def __init__(self, root):
        self.root = root

    def verify_completion(self, snapshot, terminal_reference):
        data = read_json(read_reference(self.root, terminal_reference))
        require(
            data["identity"] == document(snapshot.identity)
            and data["policy"] == snapshot.policy_sha256
            and data["registry"] == snapshot.registry_sha256
            and data["run"] == document(snapshot.run_reference),
            "fixture binding mismatch",
        )
        config_ref = ArtifactReference(**data["config"])
        cfg = read_json(read_reference(self.root, config_ref))
        require(
            cfg["method"] == "fixture_plateau_v1"
            and cfg["metric"] == "fixture_score"
            and cfg["direction"] == "maximize",
            "unsupported fixture stopping specification",
        )
        require(
            type(cfg["patience"]) is int and cfg["patience"] > 0, "invalid patience"
        )
        completed, previous, scores = [], None, []
        for r, info in enumerate(data["rounds"], 1):
            observed = read_json(
                read_reference(self.root, ArtifactReference(**info["record"]))
            )
            model_ref = ArtifactReference(**observed["model"])
            model = read_json(read_reference(self.root, model_ref))
            require(
                observed["round"] == r
                and observed["previous"] == previous
                and model == {"identity": document(snapshot.identity), "round": r}
                and observed["accepted"] == list(snapshot.registry.ids),
                "fixture history continuity mismatch",
            )
            previous = model_ref.sha256
            scores.append(observed["score"])
            completed.append(
                CompletedRound(
                    r,
                    ArtifactReference(**observed["evidence"]),
                    tuple(observed["accepted"]),
                    model_ref,
                )
            )
        require(
            data["count"] == len(completed) and len(scores) == len(completed),
            "terminal count mismatch",
        )
        reason = TrainingStatus(data["reason"])
        best, best_round, bad, trigger = None, None, 0, None
        for r, score in enumerate(scores, 1):
            if best is None or score > best:
                best, best_round, bad = score, r, 0
            else:
                bad += 1
            if cfg["enabled"] and bad >= cfg["patience"] and trigger is None:
                trigger = r
        selected = None
        if reason in (TrainingStatus.SUCCESS_FULL, TrainingStatus.SUCCESS_EARLY_STOP):
            require(
                trigger is None or trigger == len(completed),
                "fixture continued after stopping",
            )
            if reason is TrainingStatus.SUCCESS_EARLY_STOP:
                require(
                    cfg["enabled"] and trigger == len(completed),
                    "early stop did not trigger",
                )
            require(data["best_round"] == best_round, "incorrect checkpoint selection")
            selected = ArtifactReference(**data["selected"])
            read_reference(self.root, selected)
            require(
                selected == completed[best_round - 1].model_reference,
                "checkpoint from another run/round",
            )
        return VerifiedTermination(
            snapshot.identity,
            snapshot.policy_sha256,
            snapshot.registry_sha256,
            snapshot.run_reference,
            config_ref,
            self.adapter_id,
            self.completion_version,
            cfg["maximum"],
            tuple(completed),
            reason,
            terminal_reference,
            config_ref if reason is TrainingStatus.SUCCESS_EARLY_STOP else None,
            selected,
            best_round if selected else None,
            terminal_reference if selected else None,
            (
                "synthetic fixture hash chain, participation, stopping and checkpoint verified",
            ),
            reason.value,
        )


class CompletionTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.ledger = RewardLedger(self.root / "ledger.sqlite3")
        self.addCleanup(self.ledger.close)

    def case(
        self,
        n=3,
        maximum=5,
        rounds=None,
        reason="success_full",
        omit=(),
        held=(),
        budget=10000,
        weights=None,
        identity=None,
        ineligible=False,
        names=None,
    ):
        rounds = maximum if rounds is None else rounds
        registry = registry_for(n, identity)
        if names is not None:
            registry = replace(
                registry,
                participants=tuple(
                    replace(p, participant_id=name)
                    for p, name in zip(registry.participants, names)
                ),
            )
        self.registry, self.identity = registry, registry.identity
        exclusions = (
            tuple((p, "declared ineligible") for p in registry.ids)
            if ineligible
            else ()
        )
        decisions = (
            tuple(replace(p, basic_eligible=False) for p in observations(registry, 2))
            if ineligible
            else None
        )
        records = [initial(registry, budget, exclusions)] if rounds else []
        records.extend(
            adaptive(registry, r, weights=weights, budget=budget, decisions=decisions)
            for r in range(2, rounds + 1)
        )
        self.ledger.register_run(initial(registry).request)
        infos = []
        previous = None
        for r, record in enumerate(records, 1):
            model = write(
                self.root,
                f"model_{r}.json",
                {"identity": document(self.identity), "round": r},
            )
            score = min(r, rounds - 2) if reason == "success_early_stop" else r
            ref = write(
                self.root,
                f"round_{r}.json",
                {
                    "round": r,
                    "previous": previous,
                    "accepted": list(registry.ids),
                    "model": document(model),
                    "evidence": document(record.request.evidence_reference),
                    "score": score,
                },
            )
            infos.append({"record": document(ref)})
            previous = model.sha256
            if r in held:
                hold(self.ledger, record)
            elif r not in omit:
                self.ledger.save_allocation(record)
        snapshot = self.ledger.read_run_snapshot(self.identity, include_comparison=True)
        config = write(
            self.root,
            "config.json",
            {
                "maximum": maximum,
                "enabled": True,
                "patience": 2,
                "metric": "fixture_score",
                "direction": "maximize",
                "method": "fixture_plateau_v1",
            },
        )
        best_round = rounds - 2 if reason == "success_early_stop" else rounds
        self.data = {
            "identity": document(self.identity),
            "policy": snapshot.policy_sha256,
            "registry": snapshot.registry_sha256,
            "run": document(snapshot.run_reference),
            "config": document(config),
            "reason": reason,
            "rounds": infos,
            "count": rounds,
            "best_round": best_round,
            "selected": document(
                ArtifactReference(
                    f"model_{best_round}.json",
                    digest((self.root / f"model_{best_round}.json").read_bytes()),
                )
            )
            if rounds
            else None,
        }
        self.pin = write(self.root, "terminal.json", self.data)
        self.adapter = FixtureCompletionAdapter(self.root)
        return self.check()

    def check(self, **kwargs):
        return verify_completion(
            self.ledger,
            self.identity,
            self.adapter,
            terminal_reference=self.pin,
            **kwargs,
        )

    def edit(self, **changes):
        self.data.update(changes)
        self.pin = write(self.root, "terminal.json", self.data)
        return self.check()

    def config_edit(self, **changes):
        config = read_json(
            read_reference(self.root, ArtifactReference(**self.data["config"]))
        )
        config.update(changes)
        ref = write(self.root, "config.json", config)
        return self.edit(config=document(ref))

    def test_normal_maximum_completion(self):
        result = self.case()
        self.assertEqual(result.status, "verified_offline", result.messages)
        self.assertTrue(result.training_completion_verified)
        self.assertTrue(result.reward_coverage_verified)

    def test_maximum_one(self):
        result = self.case(maximum=1)
        self.assertEqual(result.executed_round_ids, (1,))
        self.assertEqual(result.status, "verified_offline", result.messages)

    def test_last_executed_and_configured_maximum(self):
        result = self.case(maximum=5)
        self.assertEqual(result.last_executed_round, 5)
        self.assertEqual(result.termination.maximum_rounds, 5)

    def test_missing_terminal_reference_never_infers_success(self):
        self.case()
        result = verify_completion(self.ledger, self.identity, self.adapter)
        self.assertEqual(result.status, "held")
        self.assertIn("completion_evidence_missing", result.reason_codes)
        self.assertIsNotNone(result.accumulation)

    def test_missing_terminal_file(self):
        self.case()
        (self.root / "terminal.json").unlink()
        self.assertEqual(self.check().status, "held")

    def test_wrong_terminal_count(self):
        self.case()
        self.assertEqual(self.edit(count=2).status, "held")

    def test_success_ending_before_maximum_rejected(self):
        result = self.case(maximum=10, rounds=4)
        self.assertEqual(result.status, "held")

    def test_valid_early_stopping(self):
        result = self.case(maximum=10, rounds=4, reason="success_early_stop")
        self.assertEqual(result.status, "verified_offline", result.messages)
        self.assertEqual(result.executed_round_ids, (1, 2, 3, 4))
        self.assertEqual(result.missing_allocation_round_ids, ())
        self.assertEqual(result.accumulation.total_budget_units, 40000)

    def test_early_stopping_disabled(self):
        self.case(maximum=10, rounds=4, reason="success_early_stop")
        self.assertEqual(self.config_edit(enabled=False).status, "held")

    def test_missing_stop_config(self):
        self.case()
        self.assertEqual(self.edit(config=None).status, "held")

    def test_wrong_stopping_metric(self):
        self.case()
        self.assertEqual(self.config_edit(metric="invented_metric").status, "held")

    def test_wrong_metric_direction(self):
        self.case()
        self.assertEqual(self.config_edit(direction="minimize").status, "held")

    def test_wrong_patience(self):
        self.case(maximum=10, rounds=4, reason="success_early_stop")
        self.assertEqual(self.config_edit(patience=5).status, "held")

    def test_selected_earlier_checkpoint_preserves_later_allocations(self):
        result = self.case(maximum=10, rounds=7, reason="success_early_stop")
        self.assertEqual(result.status, "verified_offline", result.messages)
        self.assertEqual(result.termination.selected_round, 5)
        self.assertEqual(result.last_executed_round, 7)
        self.assertEqual(result.accumulation.included_round_ids, tuple(range(1, 8)))

    def test_wrong_checkpoint_selection(self):
        self.case()
        self.assertEqual(self.edit(best_round=2).status, "held")

    def test_wrong_checkpoint_hash(self):
        self.case()
        self.assertEqual(
            self.edit(selected={"path": "model_5.json", "sha256": "0" * 64}).status,
            "held",
        )

    def test_foreign_checkpoint_rejected(self):
        self.case()
        ref = write(self.root, "foreign.json", {"identity": "another run", "round": 5})
        self.assertEqual(self.edit(selected=document(ref)).status, "held")

    def test_wrong_policy_terminal_rejected(self):
        self.case()
        self.assertEqual(self.edit(policy="4" * 64).status, "held")

    def test_wrong_registry_terminal_rejected(self):
        self.case()
        self.assertEqual(self.edit(registry="4" * 64).status, "held")

    def test_wrong_identity_terminal_rejected(self):
        self.case()
        self.assertEqual(
            self.edit(identity={**self.data["identity"], "run_id": "other"}).status,
            "held",
        )

    def test_missing_middle_allocation_training_still_verified(self):
        result = self.case(omit=(3,))
        self.assertTrue(result.training_completion_verified)
        self.assertFalse(result.reward_coverage_verified)
        self.assertEqual(result.missing_allocation_round_ids, (3,))
        self.assertEqual(result.status, "held")

    def test_held_middle_allocation(self):
        result = self.case(held=(3,))
        self.assertEqual(result.held_required_round_ids, (3,))
        self.assertEqual(result.status, "held")

    def test_zero_budget_still_complete(self):
        result = self.case(budget=0)
        self.assertEqual(result.status, "verified_offline", result.messages)
        self.assertEqual(result.accumulation.total_allocated_units, 0)

    def test_retained_fallback_rounds_valid(self):
        result = self.case(weights=(0, 0, 0))
        self.assertEqual(result.status, "verified_offline", result.messages)
        self.assertEqual(result.accumulation.total_retained_units, 32000)

    def test_fully_retained_rounds_are_complete(self):
        result = self.case(ineligible=True)
        self.assertEqual(result.status, "verified_offline", result.messages)
        self.assertEqual(result.accumulation.total_allocated_units, 0)
        self.assertEqual(result.accumulation.total_retained_units, 50000)

    def test_arbitrary_registered_identity_strings(self):
        result = self.case(names=("lab/team", "org';--", "research-node-Z"))
        self.assertEqual(result.status, "verified_offline", result.messages)
        self.assertEqual(
            tuple(p.participant_id for p in result.accumulation.participants),
            self.registry.ids,
        )

    def test_duplicate_round_rejected(self):
        self.case()
        self.assertEqual(
            self.edit(
                rounds=self.data["rounds"] + [self.data["rounds"][-1]], count=6
            ).status,
            "held",
        )

    def test_missing_round_record(self):
        self.case()
        (self.root / "round_3.json").unlink()
        self.assertEqual(self.check().status, "held")

    def test_wrong_round_evidence_cannot_cover_ledger(self):
        self.case()
        info = self.data["rounds"][2]
        record = read_json(
            read_reference(self.root, ArtifactReference(**info["record"]))
        )
        record["evidence"]["sha256"] = "4" * 64
        ref = write(self.root, "round_3.json", record)
        self.data["rounds"][2] = {"record": document(ref)}
        result = self.edit()
        self.assertTrue(result.training_completion_verified)
        self.assertFalse(result.reward_coverage_verified)

    def test_failed_run_preserves_unpaid_allocations(self):
        result = self.case(maximum=10, rounds=4, reason="failed")
        self.assertEqual(result.status, "failed", result.messages)
        self.assertEqual(result.accumulation.total_budget_units, 40000)
        self.assertFalse(result.training_completion_verified)

    def test_interrupted_run(self):
        result = self.case(maximum=10, rounds=4, reason="interrupted")
        self.assertEqual(result.status, "interrupted")
        self.assertFalse(result.settlement_ready)

    def test_unknown_reason(self):
        result = self.case(maximum=10, rounds=4, reason="unknown")
        self.assertEqual(result.status, "held")
        self.assertFalse(result.training_completion_verified)

    def test_unknown_status_string_rejected(self):
        self.case()
        self.assertEqual(self.edit(reason="completed").status, "held")

    def test_terminal_tampering_detected(self):
        self.case()
        (self.root / "terminal.json").write_bytes(b"{}")
        self.assertEqual(self.check().status, "held")

    def test_history_chain_tampering_detected(self):
        self.case()
        data = read_json((self.root / "round_3.json").read_bytes())
        data["previous"] = "0" * 64
        ref = write(self.root, "round_3.json", data)
        self.data["rounds"][2] = {"record": document(ref)}
        self.assertEqual(self.edit().status, "held")

    def test_unknown_adapter(self):
        self.case()
        self.adapter.adapter_id = "unsupported"
        self.assertEqual(self.check().status, "held")

    def test_plain_completed_object_not_an_adapter(self):
        self.case()
        self.adapter = type("Claim", (), {"status": "completed"})()
        self.assertEqual(self.check().status, "held")

    def test_unsupported_termination_method(self):
        self.case()
        self.assertEqual(self.config_edit(method="unsupported").status, "held")

    def test_corrupt_ledger_cannot_appear_complete(self):
        self.case()
        self.ledger._connection.execute("DROP TRIGGER lines_delete")
        self.ledger._connection.execute(
            "DELETE FROM allocation_lines WHERE participant_id=?",
            (self.registry.ids[0],),
        )
        self.assertEqual(self.check().status, "held")

    def test_single_snapshot_reused_for_accumulation(self):
        self.case()
        with patch.object(
            self.ledger, "read_run_snapshot", wraps=self.ledger.read_run_snapshot
        ) as reader:
            result = self.check()
        self.assertEqual(reader.call_count, 1)
        self.assertEqual(result.accumulation.content_sha256, result.accumulation_sha256)

    def test_read_only_repeated_result(self):
        self.case()
        before = tuple(self.ledger._connection.iterdump())
        first = self.check()
        self.assertEqual(self.check(), first)
        self.assertEqual(self.check().content_sha256, first.content_sha256)
        self.assertEqual(tuple(self.ledger._connection.iterdump()), before)

    def test_source_files_unchanged(self):
        self.case()
        before = {p: p.read_bytes() for p in self.root.glob("*.json")}
        self.check()
        self.assertEqual(before, {p: p.read_bytes() for p in self.root.glob("*.json")})

    def test_immutable_assessment(self):
        result = self.case()
        with self.assertRaises(FrozenInstanceError):
            result.payment_authorized = True

    def test_never_authorizes_payment_or_settlement(self):
        result = self.case()
        self.assertFalse(result.payment_authorized)
        self.assertFalse(result.settlement_ready)
        self.assertTrue(result.nonpayable_scope)
        self.assertIn("offline simulation", result.trust_limitation)

    def test_generic_import_has_no_model_training_or_blockchain_dependency(self):
        code = "import sys; import src.rewards.completion; assert not {'xgboost','flwr','web3','rizemind','src.client','src.v7_runtime'}.intersection(sys.modules)"
        result = subprocess.run(
            [sys.executable, "-c", code], capture_output=True, text=True, check=False
        )
        self.assertEqual(result.returncode, 0, result.stderr)

    def test_no_network_calls(self):
        self.case()
        with patch("socket.socket.connect", side_effect=AssertionError("network")):
            self.assertEqual(self.check().status, "verified_offline")

    def test_comparison_scope_requires_explicit_query(self):
        identity = replace(registry_for(2).identity, scope=CalculationScope.COMPARISON)
        self.case(n=2, identity=identity)
        self.assertEqual(self.check().status, "held")
        result = self.check(include_comparison=True)
        self.assertEqual(result.status, "verified_offline", result.messages)
        self.assertFalse(result.payment_authorized)

    def test_new_attempt_does_not_inherit_failed_rewards(self):
        first = self.case(maximum=10, rounds=4, reason="failed")
        identity = replace(self.identity, run_id="attempt_2")
        self.case(maximum=1, identity=identity)
        self.assertEqual(self.check().accumulation.total_budget_units, 10000)
        self.assertEqual(first.accumulation.total_budget_units, 40000)

    def test_counts_one_two_three_five_ten(self):
        for n in (1, 2, 3, 5, 10):
            with self.subTest(n=n):
                identity = replace(registry_for(n).identity, run_id=f"count_{n}")
                result = self.case(n=n, maximum=2, identity=identity)
                self.assertEqual(result.status, "verified_offline", result.messages)
                self.assertEqual(len(result.accumulation.participants), n)

    def test_early_stop_requires_adapter_stopping_reference(self):
        self.case(maximum=10, rounds=4, reason="success_early_stop")
        original = self.adapter.verify_completion
        with patch.object(
            self.adapter,
            "verify_completion",
            side_effect=lambda *args: replace(original(*args), stopping_reference=None),
        ):
            self.assertEqual(self.check().status, "held")

    def test_incomplete_accepted_participant_set_rejected(self):
        self.case()
        original = self.adapter.verify_completion

        def incomplete(*args):
            result = original(*args)
            return replace(
                result,
                rounds=(replace(result.rounds[0], accepted_participant_ids=()),)
                + result.rounds[1:],
            )

        with patch.object(self.adapter, "verify_completion", side_effect=incomplete):
            self.assertEqual(self.check().status, "held")

    def test_extra_allocation_not_executed_blocks_coverage(self):
        self.case()
        self.ledger.save_allocation(adaptive(self.registry, 6))
        result = self.check()
        self.assertTrue(result.training_completion_verified)
        self.assertFalse(result.reward_coverage_verified)
        self.assertEqual(result.unexpected_allocation_round_ids, (6,))

    def test_unknown_termination_cannot_verify_reward_coverage(self):
        result = self.case(maximum=10, rounds=4, reason="unknown")
        self.assertFalse(result.reward_coverage_verified)

    def test_frozen_maximum_cannot_be_changed_to_larger_claim(self):
        self.case()
        self.assertEqual(self.config_edit(maximum=10).status, "held")


class V7CompletionTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from src.rewards.adapters.v7 import V7Adapter, participant_registry
        from src.rewards.allocation import allocate_round1
        from src.rewards.framework import FrameworkPolicy, RoundRequest, evaluate_round
        from src.rewards.metrics import EvaluationSpec
        from src.rewards.runner import run_offline
        from src.rewards.shapley import calculate_shapley, utility_set_sha256
        from tests.test_reward_adaptive import allocate
        from tests.test_reward_runner import make_bundle, synthetic_context

        cls.temp = tempfile.TemporaryDirectory()
        cls.addClassCleanup(cls.temp.cleanup)
        cls.cases = {}
        for name, early in (("normal", False), ("early", True)):
            root = Path(cls.temp.name) / name
            root.mkdir()
            bundle, output = root / "inputs", root / "run"
            pin = make_bundle(bundle, rounds=6 if early else 3, early_stop=early)
            identity, registry = synthetic_context()
            with patch.dict(os.environ, {"V7_PHASE_GATEWAY": ""}):
                result = run_offline(
                    bundle_root=bundle,
                    expected_manifest_sha256=pin,
                    identity=identity,
                    registry=registry,
                    output=output,
                )
            adapter = V7Adapter(output, bundle, registry)
            requests, allocations = [], []
            for r in range(1, result.completed_rounds + 1):
                request = RoundRequest(
                    identity,
                    r,
                    participant_registry(identity, registry),
                    FrameworkPolicy(),
                    adapter.adapter_id,
                    result.run_manifest,
                    result.round_manifests[r - 1],
                )
                requests.append(request)
                if r == 1:
                    allocations.append(
                        allocate_round1(
                            evidence_root=output,
                            identity=identity,
                            registry=registry,
                            budget_units=10000,
                            expected_run_manifest_sha256=result.run_manifest.sha256,
                            expected_round_manifest_sha256=result.round_manifests[
                                0
                            ].sha256,
                        )
                    )
                else:
                    utilities = evaluate_round(
                        adapter, request, EvaluationSpec("macro_f1", (0, 1, 2))
                    )
                    allocations.append(
                        allocate(
                            calculate_shapley(
                                utilities,
                                expected_request=request,
                                expected_utility_sha256=utility_set_sha256(utilities),
                            )
                        )
                    )
            cls.cases[name] = root, identity, registry, result, requests, allocations

    def setUp(self):
        self.temp_case = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp_case.cleanup)
        self.root = Path(self.temp_case.name)

    def load_case(self, name="normal", omit=()):
        from src.rewards.adapters.v7 import V7Adapter

        root, self.identity, self.registry, self.training, requests, allocations = (
            self.cases[name]
        )
        self.bundle, self.output = self.root / "inputs", self.root / "run"
        shutil.copytree(root / "inputs", self.bundle)
        shutil.copytree(root / "run", self.output)
        self.ledger = RewardLedger(self.root / "ledger.sqlite3")
        self.addCleanup(self.ledger.close)
        for r, allocation in enumerate(allocations, 1):
            if r not in omit:
                self.ledger.save_allocation(allocation, request=requests[r - 1])
        self.adapter = V7Adapter(self.output, self.bundle, self.registry)
        self.pin = self.training.terminal_evidence
        return self.check()

    def check(self):
        return verify_completion(
            self.ledger, self.identity, self.adapter, terminal_reference=self.pin
        )

    def rewrite_terminal(self, **changes):
        data = read_json((self.output / "terminal.json").read_bytes())
        data.update(changes)
        self.pin = write(self.output, "terminal.json", data)
        return self.check()

    def test_v7_normal_completion(self):
        result = self.load_case()
        self.assertEqual(result.status, "verified_offline", result.messages)
        self.assertEqual(result.executed_round_ids, (1, 2, 3))
        self.assertIs(result.training_status, TrainingStatus.SUCCESS_FULL)

    def test_v7_real_early_stopping_replayed(self):
        result = self.load_case("early")
        self.assertEqual(result.status, "verified_offline", result.messages)
        self.assertEqual(result.executed_round_ids, (1, 2))
        self.assertIs(result.training_status, TrainingStatus.SUCCESS_EARLY_STOP)
        self.assertEqual(result.termination.maximum_rounds, 6)
        self.assertEqual(result.missing_allocation_round_ids, ())

    def test_v7_best_checkpoint_earlier_than_last_round(self):
        result = self.load_case("early")
        self.assertEqual(result.status, "verified_offline", result.messages)
        self.assertEqual(result.termination.selected_round, 1)
        self.assertEqual(result.last_executed_round, 2)
        self.assertEqual(result.accumulation.included_round_ids, (1, 2))

    def test_v7_missing_middle_allocation(self):
        result = self.load_case(omit=(2,))
        self.assertTrue(result.training_completion_verified, result.messages)
        self.assertFalse(result.reward_coverage_verified)
        self.assertEqual(result.missing_allocation_round_ids, (2,))

    def test_v7_legacy_without_terminal_not_upgraded(self):
        self.load_case()
        (self.output / "terminal.json").unlink()
        self.assertEqual(self.check().status, "held")
        self.assertFalse((self.output / "terminal.json").exists())

    def test_v7_bad_terminal_pin(self):
        self.load_case()
        self.pin = replace(self.pin, sha256="0" * 64)
        self.assertEqual(self.check().status, "held")

    def test_v7_wrong_terminal_run_with_matching_new_hash(self):
        self.load_case()
        self.assertEqual(
            self.rewrite_terminal(identity={"run_id": "another"}).status, "held"
        )

    def test_v7_forged_early_reason_rejected(self):
        self.load_case()
        self.assertEqual(
            self.rewrite_terminal(reason="success_early_stop").status, "held"
        )

    def test_v7_wrong_terminal_round_count(self):
        self.load_case()
        data = read_json((self.output / "terminal.json").read_bytes())
        self.assertEqual(
            self.rewrite_terminal(round_manifests=data["round_manifests"][:-1]).status,
            "held",
        )

    def test_v7_missing_metric_history(self):
        self.load_case()
        (self.output / "history.json").unlink()
        self.assertEqual(self.check().status, "held")

    def test_v7_selected_model_tamper(self):
        self.load_case()
        (self.output / "selected_model.json").write_bytes(b"{}")
        self.assertEqual(self.check().status, "held")

    def test_v7_forged_checkpoint_even_with_consistent_new_hashes(self):
        self.load_case("early")
        wrong = (self.output / "final_model.json").read_bytes()
        (self.output / "selected_model.json").write_bytes(wrong)
        result = read_json((self.output / "run_result.json").read_bytes())
        result["selected_model"] = document(
            ArtifactReference("selected_model.json", digest(wrong))
        )
        result_ref = write(self.output, "run_result.json", result)
        self.assertEqual(
            self.rewrite_terminal(result_reference=document(result_ref)).status, "held"
        )

    def test_v7_last_model_tamper(self):
        self.load_case()
        (self.output / "final_model.json").write_bytes(b"{}")
        self.assertEqual(self.check().status, "held")

    def test_v7_continuity_starting_model_tamper(self):
        self.load_case()
        (self.output / "rounds/round_000002/starting_model.json").write_bytes(b"{}")
        self.assertEqual(self.check().status, "held")

    def test_v7_read_only_no_training_blockchain_or_network(self):
        self.load_case("early")
        before = {p: p.read_bytes() for p in self.output.rglob("*") if p.is_file()}
        database = tuple(self.ledger._connection.iterdump())
        with (
            patch("xgboost.train", side_effect=AssertionError("training")),
            patch(
                "src.client.FlowerClient.fit", side_effect=AssertionError("training")
            ),
            patch(
                "src.server._safe_swarm_distribute",
                side_effect=AssertionError("blockchain"),
            ),
            patch(
                "src.server._submit_contract_transaction",
                side_effect=AssertionError("blockchain"),
            ),
            patch("socket.socket.connect", side_effect=AssertionError("network")),
        ):
            result = self.check()
        self.assertEqual(result.status, "verified_offline", result.messages)
        self.assertEqual(database, tuple(self.ledger._connection.iterdump()))
        self.assertEqual(
            before, {p: p.read_bytes() for p in self.output.rglob("*") if p.is_file()}
        )

    def failure_case(self, error):
        from src.client import FlowerClient
        from src.rewards.adapters.v7 import V7Adapter, participant_registry
        from src.rewards.allocation import allocate_round1
        from src.rewards.framework import FrameworkPolicy, RoundRequest
        from src.rewards.runner import run_offline
        from tests.test_reward_runner import make_bundle, synthetic_context

        bundle, output = self.root / "failure_inputs", self.root / "failure_run"
        pin = make_bundle(bundle, rounds=4)
        identity, registry = synthetic_context()
        original = FlowerClient.fit
        calls = 0

        def fit(client, *args, **kwargs):
            nonlocal calls
            calls += 1
            if calls == 4:
                raise error("synthetic interruption")
            return original(client, *args, **kwargs)

        with (
            patch.dict(os.environ, {"V7_PHASE_GATEWAY": ""}),
            patch.object(FlowerClient, "fit", fit),
        ):
            with self.assertRaises(error):
                run_offline(
                    bundle_root=bundle,
                    expected_manifest_sha256=pin,
                    identity=identity,
                    registry=registry,
                    output=output,
                )
        run_ref = ArtifactReference(
            "run_manifest.json", digest((output / "run_manifest.json").read_bytes())
        )
        round_ref = ArtifactReference(
            "rounds/round_000001/manifest.json",
            digest((output / "rounds/round_000001/manifest.json").read_bytes()),
        )
        terminal = ArtifactReference(
            "terminal.json", digest((output / "terminal.json").read_bytes())
        )
        request = RoundRequest(
            identity,
            1,
            participant_registry(identity, registry),
            FrameworkPolicy(),
            "v7_xgboost_v1",
            run_ref,
            round_ref,
        )
        allocation = allocate_round1(
            evidence_root=output,
            identity=identity,
            registry=registry,
            budget_units=10000,
            expected_run_manifest_sha256=run_ref.sha256,
            expected_round_manifest_sha256=round_ref.sha256,
        )
        with RewardLedger(self.root / "failure.sqlite3") as ledger:
            ledger.save_allocation(allocation, request=request)
            result = verify_completion(
                ledger,
                identity,
                V7Adapter(output, bundle, registry),
                terminal_reference=terminal,
            )
            self.assertEqual(result.accumulation.total_budget_units, 10000)
            self.assertEqual(len(ledger.list_allocations(identity)), 1)
            return result

    def test_v7_known_failure_capture(self):
        result = self.failure_case(RuntimeError)
        self.assertEqual(result.status, "failed", result.messages)
        self.assertFalse(result.settlement_ready)

    def test_v7_known_interruption_capture(self):
        result = self.failure_case(KeyboardInterrupt)
        self.assertEqual(result.status, "interrupted", result.messages)
        self.assertFalse(result.settlement_ready)
