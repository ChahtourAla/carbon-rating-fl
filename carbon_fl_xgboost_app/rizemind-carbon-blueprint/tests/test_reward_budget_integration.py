"""Full downstream budget checks on new temporary synthetic V7 evidence."""

import json
import shutil
import tempfile
import unittest
from dataclasses import replace
from pathlib import Path
from unittest.mock import patch

from src.rewards.adapters.v7 import V7Adapter
from src.rewards.allocation import allocate_adaptive, shapley_result_sha256
from src.rewards.approval import prepare_review
from src.rewards.budget import canonical_hash, load_budget_binding
from src.rewards.comparison import compare_policies
from src.rewards.completion import verify_completion
from src.rewards.evidence import digest, document
from src.rewards.fairness import analyze_fairness
from src.rewards.framework import allocate_initial_round, evaluate_round
from src.rewards.metrics import EvaluationSpec
from src.rewards.reporting import make_report
from src.rewards.settlement import prepare_settlement, validate_settlement_draft
from src.rewards.shapley import calculate_shapley, utility_set_sha256
from src.rewards.storage import RewardLedger
from tests import test_reward_completion as fixtures


class BudgetLifecycleTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        fixtures.V7CompletionTests.setUpClass()
        cls.addClassCleanup(fixtures.V7CompletionTests.doClassCleanups)

    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        root = Path(self.temp.name)
        old_root, self.identity, registry, self.training, requests, _ = (
            fixtures.V7CompletionTests.cases["normal"]
        )
        self.source = root / "run"
        shutil.copytree(old_root / "run", self.source)
        self.adapter = V7Adapter(self.source, old_root / "inputs", registry)
        self.path = root / "budget.json"
        policy = Path("reward_configs/adaptive_v1.json")
        self.payload = {
            "schema_version": "research_budget_approval_v1",
            "source_identity": document(self.identity),
            "policy_version": "adaptive_v1",
            "calculation_scope": "simulation",
            "nonpayable": True,
            "precision": "0.01",
            "unit_definition": "synthetic virtual units",
            "executed_round_ids": [1, 2, 3],
            "budget_schedule": [
                {"round_id": r, "budget_units": 10000} for r in range(1, 4)
            ],
            "total_budget_units": 30000,
            "frozen_policy_reference": {
                "path": policy.as_posix(),
                "sha256": digest(policy.read_bytes()),
            },
            "source_run_manifest_reference": {
                "path": str(self.source / "run_manifest.json"),
                "sha256": self.training.run_manifest.sha256,
            },
        }
        self.write()
        self.binding = load_budget_binding(
            self.path,
            expected_canonical_sha256=canonical_hash(self.payload),
            identity=self.identity,
            evidence_root=self.source,
        )
        self.ledger = RewardLedger(root / "ledger.sqlite3")
        self.addCleanup(self.ledger.close)
        with (
            patch(
                "src.rewards.runner.run_offline",
                side_effect=AssertionError("no retraining"),
            ),
            patch("xgboost.train", side_effect=AssertionError("no training")),
        ):
            for request in requests:
                request = replace(
                    request,
                    schema_version="framework_budget_v2",
                    budget_binding=self.binding,
                )
                if request.round_id == 1:
                    allocation = allocate_initial_round(self.adapter, request, 10000)
                else:
                    utilities = evaluate_round(
                        self.adapter, request, EvaluationSpec("macro_f1", (0, 1, 2))
                    )
                    signed = calculate_shapley(
                        utilities,
                        expected_request=request,
                        expected_utility_sha256=utility_set_sha256(utilities),
                    )
                    allocation = allocate_adaptive(
                        signed,
                        expected_request=request,
                        expected_attribution_sha256=shapley_result_sha256(signed),
                        budget_units=10000,
                    )
                self.ledger.save_allocation(allocation)

    def write(self):
        self.path.write_text(
            json.dumps(
                {
                    "payload": self.payload,
                    "canonical_sha256": canonical_hash(self.payload),
                }
            )
        )

    def test_completion_and_budget_coverage(self):
        result = verify_completion(
            self.ledger,
            self.identity,
            self.adapter,
            terminal_reference=self.training.terminal_evidence,
        )
        self.assertEqual(result.status, "verified_offline", result.messages)
        self.assertEqual(result.accumulation.total_budget_units, 30000)

    def test_nonpayable_draft(self):
        result = prepare_settlement(
            self.ledger,
            self.identity,
            self.adapter,
            terminal_reference=self.training.terminal_evidence,
        )
        self.assertIsNotNone(result.draft, result.messages)
        self.assertEqual(len(result.draft.lines), 3)

    def test_stale_draft_validation_held(self):
        result = prepare_settlement(
            self.ledger,
            self.identity,
            self.adapter,
            terminal_reference=self.training.terminal_evidence,
        )
        self.payload["unit_definition"] = "changed"
        self.write()
        checked = validate_settlement_draft(
            result.draft.to_json(),
            self.ledger,
            self.identity,
            self.adapter,
            terminal_reference=self.training.terminal_evidence,
        )
        self.assertIsNone(checked.draft)

    def test_offline_review_cannot_prepare_stale_draft(self):
        self.payload["unit_definition"] = "changed"
        self.write()
        result = prepare_review(
            self.ledger,
            self.identity,
            self.adapter,
            terminal_reference=self.training.terminal_evidence,
        )
        self.assertIsNone(result.draft)

    def test_fairness_revalidates_budget(self):
        result = analyze_fairness(
            self.ledger,
            self.identity,
            self.adapter,
            terminal_reference=self.training.terminal_evidence,
        )
        self.assertIsNotNone(result.report)
        self.payload["unit_definition"] = "changed"
        self.write()
        self.assertIsNone(
            analyze_fairness(self.ledger, self.identity, self.adapter).report
        )

    def test_comparison_adaptive_matches_verified_source(self):
        result = compare_policies(
            self.ledger,
            self.identity,
            self.adapter,
            terminal_reference=self.training.terminal_evidence,
        )
        self.assertIsNotNone(result.report, result)
        self.assertEqual(result.report.secondary.policies[-1].total_budget_units, 30000)

    def test_report_includes_budget_and_nonpayable(self):
        snapshot = self.ledger.read_run_snapshot(self.identity)
        report = make_report(
            "budget_test", (), snapshot=snapshot, identity=self.identity
        )
        body = report.to_dict()
        self.assertIn(self.binding.canonical_sha256, body["budget_provenance"])
        self.assertTrue(body["nonpayable"])
        self.assertFalse(body["payment_authorized"])
