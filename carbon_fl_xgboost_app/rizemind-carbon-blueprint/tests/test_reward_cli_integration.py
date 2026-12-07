"""Commands consume real existing ledger and completion APIs."""

import json
import tempfile
import unittest
from pathlib import Path

from src.rewards.accumulation import accumulate_unpaid
from src.rewards.approval import ReviewStore
from tests import test_reward_completion as completion_fixtures
from tests.test_reward_cli import configuration, invoke, synthetic_loader
from tests.test_reward_settlement import make_case, prepare


class GenericCLIIntegrationTests(unittest.TestCase):
    def fixture(self, **kwargs):
        kwargs.setdefault("maximum", 2)
        helper, _ = make_case(self, **kwargs)
        return helper, configuration(helper)

    def run_command(self, command, helper, path, *extra):
        return invoke(
            [command, "--config", str(path), "--format", "json", *extra],
            adapter_loader=synthetic_loader(helper),
        )

    def test_inspect_verified(self):
        h, p = self.fixture()
        code, out, err = self.run_command("inspect-run", h, p)
        self.assertEqual(code, 0, err)
        self.assertEqual(
            json.loads(out)["result"]["completion"]["status"], "verified_offline"
        )

    def test_verify(self):
        h, p = self.fixture()
        self.assertEqual(self.run_command("verify-run", h, p)[0], 0)

    def test_failed(self):
        h, p = self.fixture(maximum=5, rounds=2, reason="failed")
        code, out, _ = self.run_command("inspect-run", h, p)
        self.assertEqual(code, 4)
        self.assertEqual(json.loads(out)["completeness_status"], "failed")

    def test_interrupted(self):
        h, p = self.fixture(maximum=5, rounds=2, reason="interrupted")
        self.assertEqual(self.run_command("verify-run", h, p)[0], 4)

    def test_missing_terminal(self):
        h, p = self.fixture()
        data = json.loads(p.read_text())
        data["terminal_reference"] = None
        p.write_text(json.dumps(data))
        code, out, _ = self.run_command("verify-run", h, p)
        self.assertEqual(code, 4)
        self.assertIn("held", out)

    def test_allocations(self):
        h, p = self.fixture()
        code, out, _ = self.run_command("show-allocations", h, p)
        self.assertEqual(code, 0)
        rows = json.loads(out)["result"]["rounds"]
        self.assertEqual([x["round_id"] for x in rows], [1, 2])
        self.assertEqual(rows[0]["method"], "round1_equal")
        self.assertIsNone(rows[0]["contribution_gini"])

    def test_filter_round(self):
        h, p = self.fixture()
        code, out, _ = self.run_command("show-allocations", h, p, "--round", "2")
        self.assertEqual(code, 0)
        self.assertEqual(len(json.loads(out)["result"]["rounds"]), 1)

    def test_unknown_round(self):
        h, p = self.fixture()
        self.assertEqual(
            self.run_command("show-allocations", h, p, "--round", "9")[0], 2
        )

    def test_unknown_participant(self):
        h, p = self.fixture()
        self.assertEqual(
            self.run_command("show-allocations", h, p, "--participant", "impostor")[0],
            2,
        )

    def test_accumulation_matches_source(self):
        h, p = self.fixture()
        code, out, _ = self.run_command("accumulate", h, p)
        self.assertEqual(code, 0)
        result = json.loads(out)["result"]
        self.assertEqual(
            result["total_allocated_units"],
            accumulate_unpaid(h.ledger, h.identity).total_allocated_units,
        )

    def test_retained(self):
        from fractions import Fraction

        h, p = self.fixture(weights=(Fraction(),) * 3)
        code, out, _ = self.run_command("accumulate", h, p)
        self.assertEqual(code, 0)
        self.assertEqual(json.loads(out)["result"]["total_retained_units"], 8000)

    def test_history(self):
        h, p = self.fixture()
        code, out, _ = self.run_command(
            "contribution-history", h, p, "--participant", h.registry.ids[0]
        )
        self.assertEqual(code, 0)
        self.assertEqual(len(json.loads(out)["result"]["histories"]), 1)

    def test_fairness(self):
        h, p = self.fixture()
        code, out, err = self.run_command("fairness", h, p)
        self.assertEqual(code, 0, err)
        body = json.loads(out)["result"]["report"]
        self.assertIn("cumulative_all_registered", body)
        self.assertIn("cumulative_eligible_only", body)
        self.assertIn("adaptive_stability", body)
        self.assertIn("full_run_stability", body)
        self.assertIn("manipulation_indicators", body)

    def test_comparison_primary_secondary(self):
        h, p = self.fixture()
        code, out, err = self.run_command("compare-policies", h, p)
        self.assertEqual(code, 0, err)
        body = json.loads(out)["result"]["report"]
        self.assertEqual(body["primary"]["included_round_ids"], [2])
        self.assertEqual(body["secondary"]["included_round_ids"], [1, 2])
        self.assertEqual(len(body["primary"]["policies"]), 4)

    def test_draft_matches_source(self):
        h, p = self.fixture()
        code, out, _ = self.run_command("settlement-draft", h, p)
        self.assertEqual(code, 0)
        self.assertEqual(
            json.loads(out)["result"]["draft"]["total_allocated_units"],
            prepare(h).draft.total_allocated_units,
        )
        body = json.loads(out)
        self.assertEqual(body["draft_content_sha256"], prepare(h).draft.content_sha256)
        self.assertEqual(
            body["draft_confirmation_total_units"],
            prepare(h).draft.total_allocated_units,
        )
        self.assertNotEqual(body["draft_content_sha256"], body["result_content_sha256"])

    def test_failed_draft(self):
        h, p = self.fixture(maximum=5, rounds=2, reason="failed")
        code, out, _ = self.run_command("settlement-draft", h, p)
        self.assertEqual(code, 4)
        self.assertIsNone(json.loads(out)["result"]["draft"])

    def test_stale_draft(self):
        h, p = self.fixture()
        candidate = h.root / "draft.json"
        candidate.write_text(prepare(h).draft.to_json())
        (h.root / "model_2.json").write_text("changed")
        self.assertEqual(
            self.run_command("settlement-draft", h, p, "--candidate", str(candidate))[
                0
            ],
            4,
        )

    def test_repeated_readonly(self):
        h, p = self.fixture()
        before = tuple(h.ledger._connection.iterdump())
        first = self.run_command("accumulate", h, p)
        second = self.run_command("accumulate", h, p)
        self.assertEqual(first, second)
        self.assertEqual(before, tuple(h.ledger._connection.iterdump()))

    def test_export_command(self):
        h, p = self.fixture()
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        target = Path(temporary.name) / "report.md"
        code, out, err = invoke(
            [
                "export-report",
                "--config",
                str(p),
                "--report",
                "accumulate",
                "--format",
                "markdown",
                "--output",
                str(target),
            ],
            adapter_loader=synthetic_loader(h),
        )
        self.assertEqual(code, 0, err)
        self.assertIn("Nonpayable", out)
        self.assertTrue(target.is_file())

    def test_missing_reward_coverage(self):
        h, p = self.fixture(omit=(2,))
        code, out, _ = self.run_command("accumulate", h, p)
        self.assertEqual(code, 4)
        self.assertIn("provisional", out)
        self.assertEqual(json.loads(out)["result"]["missing_round_ids"], [2])

    def test_missing_executed_allocation_is_held(self):
        h, p = self.fixture(omit=(2,))
        code, out, _ = self.run_command("show-allocations", h, p, "--round", "2")
        self.assertEqual(code, 4)
        self.assertEqual(json.loads(out)["result"]["missing_or_held_round"], 2)
        self.assertEqual(json.loads(out)["result"]["rounds"], [])

    def test_unsupported_adapter(self):
        h, p = self.fixture()
        code, _, _ = invoke(["inspect-run", "--config", str(p)])
        self.assertEqual(code, 7)

    def test_non_v7_configuration_without_partition_fields(self):
        h, p = self.fixture(n=5)
        data = json.loads(p.read_text())
        data["adapter"] = {
            "id": h.adapter.adapter_id,
            "synthetic_origin": str(h.root),
            "client_scheme": "arbitrary strings",
        }
        p.write_text(json.dumps(data))
        code, out, err = self.run_command("accumulate", h, p)
        self.assertEqual(code, 0, err)
        self.assertEqual(json.loads(out)["registered_participant_count"], 5)

    def test_explicit_review_and_identical_retry(self):
        h, p = self.fixture()
        draft = prepare(h).draft
        review_policy = h.root / "review_policy.json"
        review_policy.write_text(
            json.dumps(
                dict(
                    version="local-test",
                    reviewers=[
                        dict(reviewer_id="researcher", can_accept=True, can_reject=True)
                    ],
                )
            )
        )
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        path = Path(temporary.name) / "reviews.sqlite3"
        args = [
            "submit-review",
            "--config",
            str(p),
            "--review-store",
            str(path),
            "--request-id",
            "explicit-review",
            "--review-policy",
            str(review_policy),
            "--reviewer",
            "researcher",
            "--decision",
            "accepted_nonpayable",
            "--confirm-draft-sha256",
            draft.content_sha256,
            "--confirm-total-units",
            str(draft.total_allocated_units),
            "--note",
            "Explicit offline test review",
            "--confirm-nonpayable",
            "--format",
            "json",
        ]
        first = invoke(args, adapter_loader=synthetic_loader(h))
        second = invoke(args, adapter_loader=synthetic_loader(h))
        self.assertEqual(first[0], 0, first[2])
        self.assertEqual(first, second)
        with ReviewStore(path, read_only=True) as store:
            self.assertEqual(len(store.list_reviews(h.identity)), 1)
        code, out, err = self.run_command(
            "inspect-review",
            h,
            p,
            "--review-store",
            str(path),
            "--request-id",
            "explicit-review",
        )
        self.assertEqual(code, 0, err)
        self.assertIn("verified_current", out)


def count_test(n):
    def test(self):
        h, p = self.fixture(n=n)
        code, out, err = self.run_command("accumulate", h, p)
        self.assertEqual(code, 0, err)
        data = json.loads(out)
        self.assertEqual(data["registered_participant_count"], n)
        self.assertEqual(len(data["result"]["participants"]), n)

    return test


for n in (1, 2, 3, 4, 5, 10):
    setattr(GenericCLIIntegrationTests, f"test_generalized_{n}", count_test(n))


class V7CLIIntegrationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        completion_fixtures.V7CompletionTests.setUpClass()
        cls.addClassCleanup(completion_fixtures.V7CompletionTests.doClassCleanups)

    def fixture(self, name="normal"):
        h = completion_fixtures.V7CompletionTests()
        h.setUp()
        self.addCleanup(h.doCleanups)
        h.load_case(name)
        return h, configuration(h)

    def test_real_allowlisted_adapter_pipeline(self):
        h, p = self.fixture()
        before = tuple(h.ledger._connection.iterdump())
        for command in (
            "inspect-run",
            "verify-run",
            "show-allocations",
            "accumulate",
            "contribution-history",
            "fairness",
            "compare-policies",
            "settlement-draft",
        ):
            with self.subTest(command=command):
                code, out, err = invoke(
                    [command, "--config", str(p), "--format", "json"]
                )
                self.assertEqual(code, 0, err)
                self.assertTrue(json.loads(out)["nonpayable"])
        self.assertEqual(before, tuple(h.ledger._connection.iterdump()))

    def test_actual_module_process(self):
        import subprocess
        import sys

        h, p = self.fixture()
        result = subprocess.run(
            [
                sys.executable,
                "-m",
                "src.rewards",
                "accumulate",
                "--config",
                str(p),
                "--format",
                "json",
            ],
            capture_output=True,
            text=True,
        )
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(
            json.loads(result.stdout)["result"]["total_budget_units"], 30000
        )

    def test_cli_no_network_chain_training_or_private_data(self):
        from contextlib import ExitStack
        from unittest.mock import patch

        h, p = self.fixture()
        original = Path.open

        def guarded(path, *args, **kwargs):
            name = str(path).lower().replace("\\", "/")
            if "final_test" in name or "final-test" in name or "/clients/" in name:
                raise AssertionError("forbidden dataset")
            return original(path, *args, **kwargs)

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
        )
        before = tuple(h.ledger._connection.iterdump())
        with ExitStack() as stack:
            mocks = [
                stack.enter_context(patch(x, side_effect=AssertionError("forbidden")))
                for x in targets
            ]
            stack.enter_context(patch.object(Path, "open", guarded))
            code, out, err = invoke(
                ["fairness", "--config", str(p), "--format", "json"]
            )
            self.assertEqual(code, 0, err)
            for mocked in mocks:
                mocked.assert_not_called()
        self.assertEqual(before, tuple(h.ledger._connection.iterdump()))

    def test_approved_early_stopping(self):
        h, p = self.fixture("early")
        code, out, err = invoke(["verify-run", "--config", str(p), "--format", "json"])
        self.assertEqual(code, 0, err)
        self.assertEqual(
            json.loads(out)["result"]["completion"]["training_status"],
            "success_early_stop",
        )

    def test_export_all_formats(self):
        h, p = self.fixture()
        with tempfile.TemporaryDirectory() as folder:
            hashes = []
            for fmt, extension in (
                ("json", "json"),
                ("markdown", "md"),
                ("text", "txt"),
                ("csv", "csv"),
            ):
                target = Path(folder) / ("report." + extension)
                code, out, err = invoke(
                    [
                        "accumulate",
                        "--config",
                        str(p),
                        "--format",
                        fmt,
                        "--output",
                        str(target),
                    ]
                )
                self.assertEqual(code, 0, err)
                self.assertTrue(target.stat().st_size)
                hashes.append(out.split("Semantic SHA-256: ")[1].strip())
            self.assertEqual(len(set(hashes)), 1)

    def test_real_allowlisted_explicit_review(self):
        h, p = self.fixture()
        draft = prepare(h).draft
        policy_path = h.root / "cli_review_policy.json"
        policy_path.write_text(
            json.dumps(
                dict(
                    version="synthetic-review",
                    reviewers=[
                        dict(
                            reviewer_id="synthetic-reviewer",
                            can_accept=True,
                            can_reject=True,
                        )
                    ],
                )
            )
        )
        review_path = h.root / "cli_reviews.sqlite3"
        args = [
            "submit-review",
            "--config",
            str(p),
            "--review-store",
            str(review_path),
            "--request-id",
            "v7-cli-review",
            "--review-policy",
            str(policy_path),
            "--reviewer",
            "synthetic-reviewer",
            "--decision",
            "accepted_nonpayable",
            "--confirm-draft-sha256",
            draft.content_sha256,
            "--confirm-total-units",
            str(draft.total_allocated_units),
            "--note",
            "Explicit synthetic nonpayable V7 review",
            "--confirm-nonpayable",
            "--format",
            "json",
        ]
        first = invoke(args)
        second = invoke(args)
        self.assertEqual(first[0], 0, first[2])
        self.assertEqual(first, second)
        body = json.loads(first[1])
        self.assertFalse(body["payment_authorized"])
        with ReviewStore(review_path, read_only=True) as store:
            self.assertEqual(len(store.list_reviews(h.identity)), 1)

    def test_demo_normal_json(self):
        code, out, err = invoke(["demo", "--format", "json"])
        self.assertEqual(code, 0, err)
        data = json.loads(out)
        self.assertEqual(data["evidence_kind"], "verified_synthetic_test_data")
        self.assertIn("manipulation", data["result"])
        self.assertIn("No decision submitted", data["result"]["review"])

    def test_demo_early_json(self):
        code, out, err = invoke(["demo", "--early-stop", "--format", "json"])
        self.assertEqual(code, 0, err)
        self.assertEqual(
            json.loads(out)["result"]["completion"]["training_status"],
            "success_early_stop",
        )
