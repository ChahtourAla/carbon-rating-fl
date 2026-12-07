"""Read-only database enforcement, explicit review and protected exports."""

import json
import sqlite3
import tempfile
import unittest
from contextlib import ExitStack
from pathlib import Path
from unittest.mock import patch

from src.rewards.approval import ReviewStore
from src.rewards.reporting import UnsafeExport, export_report
from src.rewards.storage import RewardLedger
from tests.test_reward_cli import configuration, invoke, synthetic_loader
from tests.test_reward_reporting import sample
from tests.test_reward_settlement import make_case, prepare


class CLISafetyTests(unittest.TestCase):
    def fixture(self):
        h, _ = make_case(self, maximum=2)
        return h, configuration(h)

    def test_readonly_ledger_sql_write_blocked(self):
        h, _ = self.fixture()
        with RewardLedger(h.ledger.path, read_only=True) as ledger:
            with self.assertRaises(sqlite3.OperationalError):
                ledger._connection.execute(
                    "INSERT INTO audit_events(kind,detail) VALUES('x','x')"
                )

    def test_readonly_ledger_missing_not_created(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "absent.sqlite3"
            with self.assertRaises(sqlite3.OperationalError):
                RewardLedger(path, read_only=True)
            self.assertFalse(path.exists())

    def test_corrupt_readonly_schema_exit(self):
        h, p = self.fixture()
        with sqlite3.connect(h.ledger.path) as connection:
            connection.execute("PRAGMA user_version=999")
        self.assertEqual(
            invoke(
                ["inspect-run", "--config", str(p)], adapter_loader=synthetic_loader(h)
            )[0],
            5,
        )

    def test_readonly_review_missing_not_created(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "absent.sqlite3"
            with self.assertRaises(sqlite3.OperationalError):
                ReviewStore(path, read_only=True)
            self.assertFalse(path.exists())

    def test_readonly_review_write_blocked(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "reviews.sqlite3"
            with ReviewStore(path):
                pass
            with ReviewStore(path, read_only=True) as store:
                with self.assertRaises(sqlite3.OperationalError):
                    store._connection.execute(
                        "INSERT INTO audit_events(kind,detail) VALUES('x','x')"
                    )

    def test_no_ddl_readonly(self):
        h, _ = self.fixture()
        before = h.ledger.path.read_bytes()
        with RewardLedger(h.ledger.path, read_only=True) as ledger:
            ledger.read_run_snapshot(h.identity)
        self.assertEqual(h.ledger.path.read_bytes(), before)

    def test_no_readonly_auto_approval(self):
        h, p = self.fixture()
        with patch(
            "src.rewards.cli.submit_review",
            side_effect=AssertionError("unexpected approval"),
        ) as approval:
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
                code, _, err = invoke(
                    [command, "--config", str(p), "--format", "json"],
                    adapter_loader=synthetic_loader(h),
                )
                self.assertEqual(code, 0, err)
            approval.assert_not_called()

    def test_no_source_writes(self):
        h, p = self.fixture()
        before = tuple(h.ledger._connection.iterdump())
        models = {q: q.read_bytes() for q in h.root.glob("model_*.json")}
        invoke(
            ["fairness", "--config", str(p), "--format", "json"],
            adapter_loader=synthetic_loader(h),
        )
        self.assertEqual(before, tuple(h.ledger._connection.iterdump()))
        self.assertEqual(models, {q: q.read_bytes() for q in models})

    def test_ledger_change_during_read_holds(self):
        from src.rewards.accumulation import accumulate_unpaid
        from tests.test_reward_accumulation import adaptive

        h, p = self.fixture()

        def changed(*args, **kwargs):
            result = accumulate_unpaid(*args, **kwargs)
            h.ledger.save_allocation(adaptive(h.registry, 3))
            return result

        with patch("src.rewards.cli.accumulate_unpaid", side_effect=changed):
            code, out, _ = invoke(
                ["accumulate", "--config", str(p), "--format", "json"],
                adapter_loader=synthetic_loader(h),
            )
        self.assertEqual(code, 5)
        self.assertEqual(out, "")

    def test_source_change_during_read_holds(self):
        from src.rewards.accumulation import accumulate_unpaid

        h, p = self.fixture()

        def changed(*args, **kwargs):
            result = accumulate_unpaid(*args, **kwargs)
            (h.root / "model_2.json").write_text("changed")
            return result

        with patch("src.rewards.cli.accumulate_unpaid", side_effect=changed):
            self.assertEqual(
                invoke(
                    ["accumulate", "--config", str(p)],
                    adapter_loader=synthetic_loader(h),
                )[0],
                5,
            )

    def test_config_no_dynamic_import(self):
        h, p = self.fixture()
        data = json.loads(p.read_text())
        data["adapter"]["id"] = "os.system"
        p.write_text(json.dumps(data))
        with patch(
            "importlib.import_module", side_effect=AssertionError("dynamic import")
        ):
            self.assertEqual(invoke(["verify-run", "--config", str(p)])[0], 7)

    def test_authorized_entitlement_disabled(self):
        h, p = self.fixture()
        data = json.loads(p.read_text())
        data["identity"]["scope"] = "authorized_entitlement"
        p.write_text(json.dumps(data))
        self.assertEqual(invoke(["accumulate", "--config", str(p)])[0], 2)

    def test_comparison_not_selected_ledger(self):
        h, p = self.fixture()
        before = tuple(h.ledger._connection.iterdump())
        code, out, err = invoke(
            ["compare-policies", "--config", str(p), "--format", "json"],
            adapter_loader=synthetic_loader(h),
        )
        self.assertEqual(code, 0, err)
        self.assertTrue(json.loads(out)["nonpayable"])
        self.assertEqual(before, tuple(h.ledger._connection.iterdump()))

    def review_args(self, h, p):
        draft = prepare(h).draft
        policy = h.root / "local_review.json"
        policy.write_text(
            json.dumps(
                dict(
                    version="local",
                    reviewers=[
                        dict(reviewer_id="reviewer", can_accept=True, can_reject=True)
                    ],
                )
            )
        )
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        return [
            "submit-review",
            "--config",
            str(p),
            "--review-store",
            str(Path(temporary.name) / "reviews.sqlite3"),
            "--request-id",
            "test-review",
            "--review-policy",
            str(policy),
            "--reviewer",
            "reviewer",
            "--decision",
            "accepted_nonpayable",
            "--confirm-draft-sha256",
            draft.content_sha256,
            "--confirm-total-units",
            str(draft.total_allocated_units),
            "--note",
            "Explicit nonpayable review",
            "--confirm-nonpayable",
            "--format",
            "json",
        ]

    def test_missing_nonpayable_confirmation(self):
        h, p = self.fixture()
        args = self.review_args(h, p)
        args.remove("--confirm-nonpayable")
        self.assertEqual(invoke(args, adapter_loader=synthetic_loader(h))[0], 2)
        self.assertFalse((h.root / "reviews.sqlite3").exists())

    def test_wrong_full_hash(self):
        h, p = self.fixture()
        args = self.review_args(h, p)
        args[args.index("--confirm-draft-sha256") + 1] = "f" * 64
        self.assertEqual(invoke(args, adapter_loader=synthetic_loader(h))[0], 2)
        self.assertFalse((h.root / "reviews.sqlite3").exists())

    def test_wrong_total(self):
        h, p = self.fixture()
        args = self.review_args(h, p)
        args[args.index("--confirm-total-units") + 1] = "1"
        self.assertEqual(invoke(args, adapter_loader=synthetic_loader(h))[0], 2)

    def test_unknown_reviewer(self):
        h, p = self.fixture()
        args = self.review_args(h, p)
        args[args.index("--reviewer") + 1] = "unknown"
        self.assertEqual(invoke(args, adapter_loader=synthetic_loader(h))[0], 2)

    def test_empty_note(self):
        h, p = self.fixture()
        args = self.review_args(h, p)
        args[args.index("--note") + 1] = " "
        self.assertEqual(invoke(args, adapter_loader=synthetic_loader(h))[0], 2)

    def test_review_conflict(self):
        h, p = self.fixture()
        args = self.review_args(h, p)
        self.assertEqual(invoke(args, adapter_loader=synthetic_loader(h))[0], 0)
        args[args.index("--decision") + 1] = "rejected_nonpayable"
        self.assertEqual(invoke(args, adapter_loader=synthetic_loader(h))[0], 6)

    def test_review_cannot_target_ledger(self):
        h, p = self.fixture()
        args = self.review_args(h, p)
        args[args.index("--review-store") + 1] = str(h.ledger.path)
        self.assertEqual(invoke(args, adapter_loader=synthetic_loader(h))[0], 2)

    def test_output_cannot_overwrite_ledger(self):
        h, p = self.fixture()
        code, _, _ = invoke(
            [
                "accumulate",
                "--config",
                str(p),
                "--format",
                "json",
                "--output",
                str(h.ledger.path),
            ],
            adapter_loader=synthetic_loader(h),
        )
        self.assertEqual(code, 9)

    def test_output_cannot_write_source_tree(self):
        with self.assertRaises(UnsafeExport):
            export_report(sample(), Path("src/rewards/new_report.json"))

    def test_output_cannot_write_historical_artifacts(self):
        with self.assertRaises(UnsafeExport):
            export_report(sample(), Path("artifacts/new_report.json"))

    def test_output_cannot_overwrite_review(self):
        h, p = self.fixture()
        path = h.root / "reviews.sqlite3"
        with ReviewStore(path):
            pass
        before = path.read_bytes()
        code, _, _ = invoke(
            [
                "accumulate",
                "--config",
                str(p),
                "--format",
                "json",
                "--output",
                str(path),
            ],
            adapter_loader=synthetic_loader(h),
        )
        self.assertEqual(code, 9)
        self.assertEqual(path.read_bytes(), before)

    def test_guard_network_and_training(self):
        h, p = self.fixture()
        targets = (
            "socket.socket.connect",
            "socket.socket.connect_ex",
            "src.rewards.runner.run_offline",
            "src.rewards.cli.submit_review",
        )
        with ExitStack() as stack:
            mocks = [
                stack.enter_context(patch(x, side_effect=AssertionError("forbidden")))
                for x in targets
            ]
            code, _, err = invoke(
                ["accumulate", "--config", str(p), "--format", "json"],
                adapter_loader=synthetic_loader(h),
            )
            self.assertEqual(code, 0, err)
            for mock in mocks:
                mock.assert_not_called()

    def test_sanitized_internal_error(self):
        h, p = self.fixture()
        with patch(
            "src.rewards.cli.accumulate_unpaid",
            side_effect=RuntimeError("secret credential must not print"),
        ):
            code, out, err = invoke(
                ["accumulate", "--config", str(p)], adapter_loader=synthetic_loader(h)
            )
        self.assertEqual(code, 10)
        self.assertNotIn("credential", out + err)

    def test_isolated_manipulation_no_training(self):
        with patch(
            "src.rewards.runner.run_offline", side_effect=AssertionError("no training")
        ):
            code, out, err = invoke(
                ["manipulation", "--scenario", "all", "--format", "json"]
            )
        self.assertEqual(code, 0, err)
        self.assertTrue(json.loads(out)["nonpayable"])

    def test_no_wallet_arguments(self):
        self.assertEqual(invoke(["submit-review", "--wallet", "fake"])[0], 2)

    def test_render_error_no_success_message(self):
        h, p = self.fixture()
        (h.root / "model_2.json").write_bytes(b"changed")
        code, out, _ = invoke(
            ["verify-run", "--config", str(p), "--format", "json"],
            adapter_loader=synthetic_loader(h),
        )
        self.assertEqual(code, 4)
        self.assertNotIn('"completeness_status": "verified_current_nonpayable"', out)

    def test_unknown_source_config_fields(self):
        h, p = self.fixture()
        data = json.loads(p.read_text())
        data["wallet"] = "fake"
        p.write_text(json.dumps(data))
        self.assertEqual(invoke(["inspect-run", "--config", str(p)])[0], 2)

    def test_synthetic_inputs_not_controller_authentication(self):
        code, out, err = invoke(
            ["manipulation", "--scenario", "wallet-boundary", "--format", "json"]
        )
        self.assertEqual(code, 0, err)
        data = json.loads(out)
        self.assertEqual(data["result"]["workflow"][0]["outcome"], "not_applicable")
        self.assertIn("unverified", str(data["trust_limitations"]))
