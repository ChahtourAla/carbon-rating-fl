"""Exact version-2 policy controls, including unchanged legacy behavior."""

import json
import tempfile
import unittest
from fractions import Fraction as F
from pathlib import Path

from src.rewards.budget import canonical_hash
from src.rewards.inverse_gini_v2 import POLICY, allocate_v2, load_policy_v2
from src.rewards.policy import load_policy
from src.rewards.schema import RewardValidationError


class InverseGiniV2Tests(unittest.TestCase):
    def allocate(self, values=(1, 1, 1), **overrides):
        args = dict(
            round_id=2,
            budget_units=10000,
            participant_ids=("a", "b", "c"),
            signed=tuple(zip(("a", "b", "c"), map(F, values), strict=True)),
            basic_eligible=("a", "b", "c"),
            bonus_eligible=("a", "b", "c"),
            source_sha256="a" * 64,
        )
        args.update(overrides)
        return allocate_v2(**args)

    def test_equal_scores_forty_percent_basic(self):
        r = self.allocate()["payload"]
        self.assertEqual(r["basic_fraction_exact"], "2/5")
        self.assertEqual((r["basic_pool_units"], r["bonus_pool_units"]), (4000, 6000))

    def test_maximum_inequality_twenty_percent_basic(self):
        r = self.allocate((1, 0, 0))["payload"]
        self.assertEqual(r["basic_fraction_exact"], "1/5")
        self.assertEqual(r["bonus_pool_units"], 8000)
        self.assertEqual(sum(p["bonus_units"] for p in r["payments"][1:]), 0)

    def test_fraction_decreases_as_inequality_increases(self):
        fractions = [
            F(self.allocate(v)["payload"]["basic_fraction_exact"])
            for v in ((1, 1, 1), (2, 1, 1), (1, 0, 0))
        ]
        self.assertGreater(fractions[0], fractions[1])
        self.assertGreater(fractions[1], fractions[2])

    def test_signed_negative_preserved_bonus_zero(self):
        r = self.allocate((-1, 0, 1))["payload"]
        self.assertEqual(r["payments"][0]["signed_exact"], "-1")
        self.assertEqual(r["payments"][0]["bonus_units"], 0)
        self.assertFalse(r["payments"][0]["bonus_eligible"])

    def test_no_positive_fallback_unchanged(self):
        r = self.allocate((-1, 0, -2))["payload"]
        self.assertEqual((r["basic_pool_units"], r["retained_units"]), (2000, 8000))
        self.assertIsNone(r["normalized_contribution_gini_exact"])

    def test_no_basic_eligible_retains_all(self):
        r = self.allocate(basic_eligible=(), bonus_eligible=())["payload"]
        self.assertEqual(r["retained_units"], 10000)

    def test_positive_but_bonus_ineligible_uses_fallback(self):
        self.assertEqual(
            self.allocate(bonus_eligible=())["payload"]["method"],
            "no_positive_fallback",
        )

    def test_round1_equal_no_attribution(self):
        r = self.allocate(round_id=1, signed=None)["payload"]
        self.assertEqual(
            sorted(p["total_units"] for p in r["payments"]), [3333, 3333, 3334]
        )
        self.assertIsNone(r["contribution_gini_exact"])
        self.assertEqual(r["bonus_pool_units"], 0)
        self.assertTrue(all(not p["bonus_eligible"] for p in r["payments"]))

    def test_round1_rejects_fabricated_shapley(self):
        with self.assertRaises(RewardValidationError):
            self.allocate(round_id=1)

    def test_exact_inputs_required(self):
        with self.assertRaises(RewardValidationError):
            self.allocate(signed=(("a", 1.0), ("b", F(1)), ("c", F(1))))

    def test_missing_participant_rejected(self):
        with self.assertRaises(RewardValidationError):
            self.allocate(signed=(("a", F(1)),))

    def test_duplicate_participant_rejected(self):
        with self.assertRaises(RewardValidationError):
            self.allocate(participant_ids=("a", "a", "c"))

    def test_bonus_without_basic_rejected(self):
        with self.assertRaises(RewardValidationError):
            self.allocate(basic_eligible=("a",))

    def test_source_hash_required(self):
        with self.assertRaises(RewardValidationError):
            self.allocate(source_sha256="unverified")

    def test_wrong_tie_order_rejected(self):
        with self.assertRaises(RewardValidationError):
            self.allocate(reference_tie_order=("a", "b"))

    def test_deterministic_hash_and_amounts(self):
        a = self.allocate((F(1, 7), F(3, 11), F(2, 13)))
        self.assertEqual(a, self.allocate((F(1, 7), F(3, 11), F(2, 13))))
        self.assertEqual(a["canonical_sha256"], canonical_hash(a["payload"]))

    def test_source_binding_changes_hash(self):
        self.assertNotEqual(
            self.allocate()["canonical_sha256"],
            self.allocate(source_sha256="b" * 64)["canonical_sha256"],
        )

    def test_varied_budgets_conserve_exactly(self):
        for budget in (0, 1, 2, 3, 7, 9999, 10000, 10001):
            for values in ((1, 2, 3), (-1, -2, 0), (0, 0, 1)):
                r = self.allocate(values, budget_units=budget)["payload"]
                self.assertEqual(
                    sum(p["total_units"] for p in r["payments"]) + r["retained_units"],
                    budget,
                )
                self.assertTrue(all(p["total_units"] >= 0 for p in r["payments"]))

    def test_dynamic_single_participant(self):
        r = self.allocate(
            participant_ids=("a",),
            signed=(("a", F(1)),),
            basic_eligible=("a",),
            bonus_eligible=("a",),
        )["payload"]
        self.assertEqual(r["payments"][0]["total_units"], 10000)
        self.assertEqual(r["basic_fraction_exact"], "2/5")

    def test_policy_tampering_rejected(self):
        with tempfile.TemporaryDirectory() as temp:
            p = Path(temp) / "policy.json"
            p.write_text(json.dumps(POLICY))
            self.assertEqual(load_policy_v2(p), POLICY)
            p.write_text(json.dumps({**POLICY, "payment_authority": True}))
            with self.assertRaises(RewardValidationError):
                load_policy_v2(p)

    def test_legacy_loader_does_not_silently_accept_v2(self):
        with tempfile.TemporaryDirectory() as temp:
            p = Path(temp) / "policy.json"
            p.write_text(json.dumps(POLICY))
            with self.assertRaises(RewardValidationError):
                load_policy(p)

    def test_no_payment_authority(self):
        p = self.allocate()["payload"]
        self.assertTrue(p["nonpayable"])
        self.assertFalse(p["settlement_authority"])

    def test_boolean_policy_type_substitution_rejected(self):
        with tempfile.TemporaryDirectory() as temp:
            p = Path(temp) / "policy.json"
            p.write_text(json.dumps({**POLICY, "payment_authority": 0}))
            with self.assertRaises(RewardValidationError):
                load_policy_v2(p)

    def test_mutated_policy_constant_rejected(self):
        try:
            POLICY["payment_authority"] = True
            with self.assertRaises(RewardValidationError):
                self.allocate()
        finally:
            POLICY["payment_authority"] = False

    def test_independent_audit_agrees_varied_exact_inputs(self):
        from scripts.reallocate_policy_v2 import audit_plan

        for r in range(2, 15):
            signed = dict(a=F(r - 5, 7), b=F(3, r), c=F(1, 13))
            actual = self.allocate(tuple(signed.values()), round_id=r)["payload"]
            amounts, retained, normalized = audit_plan(
                r,
                10000,
                ("a", "b", "c"),
                signed,
                ("a", "b", "c"),
                ("a", "b", "c"),
                tuple(actual["tie_order"]),
                True,
            )
            self.assertEqual(actual["retained_units"], retained)
            self.assertEqual(
                F(actual["normalized_contribution_gini_exact"]), normalized
            )
            for p in actual["payments"]:
                self.assertEqual(
                    (p["basic_units"], p["bonus_units"], p["total_units"]),
                    amounts[p["participant_id"]],
                )

    def test_round_one_unchanged_against_independent_audit(self):
        from scripts.reallocate_policy_v2 import audit_plan

        actual = self.allocate(round_id=1, signed=None)["payload"]
        amounts, retained, _ = audit_plan(
            1,
            10000,
            ("a", "b", "c"),
            None,
            ("a", "b", "c"),
            ("a", "b", "c"),
            tuple(actual["tie_order"]),
            False,
        )
        self.assertEqual(retained, 0)
        self.assertEqual(
            amounts,
            {
                p["participant_id"]: (
                    p["basic_units"],
                    p["bonus_units"],
                    p["total_units"],
                )
                for p in actual["payments"]
            },
        )

    def test_cli_requires_explicit_execution_switch(self):
        import subprocess
        import sys

        with tempfile.TemporaryDirectory() as temp:
            out = Path(temp) / "absent"
            result = subprocess.run(
                [
                    sys.executable,
                    "-m",
                    "scripts.reallocate_policy_v2",
                    "--output",
                    str(out),
                ],
                capture_output=True,
                text=True,
                check=True,
            )
            self.assertEqual(json.loads(result.stdout)["status"], "execution_disabled")
            self.assertFalse(out.exists())

    def test_output_isolation_and_overwrite_protection(self):
        from unittest.mock import patch

        from scripts import reallocate_policy_v2 as runner

        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            with patch.object(runner, "VALIDATION", root):
                runner.validate_output(root / "fresh")
                with self.assertRaises(AssertionError):
                    runner.validate_output(root)
                sealed = root / "old"
                sealed.mkdir()
                (sealed / "result_manifest.json").write_text("{}")
                with self.assertRaises(AssertionError):
                    runner.validate_output(sealed / "child")
                with self.assertRaises(AssertionError):
                    runner.validate_output(root.parent / "outside")

    def test_orchestrator_has_no_training_or_payment_calls(self):
        import ast

        from scripts import reallocate_policy_v2 as runner

        tree = ast.parse(Path(runner.__file__).read_text())
        forbidden = {
            "fit",
            "train",
            "predict",
            "calculate_shapley",
            "finalize_allocation",
            "accept_settlement",
            "send_transaction",
        }
        calls = {
            node.func.attr if isinstance(node.func, ast.Attribute) else node.func.id
            for node in ast.walk(tree)
            if isinstance(node, ast.Call)
            and isinstance(node.func, (ast.Attribute, ast.Name))
        }
        self.assertFalse(calls & forbidden)
        self.assertIn("readonly_ledger", calls)
        self.assertNotIn("connect", calls)

    def test_copy_reader_preserves_original_and_sidecar_inventory(self):
        from scripts import reward_workflow_v1 as wf
        from src.rewards.storage import RewardLedger

        with tempfile.TemporaryDirectory() as temp:
            original = Path(temp) / "original.sqlite3"
            with RewardLedger(original):
                pass

            def fingerprint():
                return {
                    suffix: wf.digest(Path(str(original) + suffix).read_bytes())
                    if Path(str(original) + suffix).exists()
                    else None
                    for suffix in ("", "-wal", "-shm")
                }

            before = fingerprint()
            with wf.readonly_ledger(original) as copy:
                self.assertNotEqual(copy.path.resolve(), original.resolve())
                self.assertEqual(
                    copy._connection.execute("PRAGMA integrity_check").fetchone()[0],
                    "ok",
                )
            self.assertEqual(fingerprint(), before)
