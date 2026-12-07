import os
import shutil
import tempfile
import unittest
from contextlib import ExitStack
from dataclasses import FrozenInstanceError, replace
from decimal import Decimal
from pathlib import Path
from unittest.mock import patch

from src.rewards.allocation import allocate_round1
from src.rewards.evidence import digest, json_bytes, read_json
from src.rewards.policy import load_policy
from src.rewards.runner import run_offline
from src.rewards.schema import (
    CalculationScope,
    RewardValidationError,
    RoundRewardStatus,
    TransferStatus,
)
from tests.test_reward_runner import make_bundle, synthetic_context


class RewardRoundOneTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.temporary = tempfile.TemporaryDirectory()
        base = Path(cls.temporary.name)
        cls.bundle = base / "inputs"
        cls.pin = make_bundle(cls.bundle, rounds=1)
        cls.identity, cls.registry = synthetic_context()
        cls.original = base / "original"
        with patch.dict(os.environ, {"V7_PHASE_GATEWAY": ""}):
            cls.training_result = run_offline(
                bundle_root=cls.bundle,
                expected_manifest_sha256=cls.pin,
                identity=cls.identity,
                registry=cls.registry,
                output=cls.original,
            )

    @classmethod
    def tearDownClass(cls):
        cls.temporary.cleanup()

    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name) / "copy"
        shutil.copytree(self.original, self.root)

    def allocate(self, **changes):
        args = dict(
            evidence_root=self.root,
            identity=self.identity,
            registry=self.registry,
            budget_units=10000,
            expected_run_manifest_sha256=self.training_result.run_manifest.sha256,
            expected_round_manifest_sha256=self.training_result.round_manifests[
                0
            ].sha256,
            reference_tie_order=("calyx", "bezero", "sylvera"),
            bundle_root=self.bundle,
        )
        args.update(changes)
        return allocate_round1(**args)

    def test_reference_three_agencies_and_no_attribution(self):
        result = self.allocate()
        self.assertIs(result.status, RoundRewardStatus.FINALIZED_UNPAID)
        self.assertEqual(
            [
                (a.participation.agency_id, a.participation.partition_id, a.basic_units)
                for a in result.allocations
            ],
            [("calyx", 0, 3334), ("bezero", 1, 3333), ("sylvera", 2, 3333)],
        )
        self.assertTrue(
            all(
                a.bonus_units == 0 and a.contribution is None
                for a in result.allocations
            )
        )
        self.assertIsNone(result.contribution_gini)
        self.assertIsNone(result.basic_fraction)
        self.assertEqual(result.retained_units, 0)
        self.assertEqual(result.method.value, "round1_equal")
        self.assertEqual(result.precision, Decimal("0.01"))

    def test_repeatable_immutable_unpaid_simulation(self):
        result = self.allocate()
        self.assertEqual(result, self.allocate())
        self.assertIs(result.identity.scope, CalculationScope.SIMULATION)
        self.assertIs(result.transfer_status, TransferStatus.NOT_SUBMITTED)
        with self.assertRaises(FrozenInstanceError):
            result.budget_units = 2

    def test_missing_agency_holds(self):
        (self.root / "rounds/round_000001/updates/2_sylvera.json").unlink()
        result = self.allocate()
        self.assertIs(result.status, RoundRewardStatus.HELD)
        self.assertEqual(result.allocations, ())
        self.assertIsNone(result.retained_units)

    def test_missing_identity_holds(self):
        (self.root / "rounds/round_000001/updates/0_calyx_identity.json").unlink()
        self.assertIs(self.allocate().status, RoundRewardStatus.HELD)

    def test_unreliable_identity_holds(self):
        (self.root / "rounds/round_000001/updates/0_calyx_identity.json").write_bytes(
            b"{}"
        )
        self.assertIs(self.allocate().status, RoundRewardStatus.HELD)

    def test_incomplete_round_holds(self):
        (self.root / "rounds/round_000001/manifest.json").unlink()
        self.assertIs(self.allocate().status, RoundRewardStatus.HELD)

    def test_duplicate_and_conflicting_update_entries_hold(self):
        path = self.root / "rounds/round_000001/manifest.json"
        original = read_json(path.read_bytes())
        for conflicting in (False, True):
            manifest = read_json(json_bytes(original))
            entry = dict(manifest["updates"][0])
            if conflicting:
                entry["num_examples"] += 1
            manifest["updates"].append(entry)
            raw = json_bytes(manifest)
            path.write_bytes(raw)
            self.assertIs(
                self.allocate(expected_round_manifest_sha256=digest(raw)).status,
                RoundRewardStatus.HELD,
            )

    def test_unused_duplicate_file_never_adds_share(self):
        shutil.copyfile(
            self.root / "rounds/round_000001/updates/0_calyx.json",
            self.root / "rounds/round_000001/updates/retry.json",
        )
        self.assertEqual(len(self.allocate().allocations), 3)

    def test_all_excluded_retains_entire_budget(self):
        result = self.allocate(
            eligibility_exclusions=tuple(
                (a, "synthetic participation exclusion")
                for a in ("calyx", "bezero", "sylvera")
            )
        )
        self.assertEqual(result.retained_units, 10000)
        self.assertTrue(all(a.basic_units == 0 for a in result.allocations))
        self.assertEqual(result.outcome_reason, "no_eligible_agencies")

    def test_one_ineligible_accepted_agency_has_no_payment(self):
        result = self.allocate(
            eligibility_exclusions=(("sylvera", "synthetic exclusion"),)
        )
        self.assertEqual([a.basic_units for a in result.allocations], [5000, 5000, 0])
        self.assertTrue(result.allocations[2].participation.update_accepted)
        self.assertFalse(result.allocations[2].participation.basic_eligible)

    def test_zero_budget_complete_vs_incomplete(self):
        result = self.allocate(budget_units=0)
        self.assertIs(result.status, RoundRewardStatus.FINALIZED_UNPAID)
        self.assertEqual(result.outcome_reason, "zero_budget")
        self.assertEqual(sum(a.basic_units for a in result.allocations), 0)
        (self.root / "rounds/round_000001/manifest.json").unlink()
        self.assertIs(self.allocate(budget_units=0).status, RoundRewardStatus.HELD)

    def test_wrong_round_and_negative_budget_rejected(self):
        for changes in ({"round_id": 2}, {"round_id": True}, {"budget_units": -1}):
            with (
                self.subTest(changes=changes),
                self.assertRaises(RewardValidationError),
            ):
                self.allocate(**changes)

    def test_wrong_run_and_registry_held(self):
        self.assertIs(
            self.allocate(identity=replace(self.identity, run_id="another-run")).status,
            RoundRewardStatus.HELD,
        )
        registry = replace(self.registry, registry_version="another-registry")
        self.assertIs(self.allocate(registry=registry).status, RoundRewardStatus.HELD)

    def test_wrong_policy_and_manifest_pins(self):
        self.assertIs(
            self.allocate(expected_run_manifest_sha256="0" * 64).status,
            RoundRewardStatus.HELD,
        )
        self.assertIs(
            self.allocate(expected_round_manifest_sha256="0" * 64).status,
            RoundRewardStatus.HELD,
        )
        policy = load_policy(
            Path(__file__).resolve().parents[1] / "reward_configs/adaptive_v1.json"
        )
        self.assertIs(
            self.allocate(policy=replace(policy, precision=Decimal("0.001"))).status,
            RoundRewardStatus.HELD,
        )

    def test_exclusions_are_deterministic_and_validated(self):
        a = (("calyx", "reason A"), ("bezero", "reason B"))
        self.assertEqual(
            self.allocate(eligibility_exclusions=a),
            self.allocate(eligibility_exclusions=tuple(reversed(a))),
        )
        for exclusions in ((("unknown", "reason"),), (("calyx", ""),), a + a):
            with (
                self.subTest(exclusions=exclusions),
                self.assertRaises(RewardValidationError),
            ):
                self.allocate(eligibility_exclusions=exclusions)

    def test_display_name_is_not_identity_and_cannot_replace_pinned_registry(self):
        agencies = tuple(
            replace(a, display_name="Renamed") for a in self.registry.agencies
        )
        self.assertIs(
            self.allocate(registry=replace(self.registry, agencies=agencies)).status,
            RoundRewardStatus.HELD,
        )

    def test_budget_reconciliation_small_and_large(self):
        for budget in (1, 2, 3, 10**40):
            result = self.allocate(budget_units=budget)
            self.assertEqual(
                sum(a.basic_units + a.bonus_units for a in result.allocations)
                + result.retained_units,
                budget,
            )

    def test_no_writes_or_blockchain_paths(self):
        before = {
            str(p.relative_to(self.root)): p.read_bytes()
            for p in self.root.rglob("*")
            if p.is_file()
        }
        targets = (
            "src.v7_runtime.server_components",
            "src.server._safe_swarm_distribute",
            "src.server._submit_contract_transaction",
            "src.server._get_or_deploy_swarm",
            "src.v7_runtime.V7Shapley.close_round",
            "src.v7_runtime.V7Shapley.create_coalitions",
            "web3.eth.Eth.send_transaction",
            "web3.eth.Eth.send_raw_transaction",
            "eth_account.Account.sign_transaction",
            "eth_account.Account.sign_message",
            "socket.socket.connect",
            "socket.socket.connect_ex",
            "urllib.request.urlopen",
        )
        with ExitStack() as stack:
            guards = [
                stack.enter_context(
                    patch(target, side_effect=AssertionError("forbidden"))
                )
                for target in targets
            ]
            self.allocate()
            for guard in guards:
                guard.assert_not_called()
        after = {
            str(p.relative_to(self.root)): p.read_bytes()
            for p in self.root.rglob("*")
            if p.is_file()
        }
        self.assertEqual(before, after)

    def test_renamed_display_names_keep_payments_in_fresh_valid_evidence(self):
        registry = replace(
            self.registry,
            agencies=tuple(
                replace(a, display_name="Changed " + a.agency_id)
                for a in self.registry.agencies
            ),
        )
        output = self.root.parent / "renamed"
        with patch.dict(os.environ, {"V7_PHASE_GATEWAY": ""}):
            result = run_offline(
                bundle_root=self.bundle,
                expected_manifest_sha256=self.pin,
                identity=self.identity,
                registry=registry,
                output=output,
            )
        allocation = self.allocate(
            evidence_root=output,
            registry=registry,
            expected_run_manifest_sha256=result.run_manifest.sha256,
            expected_round_manifest_sha256=result.round_manifests[0].sha256,
        )
        self.assertEqual(
            [a.basic_units for a in allocation.allocations], [3334, 3333, 3333]
        )

    def test_comparison_scope_and_configurable_precision(self):
        identity = replace(self.identity, scope=CalculationScope.COMPARISON)
        policy = replace(
            load_policy(
                Path(__file__).resolve().parents[1] / "reward_configs/adaptive_v1.json"
            ),
            precision=Decimal("0.001"),
        )
        output = self.root.parent / "comparison"
        with patch.dict(os.environ, {"V7_PHASE_GATEWAY": ""}):
            result = run_offline(
                bundle_root=self.bundle,
                expected_manifest_sha256=self.pin,
                identity=identity,
                registry=self.registry,
                output=output,
                policy=policy,
            )
        allocation = self.allocate(
            evidence_root=output,
            identity=identity,
            policy=policy,
            expected_run_manifest_sha256=result.run_manifest.sha256,
            expected_round_manifest_sha256=result.round_manifests[0].sha256,
        )
        self.assertIs(allocation.status, RoundRewardStatus.FINALIZED_UNPAID)
        self.assertIs(allocation.identity.scope, CalculationScope.COMPARISON)
        self.assertEqual(allocation.precision, Decimal("0.001"))
        self.assertIs(
            self.allocate(evidence_root=output).status, RoundRewardStatus.HELD
        )

    def test_wrong_policy_identity_is_rejected(self):
        with self.assertRaises(RewardValidationError):
            self.allocate(identity=replace(self.identity, policy_version="unapproved"))

    def test_derived_totals_and_eligible_ids(self):
        result = self.allocate()
        self.assertEqual(result.eligible_agency_ids, ("calyx", "bezero", "sylvera"))
        self.assertEqual(
            [a.total_units for a in result.allocations], [3334, 3333, 3333]
        )

    def test_inconsistent_rounding_metadata_is_rejected(self):
        result = self.allocate()
        for changes in (
            {"precision": Decimal("0.03")},
            {"rounding_method": "random"},
            {"eligibility_exclusions": (("calyx", "excluded"),)},
        ):
            with (
                self.subTest(changes=changes),
                self.assertRaises(RewardValidationError),
            ):
                replace(result, **changes)
