"""Focused units mode preserves gates and accounting using temporary evidence."""

import copy
import inspect
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from scripts import reward_units_v1 as units
from scripts import reward_workflow_v1 as wf
from src.rewards.budget import canonical_hash
from src.rewards.schema import RewardValidationError
from tests.reward_workflow_fixtures import fixture, permission, save


class UnitsOrchestrationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.temporary = tempfile.TemporaryDirectory()
        cls.addClassCleanup(cls.temporary.cleanup)
        cls.root = Path(cls.temporary.name)
        cls.cases = []
        for prospective in (False, True):
            case = fixture(
                cls.root / str(prospective), prospective=prospective, execute=False
            )
            config = case["config"]
            config["schema_version"] = units.VERSION
            config["units_orchestrator_sha256"] = wf.digest(
                Path(units.__file__).read_bytes()
            )
            save(case["config_file"], config)
            pin = wf.digest(case["config_file"].read_bytes())
            with (
                permission(case["root"], case["config_file"], "reward_analysis"),
                patch.object(
                    units, "required_prospective_pin", return_value=case["auth_pin"]
                ),
            ):
                units.execute(case["config_file"], pin, approved=True)
            cls.cases.append(case)

    def test_both_budget_formats_complete(self):
        for case in self.cases:
            self.assertEqual(
                wf.read_json((case["root"] / "results/status.json").read_bytes())[
                    "status"
                ],
                "verified_nonpayable",
            )

    def test_unrequested_reports_absent(self):
        for case in self.cases:
            names = {p.name for p in (case["root"] / "results").iterdir()}
            self.assertFalse(any("fairness" in n or "comparison" in n for n in names))

    def test_settlement_stays_unapproved(self):
        for case in self.cases:
            status = wf.read_json((case["root"] / "results/status.json").read_bytes())
            self.assertEqual(status["review"], "unapproved")
            self.assertFalse(status["training_executed"])

    def test_no_training_or_payment_invocation(self):
        source = inspect.getsource(units)
        for forbidden in ("run_offline(", "submit_review(", "socket.connect("):
            self.assertNotIn(forbidden, source)

    def test_ledger_created_after_complete_calculation(self):
        source = inspect.getsource(units.execute)
        self.assertLess(
            source.index("incomplete or stale analysis Stage A"),
            source.index("with RewardLedger"),
        )

    def test_source_pin_rejected(self):
        case = self.cases[0]
        config = {**case["config"], "units_orchestrator_sha256": "0" * 64}
        file = self.root / "bad_pin.json"
        ref = save(file, config)
        with self.assertRaisesRegex(
            RewardValidationError, "orchestrator source changed"
        ):
            units.verify(file, ref["sha256"])

    def test_execution_still_requires_permission(self):
        case = self.cases[0]
        with self.assertRaises(RewardValidationError):
            units.execute(
                case["config_file"], wf.digest(case["config_file"].read_bytes())
            )

    def test_absolute_policy_locator_rejected_before_schedule_creation(self):
        case = self.cases[1]
        payload = copy.deepcopy(
            wf.read_json((case["root"] / "budget.json").read_bytes())["payload"]
        )
        payload["reward_policy_reference"]["path"] = str(
            wf.path(payload["reward_policy_reference"]["path"])
        )
        file = self.root / "absolute_policy_authorization.json"
        pin = canonical_hash(payload)
        save(file, dict(payload=payload, canonical_sha256=pin))
        config = copy.deepcopy(case["config"])
        config["budget"]["reference"] = dict(path=str(file), sha256=pin)
        config["output"] = str(self.root / "not_created")
        configuration = self.root / "absolute_policy_configuration.json"
        reference = save(configuration, config)
        with self.assertRaisesRegex(RewardValidationError, "relative"):
            units.verify(configuration, reference["sha256"])
        self.assertFalse(Path(config["output"]).exists())
