"""Integrated repaired workflow, with generated data and temporary permissions only."""

import ast
import io
import json
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from unittest.mock import patch

from scripts import aggregate_rewards_v1 as aggregate
from scripts import guarded_reward_capture_v5 as guarded
from scripts import matched_baseline_v1 as baseline
from scripts import research_tools_v1 as tools
from scripts import reward_analysis_v1 as analysis
from scripts import reward_workflow_v1 as wf
from src.rewards import registry_representation as representation
from src.rewards.accumulation import accumulate_unpaid
from src.rewards.budget import canonical_hash
from src.rewards.evidence import document
from src.rewards.prospective import ProspectiveAuthorization
from tests.reward_workflow_fixtures import descriptor, fixture, permission, save


class WorkingVersionIntegrationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.temp = tempfile.TemporaryDirectory()
        cls.addClassCleanup(cls.temp.cleanup)
        cls.root = Path(cls.temp.name)
        cls.case = fixture(cls.root / "normal", 42)
        cls.early = fixture(cls.root / "early", 123, early=True, prospective=True)

    def test_environment_imports(self):
        self.assertEqual(
            tools.environment()["status"], "environment_verified_no_execution"
        )

    def test_capture_cli_read_only(self):
        c = self.case
        before = wf.inventory(c["root"] / "capture")
        with (
            patch(
                "sys.argv",
                [
                    "research_tools_v1",
                    "verify-capture",
                    "--config",
                    str(c["config_file"]),
                    "--config-sha256",
                    c["config_ref"]["sha256"],
                ],
            ),
            redirect_stdout(io.StringIO()) as output,
        ):
            tools.main()
        self.assertEqual(
            json.loads(output.getvalue())["status"], "verified_exact_capture_parity"
        )
        self.assertEqual(before, wf.inventory(c["root"] / "capture"))

    def test_ledger_cli_read_only(self):
        c = self.case
        ref = c["root"] / "ledger_ref.json"
        save(ref, wf.reference(c["root"] / "results/rewards.sqlite3"))
        with (
            patch(
                "sys.argv",
                [
                    "research_tools_v1",
                    "verify-ledger",
                    "--config",
                    str(c["config_file"]),
                    "--config-sha256",
                    c["config_ref"]["sha256"],
                    "--ledger-reference",
                    str(ref),
                ],
            ),
            redirect_stdout(io.StringIO()) as output,
        ):
            tools.main()
        self.assertEqual(
            json.loads(output.getvalue())["status"], "verified_nonpayable_ledger"
        )

    def test_analysis_unapproved_stays_blocked(self):
        with self.assertRaises(ValueError):
            analysis.execute(
                self.case["config_file"],
                self.case["config_ref"]["sha256"],
                approved=True,
            )

    def test_analysis_execution_cli_generated_data_only(self):
        c = fixture(
            self.root / "analysis_cli", 777, early=True, prospective=True, execute=False
        )
        with (
            permission(c["root"], c["config_file"], "reward_analysis"),
            patch.object(
                analysis, "required_prospective_pin", return_value=c["auth_pin"]
            ),
            patch(
                "sys.argv",
                [
                    "reward_analysis_v1",
                    "--config",
                    str(c["config_file"]),
                    "--config-sha256",
                    c["config_ref"]["sha256"],
                    "--execute-approved-analysis",
                ],
            ),
            redirect_stdout(io.StringIO()) as output,
        ):
            analysis.main()
        receipt = ast.literal_eval(output.getvalue().strip())
        manifest = json.loads(wf.pinned(receipt))
        self.assertEqual(
            canonical_hash(manifest["payload"]), manifest["canonical_sha256"]
        )
        status_file = c["root"] / "results/status.json"
        self.assertEqual(
            manifest["payload"]["files"]["status.json"],
            wf.digest(status_file.read_bytes()),
        )
        status = json.loads(status_file.read_bytes())
        self.assertEqual(status["status"], "verified_nonpayable")
        self.assertEqual(status["review"], "unapproved")
        self.assertFalse(status["training_executed"])
        self.assertTrue((c["root"] / "results/rewards.sqlite3").is_file())

    def test_prospective_fixture_frozen_before_capture(self):
        from tests import reward_workflow_fixtures as fixtures

        original = fixtures.run_offline
        root = self.root / "prospective_before_capture"

        def observed(**kwargs):
            payload = json.loads((root / "budget.json").read_bytes())["payload"]
            self.assertEqual(payload["rate_units"], 10000)
            self.assertNotIn("executed_round_ids", payload)
            self.assertFalse((root / "capture").exists())
            return original(**kwargs)

        with patch.object(fixtures, "run_offline", side_effect=observed):
            fixture(root, 1001, early=True, prospective=True, execute=False)

    def test_guarded_v5_requires_explicit_permission(self):
        with self.assertRaises(ValueError):
            guarded.execute(self.case["config_file"], approved=False)

    def test_baseline_ambiguous_operation_rejected(self):
        with (
            patch(
                "sys.argv",
                [
                    "matched_baseline_v1",
                    "--config",
                    "missing.json",
                    "--config-sha256",
                    "a" * 64,
                    "--inventory",
                    "missing_inventory.json",
                    "--execute-approved-baseline",
                ],
            ),
            self.assertRaisesRegex(ValueError, "choose one"),
        ):
            baseline.main()

    def test_v5_capture_prepare_cli_is_disabled(self):
        c = self.early
        future = self.root / "future_capture"
        config = dict(
            schema_version="guarded_capture_v5",
            identity=c["config"]["identity"],
            bundle_root=c["config"]["bundle_root"],
            manifest_sha256=c["config"]["manifest_sha256"],
            source_sha256=c["config"]["source_sha256"],
            registry_reference=c["config"]["registry_reference"],
            baseline_root=c["config"]["baseline"]["root"],
            baseline_inventory_reference=c["config"]["baseline"]["inventory_reference"],
            prospective_reference=c["config"]["budget"]["reference"],
            attempt_directory=str(future),
            diagnostics_directory=str(future / "handle_diagnostics"),
            wrapper_sha256=wf.digest(Path(guarded.__file__).read_bytes()),
            minimum_free_bytes=5 * 1024**3,
            nonpayable=True,
        )
        spec = self.root / "capture_spec.json"
        ref = save(
            spec,
            dict(
                schema_version="guarded_capture_preparation_v1",
                baseline_configuration=dict(
                    path=str(c["baseline_config"]), sha256=c["baseline_pin"]
                ),
                baseline_inventory_reference=config["baseline_inventory_reference"],
                capture_configuration=config,
            ),
        )
        target = self.root / "capture_disabled_config.json"
        before = guarded.APPROVALS.read_bytes()
        with (
            patch(
                "sys.argv",
                [
                    "research_tools_v1",
                    "prepare-capture",
                    "--config",
                    str(spec),
                    "--config-sha256",
                    ref["sha256"],
                    "--output",
                    str(target),
                ],
            ),
            redirect_stdout(io.StringIO()) as output,
        ):
            tools.main()
        self.assertFalse(json.loads(output.getvalue())["execution_enabled"])
        self.assertEqual(guarded.APPROVALS.read_bytes(), before)
        self.assertFalse(future.exists())

    def test_demo_unknown_seed_rejected_before_creation(self):
        target = self.root / "invalid_demo"
        with self.assertRaises(ValueError):
            tools.demo(target, [42, 999])
        self.assertFalse(target.exists())

    def test_registry_compatibility_through_complete_accounting(self):
        c = fixture(
            self.root / "crlf_pipeline",
            2026,
            early=True,
            prospective=True,
            execute=False,
        )
        registry = c["root"] / "approved_crlf.json"
        registry.write_bytes(
            (c["root"] / "registry.json").read_bytes().replace(b"\n", b"\r\n")
        )
        auth_file = Path(c["config"]["budget"]["reference"]["path"])
        payload = json.loads(auth_file.read_bytes())["payload"]
        payload["registry_reference"] = wf.reference(registry)
        pin = canonical_hash(payload)
        save(auth_file, dict(payload=payload, canonical_sha256=pin))
        config = c["config"]
        config["registry_reference"] = wf.reference(registry)
        config["budget"]["reference"]["sha256"] = pin
        c["config_ref"] = save(c["config_file"], config)
        with self.assertRaisesRegex(ValueError, "resolved registry mismatch"):
            analysis.verify(c["config_file"], c["config_ref"]["sha256"])
        self.assertFalse((c["root"] / "results").exists())
        auth = ProspectiveAuthorization(str(auth_file), pin, c["identity"])
        body = representation.proof_payload(auth, registry.read_bytes())
        proof = c["root"] / "proof.json"
        save(proof, dict(payload=body, canonical_sha256=canonical_hash(body)))
        catalog = c["root"] / "proof_catalog.json"
        save(
            catalog,
            dict(
                schema_version="registry_representation_requirements_v1",
                requirements=[
                    dict(
                        identity=document(c["identity"]),
                        reference=dict(path=str(proof), sha256=canonical_hash(body)),
                    )
                ],
            ),
        )
        with (
            patch.object(representation, "CATALOG", catalog),
            permission(c["root"], c["config_file"], "reward_analysis"),
            patch.object(analysis, "required_prospective_pin", return_value=pin),
        ):
            analysis.execute(c["config_file"], c["config_ref"]["sha256"], approved=True)
            ref = descriptor(c)
            self.assertEqual(aggregate.verify_result(ref)["executed_rounds"], 2)
            with wf.readonly_ledger(c["root"] / "results/rewards.sqlite3") as ledger:
                accumulated = accumulate_unpaid(ledger, c["identity"])
                self.assertIsNotNone(accumulated)
            original = proof.read_bytes()
            proof.write_bytes(original.replace(b"crlf_to_lf_v1", b"crlf_to_lf_v2"))
            with self.assertRaises(ValueError):
                aggregate.verify_result(ref)
            proof.write_bytes(original)
            self.assertEqual(aggregate.verify_result(ref)["executed_rounds"], 2)
        self.assertEqual(
            wf.digest(registry.read_bytes()),
            body["approved_registry_reference"]["sha256"],
        )


if __name__ == "__main__":
    unittest.main()
