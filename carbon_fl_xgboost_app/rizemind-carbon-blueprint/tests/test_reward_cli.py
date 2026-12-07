"""CLI parsing, isolated scenarios and documented error codes."""

import io
import json
import subprocess
import sys
import unittest
from contextlib import redirect_stderr, redirect_stdout

from src.rewards.adapters.configuration import AdapterBinding
from src.rewards.cli import main
from src.rewards.reporting import exact_document


def invoke(argv, **kwargs):
    out, err = io.StringIO(), io.StringIO()
    with redirect_stdout(out), redirect_stderr(err):
        code = main(argv, stdout=out, stderr=err, **kwargs)
    return code, out.getvalue(), err.getvalue()


def configuration(helper):
    data = dict(
        schema_version="reward_run_cli_v1",
        ledger=str(helper.ledger.path),
        identity=exact_document(helper.identity),
        adapter=dict(
            id=helper.adapter.adapter_id,
            evidence_root=str(getattr(helper, "output", helper.root)),
            bundle_root=str(getattr(helper, "bundle", helper.root)),
        ),
        terminal_reference=exact_document(helper.pin),
        evidence_label="synthetic",
    )
    path = helper.root / "cli_config.json"
    path.write_text(json.dumps(data), encoding="utf-8")
    return path


def synthetic_loader(helper):
    def load(settings, snapshot, base):
        if settings["id"] != helper.adapter.adapter_id:
            raise ValueError("unsupported adapter")
        return AdapterBinding(helper.adapter, (helper.root,))

    return load


class CLITests(unittest.TestCase):
    def test_help(self):
        code, out, _ = invoke(["--help"])
        self.assertEqual(code, 0)
        self.assertIn("inspect-run", out)

    def test_help_command(self):
        self.assertIn("manipulation", invoke(["help"])[1])

    def test_version(self):
        self.assertIn("reward_cli_v1", invoke(["--version"])[1])

    def test_invalid_command(self):
        self.assertEqual(invoke(["send-tokens"])[0], 2)

    def test_missing_config(self):
        self.assertEqual(invoke(["inspect-run"])[0], 2)

    def test_missing_file(self):
        self.assertEqual(invoke(["inspect-run", "--config", "nonexistent.json"])[0], 3)

    def test_no_export_default(self):
        self.assertEqual(
            invoke(["export-report", "--config", "x", "--report", "accumulate"])[0], 2
        )

    def test_no_generic_yes(self):
        self.assertEqual(invoke(["submit-review", "--yes"])[0], 2)

    def test_invalid_format(self):
        self.assertEqual(invoke(["manipulation", "--format", "pdf"])[0], 2)

    def test_unknown_scenario(self):
        self.assertEqual(
            invoke(["manipulation", "--scenario", "arbitrary.module"])[0], 2
        )

    def test_resource_limit(self):
        self.assertEqual(invoke(["manipulation", "--participants", "13"])[0], 8)

    def test_huge_resource_request_rejected_before_building(self):
        self.assertEqual(invoke(["manipulation", "--participants", "1000000000"])[0], 8)

    def test_zero_participants(self):
        self.assertEqual(invoke(["manipulation", "--participants", "0"])[0], 2)

    def test_no_attack_target_path(self):
        self.assertEqual(invoke(["manipulation", "--evidence-root", "artifacts"])[0], 2)

    def test_no_payment_command(self):
        self.assertEqual(invoke(["settle-on-chain"])[0], 2)

    def test_actual_module_help(self):
        result = subprocess.run(
            [sys.executable, "-m", "src.rewards", "--help"],
            capture_output=True,
            text=True,
        )
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn("nonpayable", result.stdout)

    def test_sybil_json(self):
        code, out, err = invoke(
            ["manipulation", "--scenario", "sybil", "--format", "json"]
        )
        self.assertEqual(code, 0, err)
        data = json.loads(out)
        self.assertEqual(
            data["result"]["economic"][0]["effects"][-1]["absolute_gain_units"], 746
        )

    def test_workflow_group(self):
        code, out, err = invoke(
            ["manipulation", "--scenario", "workflow", "--format", "json"]
        )
        self.assertEqual(code, 0, err)
        data = json.loads(out)["result"]["workflow"]
        self.assertTrue(any(x["outcome"] == "blocked_by_validation" for x in data))
        self.assertTrue(
            any(x["outcome"] == "blocked_by_storage_constraint" for x in data)
        )

    def test_validation_seed(self):
        code, out, _ = invoke(
            [
                "manipulation",
                "--scenario",
                "validation",
                "--seed",
                "42",
                "--format",
                "json",
            ]
        )
        self.assertEqual(code, 0)
        self.assertEqual(json.loads(out)["result"]["validation_stress"][0]["seed"], 42)

    def test_all_safe_scenarios(self):
        code, out, err = invoke(
            ["manipulation", "--scenario", "all", "--format", "json"]
        )
        self.assertEqual(code, 0, err)
        self.assertTrue(json.loads(out)["nonpayable"])

    def test_repeated_json(self):
        args = ["manipulation", "--scenario", "tiny-positive", "--format", "json"]
        self.assertEqual(invoke(args), invoke(args))

    def test_participant_five(self):
        code, out, err = invoke(
            [
                "manipulation",
                "--scenario",
                "rounding",
                "--participants",
                "5",
                "--format",
                "json",
            ]
        )
        self.assertEqual(code, 0, err)
        self.assertEqual(json.loads(out)["registered_participant_count"], 5)

    def test_one_participant_safe_suite(self):
        code, out, err = invoke(
            ["manipulation", "--participants", "1", "--format", "json"]
        )
        self.assertEqual(code, 0, err)
        self.assertTrue(
            any(
                x["scenario_id"] == "collusion" and x["outcome"] == "not_applicable"
                for x in json.loads(out)["result"]["workflow"]
            )
        )

    def test_ten_participant_rounding(self):
        code, out, err = invoke(
            [
                "manipulation",
                "--participants",
                "10",
                "--scenario",
                "rounding",
                "--format",
                "json",
            ]
        )
        self.assertEqual(code, 0, err)
        self.assertEqual(json.loads(out)["registered_participant_count"], 10)
