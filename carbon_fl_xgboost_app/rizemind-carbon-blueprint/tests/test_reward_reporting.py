"""Presentation preserves existing exact results and never grants authority."""

import csv
import io
import json
import tempfile
import unittest
from dataclasses import FrozenInstanceError
from decimal import Decimal, localcontext
from fractions import Fraction as F
from pathlib import Path

from src.rewards.cli_scenarios import run_scenarios
from src.rewards.reporting import (
    ResearchReport,
    UnsafeExport,
    canonical,
    exact_document,
    export_report,
    make_report,
    render,
    strict_json,
    tabular_rows,
)
from src.rewards.schema import RewardValidationError


def sample(ids=("participant/a", "participant/b")):
    return make_report(
        "accumulate",
        {
            "participants": tuple(
                dict(
                    participant_id=p,
                    basic_units=100,
                    bonus_units=50,
                    total_units=150,
                    signed_value=F(i, 7),
                )
                for i, p in enumerate(ids)
            ),
            "rounds": (dict(round_id=1, budget_units=300, retained_units=0),),
            "undefined": None,
        },
        precision=Decimal("0.01"),
        participant_count=len(ids),
        evidence_kind="verified_synthetic_test_data",
        status="provisional",
    )


class ReportingTests(unittest.TestCase):
    def test_text(self):
        text = render(sample())
        self.assertIn("FEDERATED LEARNING REWARD REPORT", text)
        self.assertIn("participant/a", text)
        self.assertIn("1.50", text)

    def test_json_exact(self):
        data = json.loads(render(sample(), "json"))
        self.assertEqual(
            data["result"]["participants"][1]["signed_value"],
            {"numerator": 1, "denominator": 7},
        )
        self.assertIs(type(data["result"]["participants"][0]["total_units"]), int)

    def test_markdown(self):
        self.assertTrue(render(sample(), "markdown").startswith("# FEDERATED"))

    def test_participant_csv(self):
        rows = list(csv.DictReader(io.StringIO(render(sample(), "csv"))))
        self.assertEqual(
            [r["participant_id"] for r in rows], ["participant/a", "participant/b"]
        )
        self.assertEqual(rows[0]["total_units"], "150")

    def test_round_csv(self):
        rows = list(
            csv.DictReader(io.StringIO(render(sample(), "csv", table="rounds")))
        )
        self.assertEqual(rows[0]["round_id"], "1")
        self.assertEqual(rows[0]["budget_units"], "300")

    def test_empty_csv_unavailable(self):
        rows = list(
            csv.DictReader(io.StringIO(render(make_report("empty", None), "csv")))
        )
        self.assertIn("unavailable", rows[0]["availability"])

    def test_none_not_zero(self):
        self.assertIn("unavailable", render(sample()))
        self.assertIsNone(json.loads(render(sample(), "json"))["result"]["undefined"])

    def test_repeated_semantic_hash(self):
        self.assertEqual(sample().content_sha256, sample().content_sha256)
        for fmt in ("json", "text", "markdown", "csv"):
            self.assertIn(sample().content_sha256, render(sample(), fmt))

    def test_detached_json(self):
        report = sample()
        original = report.content_sha256
        data = report.to_dict()
        data["result"]["participants"].clear()
        self.assertEqual(report.content_sha256, original)

    def test_immutable(self):
        with self.assertRaises(FrozenInstanceError):
            sample().body_json = "changed"

    def test_floats_rejected(self):
        with self.assertRaises(RewardValidationError):
            make_report("float", 0.1)

    def test_nonpayable_cannot_change(self):
        data = sample().to_dict()
        data.pop("result_content_sha256")
        data["nonpayable"] = False
        with self.assertRaises(RewardValidationError):
            ResearchReport(canonical(data))

    def test_decimal_context_money_exact(self):
        with localcontext() as context:
            context.prec = 2
            self.assertIn("1.50", render(sample()))

    def test_csv_formula_injection(self):
        for value in (
            "=cmd()",
            "+formula",
            "-formula",
            "@formula",
            "\t=cmd()",
            "  =cmd()",
            "\n@formula",
        ):
            with self.subTest(value=value):
                row = next(csv.DictReader(io.StringIO(render(sample((value,)), "csv"))))
                self.assertTrue(row["participant_id"].startswith("'"))

    def test_csv_quotes_newlines(self):
        value = 'comma,"quote"\nnew'
        row = next(csv.DictReader(io.StringIO(render(sample((value,)), "csv"))))
        self.assertEqual(row["participant_id"], value)

    def test_markdown_untrusted_labels(self):
        text = render(sample(("<script>|[click](url)`*",)), "markdown")
        self.assertNotIn("<script>", text)
        self.assertIn("&lt;script&gt;", text)
        self.assertIn("\\|", text)

    def test_no_overall_fairness_score(self):
        self.assertNotIn("fairness_score", sample().body_json)
        self.assertIn("Neither alone proves fairness", render(sample()))

    def test_known_sybil_finding(self):
        result = run_scenarios("sybil")
        self.assertEqual(result.economic[0].effects[-1].absolute_gain_units, 746)
        text = render(make_report("manipulation", result), "markdown")
        self.assertIn("746", text)
        self.assertIn("Synthetic", text)

    def test_tiny_discontinuity_preserved(self):
        result = run_scenarios("tiny-positive")
        effect = result.economic[-1].effects[-1]
        self.assertEqual(
            (effect.baseline.allocated_units, effect.modified.allocated_units),
            (2000, 10000),
        )

    def test_rounding_unavailable_preserved(self):
        result = run_scenarios("rounding")
        self.assertIsNone(result.sensitivity[0].theoretical_alignment.spearman)
        self.assertEqual(result.sensitivity[0].realized_alignment.spearman, "1")

    def test_validation_caveat(self):
        text = render(make_report("manipulation", run_scenarios("validation")))
        self.assertIn("not a trained FL model", text)

    def test_safe_export(self):
        with tempfile.TemporaryDirectory() as folder:
            path = export_report(sample(), Path(folder) / "report.json")
            self.assertEqual(
                json.loads(path.read_text())["result_content_sha256"],
                sample().content_sha256,
            )

    def test_existing_refused(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "report.json"
            path.write_text("original")
            with self.assertRaises(UnsafeExport):
                export_report(sample(), path)
            self.assertEqual(path.read_text(), "original")

    def test_traversal_refused(self):
        with self.assertRaises(UnsafeExport):
            export_report(sample(), Path("reports/../other.json"))

    def test_protected_parent_refused(self):
        with tempfile.TemporaryDirectory() as folder:
            with self.assertRaises(UnsafeExport):
                export_report(
                    sample(),
                    Path(folder) / "report.json",
                    protected_paths=(Path(folder),),
                )

    def test_database_extension_refused(self):
        with tempfile.TemporaryDirectory() as folder:
            for extension in ("sqlite3", "db", "joblib", "model"):
                with self.assertRaises(UnsafeExport):
                    export_report(sample(), Path(folder) / ("report." + extension))

    def test_windows_alternate_stream_refused(self):
        with self.assertRaises(UnsafeExport):
            export_report(sample(), "report:alternate.json")

    def test_unc_export_refused_without_access(self):
        from unittest.mock import patch

        with patch.object(
            Path, "exists", side_effect=AssertionError("no remote lookup")
        ):
            with self.assertRaises(UnsafeExport):
                export_report(sample(), "//remote/share/report.json")

    def test_extension_must_match(self):
        with tempfile.TemporaryDirectory() as folder:
            with self.assertRaises(UnsafeExport):
                export_report(sample(), Path(folder) / "report.md", format="json")

    def test_missing_parent_refused(self):
        with tempfile.TemporaryDirectory() as folder:
            with self.assertRaises(UnsafeExport):
                export_report(sample(), Path(folder) / "missing/report.json")

    def test_failed_install_cleans_temporary(self):
        from unittest.mock import patch

        with tempfile.TemporaryDirectory() as folder:
            with patch(
                "src.rewards.reporting.os.link",
                side_effect=OSError("synthetic failure"),
            ):
                with self.assertRaises(OSError):
                    export_report(sample(), Path(folder) / "report.json")
            self.assertEqual(list(Path(folder).iterdir()), [])

    def test_concurrent_output_not_overwritten(self):
        from unittest.mock import patch

        with tempfile.TemporaryDirectory() as folder:
            target = Path(folder) / "report.json"

            def raced(source, destination):
                Path(destination).write_text("concurrent writer")
                raise FileExistsError("already exists")

            with patch("src.rewards.reporting.os.link", side_effect=raced):
                with self.assertRaises(UnsafeExport):
                    export_report(sample(), target)
            self.assertEqual(target.read_text(), "concurrent writer")
            self.assertEqual([p.name for p in Path(folder).iterdir()], ["report.json"])

    def test_round_csv_unavailable_metric_explicit(self):
        row = next(csv.DictReader(io.StringIO(render(sample(), "csv", table="rounds"))))
        self.assertIn("unavailable", row["reward_gini_availability"])
        self.assertEqual(row["normalized_reward_gini"], "unavailable")

    def test_terminal_control_characters_escaped(self):
        value = render(sample(("id\x1b[31m\x07",)))
        self.assertNotIn("\x1b", value)
        self.assertIn("\\u001b", value)

    def test_symlink_escape_refused(self):
        with tempfile.TemporaryDirectory() as folder:
            base = Path(folder)
            target = base / "target"
            target.mkdir()
            link = base / "link"
            try:
                link.symlink_to(target, target_is_directory=True)
            except OSError as exc:
                import os
                import subprocess

                if os.name != "nt":
                    self.skipTest("symlink creation unavailable: " + str(exc))
                result = subprocess.run(
                    ["cmd", "/c", "mklink", "/J", str(link), str(target)],
                    capture_output=True,
                    text=True,
                )
                self.assertEqual(result.returncode, 0, result.stderr)
            with self.assertRaises(UnsafeExport):
                export_report(sample(), link / "report.json")

    def test_strict_json_duplicate_keys(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "duplicate.json"
            path.write_text('{"x":1,"x":2}')
            with self.assertRaises(RewardValidationError):
                strict_json(path)

    def test_stable_row_order(self):
        self.assertEqual(
            [r["participant_id"] for r in tabular_rows(sample(("z", "a")))], ["a", "z"]
        )

    def test_unsupported_format(self):
        with self.assertRaises(RewardValidationError):
            render(sample(), "pdf")

    def test_numeric_round_order(self):
        report = make_report(
            "rounds",
            dict(rounds=tuple(dict(round_id=n, budget_units=100) for n in (10, 2, 1))),
        )
        self.assertEqual(
            [r["round_id"] for r in tabular_rows(report, "rounds")], [1, 2, 10]
        )

    def test_fraction_not_float(self):
        self.assertEqual(exact_document(F(1, 3)), {"numerator": 1, "denominator": 3})


def count_case(n):
    def test(self):
        report = sample(tuple(f"client/name-{i}" for i in range(n)))
        self.assertEqual(report.to_dict()["registered_participant_count"], n)
        self.assertEqual(len(tabular_rows(report)), n)

    return test


for n in (1, 2, 3, 4, 5, 10):
    setattr(ReportingTests, f"test_participant_count_{n}", count_case(n))
