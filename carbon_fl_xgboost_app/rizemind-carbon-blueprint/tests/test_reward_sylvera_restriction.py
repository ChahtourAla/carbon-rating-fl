"""Preparation-only restriction tests: no training, attribution or live approvals."""

import copy
import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from scripts import sylvera_restriction_v1 as restriction
from src.rewards.evidence import json_bytes
from src.rewards.schema import RewardValidationError


def rows():
    return [
        dict(
            project_group_id=f"p{i}",
            split="train",
            agency_name="sylvera",
            y_encoded=str(i % 3),
            has_human_rating="1" if i % 2 else "0",
            has_cadt_predicted="0" if i % 2 else "1",
            label_source_type="human" if i % 2 else "pseudo",
            sample_weight="0.75",
            feature=str(i),
        )
        for i in range(120)
    ]


class NestedRestrictionTests(unittest.TestCase):
    def test_nested_exact_project_counts(self):
        result = restriction.nested_groups(rows(), 42)
        self.assertEqual(len(result["moderate"]), 60)
        self.assertEqual(len(result["strong"]), 30)
        self.assertLess(result["strong"], result["moderate"])

    def test_repeatable_and_input_order_independent(self):
        self.assertEqual(
            restriction.nested_groups(rows(), 42),
            restriction.nested_groups(rows()[::-1], 42),
        )

    def test_seeds_change_membership(self):
        self.assertNotEqual(
            restriction.nested_groups(rows(), 42),
            restriction.nested_groups(rows(), 123),
        )

    def test_repeated_project_never_split(self):
        data = rows() + copy.deepcopy(rows())
        selected = restriction.nested_groups(data, 42)["strong"]
        kept = [r for r in data if r["project_group_id"] in selected]
        self.assertEqual(len(kept), 60)
        self.assertEqual(len(selected), 30)

    def test_mixed_project_rejected(self):
        data = rows()
        data[1]["project_group_id"] = data[0]["project_group_id"]
        with self.assertRaisesRegex(RewardValidationError, "mixed class/source"):
            restriction.nested_groups(data, 42)

    def test_nontraining_rejected(self):
        data = rows()
        data[0]["split"] = "validation"
        with self.assertRaises(RewardValidationError):
            restriction.nested_groups(data, 42)

    def test_invalid_weights_rejected(self):
        for value in ("NaN", "Infinity", "0", "-1"):
            with self.subTest(value=value):
                data = rows()
                data[0]["sample_weight"] = value
                with self.assertRaises(RewardValidationError):
                    restriction.nested_groups(data, 42)

    def test_wrong_agency_rejected(self):
        data = rows()
        data[0]["agency_name"] = "calyx"
        with self.assertRaises(RewardValidationError):
            restriction.nested_groups(data, 42)

    def test_unavailable_seed_rejected(self):
        for seed in (2026, True, 43):
            with self.assertRaises(RewardValidationError):
                restriction.nested_groups(rows(), seed)

    def test_small_missing_stratum_rejected(self):
        with self.assertRaises(RewardValidationError):
            restriction.nested_groups(rows()[:6], 42)

    def test_original_rows_and_weights_unchanged(self):
        data = rows()
        before = copy.deepcopy(data)
        restriction.nested_groups(data, 42)
        self.assertEqual(data, before)
        self.assertEqual(restriction.summary(data)["sample_weight_sum"], "90.00")

    def test_csv_roundtrip_preserves_values(self):
        data = rows()
        _, decoded = restriction.decode(restriction.encode(list(data[0]), data))
        self.assertEqual(data, decoded)

    def test_paired_mean_sample_sd(self):
        a = {seed: 1 for seed in restriction.SEEDS}
        b = {seed: value for seed, value in zip(restriction.SEEDS, (1, 2, 3, 4))}
        result = restriction.paired_summary(a, b)
        self.assertEqual(result["seed_count"], 4)
        self.assertEqual(result["mean_change"], 1.5)
        self.assertAlmostEqual(result["sample_sd_change"], (5 / 3) ** 0.5)

    def test_incomplete_pairs_rejected(self):
        with self.assertRaises(RewardValidationError):
            restriction.paired_summary({42: 1}, {42: 2})

    def test_no_execution_cli(self):
        with patch("sys.argv", ["restriction", "--execute-approved-baseline"]):
            with self.assertRaises(SystemExit):
                restriction.main()


class InputTransformationTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.source = Path(self.temp.name)
        data = rows()
        clients = [
            dict(
                partition_id=str(i),
                agency=name,
                sample_count="120",
                human_count="60",
                cadt_count="60",
                tier_1_count="40",
                tier_2_count="40",
                tier_3_count="40",
            )
            for i, name in enumerate(("calyx", "bezero", "sylvera"))
        ]
        files = {
            restriction.TRAIN: restriction.encode(list(data[0]), data),
            "client_manifest.csv": restriction.encode(list(clients[0]), clients),
            "execution.json": json_bytes(
                dict(overwrite_allowed=False, final_test_access_during_selection=False)
            ),
            "shared_human_validation.csv": b"immutable validation",
            "preprocessor.joblib": b"immutable preprocessing",
        }
        for name, raw in files.items():
            file = self.source / name
            file.parent.mkdir(parents=True, exist_ok=True)
            file.write_bytes(raw)
        self.manifest = dict(
            seed=42,
            experiment_version="V7_100_ROUND_EXPERIMENT_V1",
            stopping=restriction.STOPPING,
            final_test_features_included=False,
            resolved_run_config={"comparison-cycles": 100},
            files={name: restriction.wf.digest(raw) for name, raw in files.items()},
        )
        (self.source / "manifest.json").write_bytes(json_bytes(self.manifest))

    def transformed(self, manifest=None):
        return restriction.restricted_files(
            self.source, manifest or self.manifest, 42, "moderate", self.source / "new"
        )

    def test_only_declared_files_change(self):
        files, manifest, selection = self.transformed()
        for name in ("shared_human_validation.csv", "preprocessor.joblib"):
            self.assertEqual(files[name], (self.source / name).read_bytes())
        self.assertEqual(
            manifest["resolved_run_config"], self.manifest["resolved_run_config"]
        )
        self.assertEqual(selection["restricted"]["rows"], 60)

    def test_updated_manifest_counts(self):
        files, _, _ = self.transformed()
        _, clients = restriction.decode(files["client_manifest.csv"])
        self.assertEqual(clients[2]["sample_count"], "60")
        self.assertEqual(clients[0]["sample_count"], "120")

    def test_source_tampering_rejected(self):
        (self.source / "preprocessor.joblib").write_bytes(b"changed")
        with self.assertRaisesRegex(RewardValidationError, "parent input changed"):
            self.transformed()

    def test_source_traversal_rejected(self):
        manifest = copy.deepcopy(self.manifest)
        manifest["files"]["../outside"] = "a" * 64
        with self.assertRaisesRegex(RewardValidationError, "unsafe input path"):
            self.transformed(manifest)

    def test_wrong_maximum_rejected(self):
        manifest = copy.deepcopy(self.manifest)
        manifest["resolved_run_config"]["comparison-cycles"] = 60
        with self.assertRaises(RewardValidationError):
            self.transformed(manifest)

    def test_wrong_seed_rejected(self):
        manifest = copy.deepcopy(self.manifest)
        manifest["seed"] = 123
        with self.assertRaises(RewardValidationError):
            self.transformed(manifest)

    def test_final_test_flag_rejected(self):
        manifest = copy.deepcopy(self.manifest)
        manifest["final_test_features_included"] = True
        with self.assertRaises(RewardValidationError):
            self.transformed(manifest)

    def prepared_fixture(self):
        parent = dict(
            source_provenance=restriction.runtime_provenance(),
            seed=42,
            bundle_root=str(self.source),
            manifest_sha256=restriction.wf.digest(
                (self.source / "manifest.json").read_bytes()
            ),
            registry_reference={"path": "synthetic_registry", "sha256": "a" * 64},
        )
        parent_path = self.source / "parent.json"
        parent_path.write_bytes(json_bytes(parent))
        output = self.source.parent / (self.source.name + "_prepared")
        self.addCleanup(lambda: __import__("shutil").rmtree(output, ignore_errors=True))

        def fake_prepare(**kwargs):
            config = dict(
                identity=restriction.document(kwargs["identity"]),
                manifest_sha256=kwargs["manifest_sha256"],
                registry_reference=kwargs["registry_reference"],
                bundle_root=str(kwargs["bundle_root"].resolve()),
                attempt_directory=str(kwargs["output"].resolve()),
            )
            kwargs["destination"].write_bytes(json_bytes(config))
            return restriction.wf.reference(kwargs["destination"])

        bundle = SimpleNamespace(validation=lambda: None, client=lambda partition: None)
        self.enterContext(
            patch.object(restriction, "_load_bundle", return_value=bundle)
        )
        self.enterContext(
            patch.object(restriction.baseline, "prepare", side_effect=fake_prepare)
        )
        self.enterContext(
            patch.object(restriction.baseline, "preflight", return_value=None)
        )
        refs = restriction.prepare(
            parent_plan=parent_path,
            parent_sha256=restriction.wf.digest(parent_path.read_bytes()),
            output=output,
        )
        return refs, parent_path, output

    def verify_modified_plan(self, ref, update):
        path = Path(ref["path"])
        plan = json.loads(path.read_bytes())
        update(plan)
        path.write_bytes(json_bytes(plan))
        return restriction.verify(path, restriction.wf.digest(path.read_bytes()))

    def test_synthetic_plan_preparation_and_verification(self):
        refs, _, output = self.prepared_fixture()
        self.assertEqual(len(refs), 2)
        for ref in refs:
            result = restriction.verify(ref["path"], ref["sha256"])
            self.assertEqual(result["status"], "prepared_execution_disabled")
        self.assertFalse((output / "moderate/future_runs/baseline").exists())

    def test_existing_destination_rejected(self):
        _, parent, output = self.prepared_fixture()
        with self.assertRaises(RewardValidationError):
            restriction.prepare(
                parent_plan=parent,
                parent_sha256=restriction.wf.digest(parent.read_bytes()),
                output=output,
            )

    def test_missing_capture_gate_rejected(self):
        refs, _, _ = self.prepared_fixture()
        with self.assertRaises(RewardValidationError):
            self.verify_modified_plan(
                refs[0], lambda p: p.update(capture_prerequisites=[])
            )

    def test_wrong_condition_identity_rejected(self):
        refs, _, _ = self.prepared_fixture()
        with self.assertRaises(RewardValidationError):
            self.verify_modified_plan(
                refs[0], lambda p: p["identities"]["capture"].update(seed=123)
            )

    def test_mutated_subset_rejected(self):
        refs, _, _ = self.prepared_fixture()
        path = Path(refs[0]["path"]).parent / "inputs" / restriction.TRAIN
        path.write_bytes(path.read_bytes() + b"changed")
        with self.assertRaises(RewardValidationError):
            restriction.verify(refs[0]["path"], refs[0]["sha256"])

    def test_live_execution_flag_rejected(self):
        refs, _, _ = self.prepared_fixture()
        with self.assertRaises(RewardValidationError):
            self.verify_modified_plan(
                refs[0], lambda p: p.update(execution_enabled=True)
            )

    def test_invalid_prepared_budget_rejected(self):
        refs, _, _ = self.prepared_fixture()

        def change(plan):
            path = Path(plan["prospective_inputs_reference"]["path"])
            budget = json.loads(path.read_bytes())
            budget["rate_units"] = 10001
            path.write_bytes(json_bytes(budget))
            plan["prospective_inputs_reference"] = restriction.wf.reference(path)

        with self.assertRaises(RewardValidationError):
            self.verify_modified_plan(refs[0], change)
