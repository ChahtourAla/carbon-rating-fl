"""Synthetic checks for separate agency interventions; never train real models."""

import copy
import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from scripts import agency_data_restriction_v1 as tool
from scripts import sylvera_restriction_v1 as old
from src.rewards.evidence import json_bytes
from src.rewards.schema import RewardValidationError


def rows(agency, n=600):
    return [
        dict(
            project_group_id=f"p{i}",
            split="train",
            agency_name=agency,
            y_encoded=str(i % 3),
            has_human_rating=str(i % 2),
            has_cadt_predicted=str(1 - i % 2),
            label_source_type=str(i % 2),
            sample_weight="0.75",
            feature=str(i),
        )
        for i in range(n)
    ]


class AgencySamplingTests(unittest.TestCase):
    def test_all_four_nested_project_counts_for_both_agencies(self):
        for agency in tool.AGENCIES:
            for seed in tool.SEEDS:
                with self.subTest(agency=agency, seed=seed):
                    result = tool.nested_groups(rows(agency), seed, agency=agency)
                    self.assertEqual(
                        [len(v) for v in result.values()], [300, 150, 60, 30]
                    )
                    chain = list(result.values())
                    self.assertTrue(all(b < a for a, b in zip(chain, chain[1:])))

    def test_exact_same_sampling_order_as_sylvera_protocol(self):
        expected = old.nested_groups(rows("sylvera"), 42)
        for agency in tool.AGENCIES:
            actual = tool.nested_groups(rows(agency), 42, agency=agency)
            self.assertEqual(actual["moderate"], expected["moderate"])
            self.assertEqual(actual["strong"], expected["strong"])

    def test_repeatable_and_input_order_independent(self):
        data = rows("calyx")
        self.assertEqual(
            tool.nested_groups(data, 123, agency="calyx"),
            tool.nested_groups(data[::-1], 123, agency="calyx"),
        )

    def test_retained_rows_weights_and_project_groups_are_unchanged(self):
        data = rows("bezero") * 2
        before = copy.deepcopy(data)
        selected = tool.nested_groups(data, 777, agency="bezero")["five_percent"]
        kept = [r for r in data if r["project_group_id"] in selected]
        self.assertEqual(len(kept), 60)
        self.assertEqual(data, before)

    def test_wrong_target_and_wrong_agency_rows_rejected(self):
        for agency in ("sylvera", "other", "calyx"):
            with self.assertRaises(RewardValidationError):
                tool.nested_groups(rows("bezero"), 42, agency=agency)

    def test_unavailable_or_invalid_seeds_rejected(self):
        for seed in (2026, True, "42", 43):
            with self.assertRaises(RewardValidationError):
                tool.nested_groups(rows("calyx"), seed, agency="calyx")

    def test_no_implicit_minimum_one_adjustment(self):
        data = rows("calyx")
        data.append(
            {**data[0], "project_group_id": "rare", "label_source_type": "rare"}
        )
        with self.assertRaisesRegex(
            RewardValidationError, "entire class/source stratum"
        ):
            tool.nested_groups(data, 42, agency="calyx")

    def test_valid_condition_can_be_checked_independently(self):
        data = rows("calyx")
        data += [
            {**data[0], "project_group_id": f"rare{i}", "label_source_type": "rare"}
            for i in range(2)
        ]
        result = tool.nested_groups(data, 42, agency="calyx", conditions=("moderate",))
        self.assertEqual(len(result["moderate"]), 301)
        with self.assertRaises(RewardValidationError):
            tool.nested_groups(data, 42, agency="calyx", conditions=("five_percent",))

    def test_duplicate_or_unknown_conditions_rejected(self):
        for conditions in ((), ("moderate", "moderate"), ("wrong",)):
            with self.assertRaises(RewardValidationError):
                tool.nested_groups(
                    rows("calyx"), 42, agency="calyx", conditions=conditions
                )

    def test_nontraining_mixed_projects_and_bad_weights_rejected(self):
        for update in (
            dict(split="validation"),
            dict(sample_weight="NaN"),
            dict(sample_weight="0"),
            dict(project_group_id="p1"),
        ):
            data = rows("bezero")
            data[0].update(update)
            with self.assertRaises(RewardValidationError):
                tool.nested_groups(data, 42, agency="bezero")


class AgencyBundleTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.source = Path(self.temp.name) / "parent"
        self.source.mkdir()
        clients = [
            dict(
                partition_id=str(i),
                agency=a,
                sample_count="600",
                human_count="300",
                cadt_count="300",
                tier_1_count="200",
                tier_2_count="200",
                tier_3_count="200",
            )
            for i, a in enumerate(("calyx", "bezero", "sylvera"))
        ]
        self.files = {
            f"clients/{i}_{a}_train.csv": tool.encode(list(rows(a)[0]), rows(a))
            for i, a in enumerate(("calyx", "bezero", "sylvera"))
        }
        self.files.update(
            {
                "client_manifest.csv": tool.encode(list(clients[0]), clients),
                "execution.json": json_bytes(
                    dict(
                        overwrite_allowed=False,
                        final_test_access_during_selection=False,
                    )
                ),
                "shared_human_validation.csv": b"frozen synthetic validation",
                "preprocessor.joblib": b"frozen synthetic preprocessing",
            }
        )
        for name, raw in self.files.items():
            path = self.source / name
            path.parent.mkdir(exist_ok=True)
            path.write_bytes(raw)
        self.manifest = dict(
            seed=42,
            experiment_version="V7_100_ROUND_EXPERIMENT_V1",
            stopping=tool.STOPPING,
            final_test_features_included=False,
            resolved_run_config={"comparison-cycles": 100},
            files={name: tool.wf.digest(raw) for name, raw in self.files.items()},
        )
        (self.source / "manifest.json").write_bytes(json_bytes(self.manifest))

    def test_only_target_partition_changes_and_counts_follow_target(self):
        for agency, idx in tool.AGENCIES.items():
            with self.subTest(agency=agency):
                files, manifest, selection = tool.restricted_files(
                    self.source,
                    self.manifest,
                    42,
                    "five_percent",
                    self.source.parent / agency,
                    agency=agency,
                )
                target = f"clients/{idx}_{agency}_train.csv"
                for name, raw in self.files.items():
                    if name not in (target, "execution.json", "client_manifest.csv"):
                        self.assertEqual(files[name], raw, name)
                _, clients = tool.decode(files["client_manifest.csv"])
                for i, client in enumerate(clients):
                    self.assertEqual(
                        client["sample_count"], "30" if i == idx else "600"
                    )
                self.assertEqual(
                    manifest["controlled_restriction"]["target_agency"], agency
                )
                self.assertEqual(selection["restricted"]["projects"], 30)
                self.assertEqual(manifest["stopping"], self.manifest["stopping"])

    def test_wrong_source_hash_rejected(self):
        (self.source / "preprocessor.joblib").write_bytes(b"changed")
        with self.assertRaises(RewardValidationError):
            tool.restricted_files(
                self.source,
                self.manifest,
                42,
                "moderate",
                self.source.parent / "new",
                agency="calyx",
            )

    def test_wrong_maximum_and_final_test_inclusion_rejected(self):
        for update in (
            dict(resolved_run_config={"comparison-cycles": 60}),
            dict(final_test_features_included=True),
        ):
            with self.assertRaises(RewardValidationError):
                tool.restricted_files(
                    self.source,
                    self.manifest | update,
                    42,
                    "moderate",
                    self.source.parent / "new",
                    agency="bezero",
                )

    def prepared(self, agency):
        parent = dict(
            source_provenance=tool.runtime_provenance(),
            seed=42,
            bundle_root=str(self.source),
            manifest_sha256=tool.wf.digest(
                (self.source / "manifest.json").read_bytes()
            ),
            registry_reference=dict(path="synthetic_registry", sha256="a" * 64),
        )
        parent_file = self.source / "parent.json"
        parent_file.write_bytes(json_bytes(parent))

        def fake_prepare(**kwargs):
            config = dict(
                identity=tool.document(kwargs["identity"]),
                manifest_sha256=kwargs["manifest_sha256"],
                registry_reference=kwargs["registry_reference"],
                bundle_root=str(kwargs["bundle_root"].resolve()),
                attempt_directory=str(kwargs["output"].resolve()),
            )
            kwargs["destination"].write_bytes(json_bytes(config))
            return tool.wf.reference(kwargs["destination"])

        self.enterContext(
            patch.object(
                tool,
                "_load_bundle",
                return_value=SimpleNamespace(
                    validation=lambda: None, client=lambda p: None
                ),
            )
        )
        self.enterContext(
            patch.object(tool.baseline, "prepare", side_effect=fake_prepare)
        )
        self.enterContext(patch.object(tool.baseline, "preflight", return_value=None))
        return tool.prepare(
            parent_plan=parent_file,
            parent_sha256=tool.wf.digest(parent_file.read_bytes()),
            output=self.source.parent / agency,
            agency=agency,
        )

    def test_preparation_is_disabled_and_same_agency_bound(self):
        for agency in tool.AGENCIES:
            refs = self.prepared(agency)
            self.assertEqual(len(refs), 4)
            for ref in refs:
                plan = json.loads(Path(ref["path"]).read_bytes())
                self.assertEqual(plan["target_agency"], agency)
                self.assertFalse(plan["execution_enabled"])
                self.assertTrue(
                    plan["identities"]["capture"]["run_id"].startswith(agency + "_")
                )
                self.assertFalse(
                    (Path(ref["path"]).parent / "future_runs/baseline").exists()
                )
                self.assertEqual(
                    tool.verify(ref["path"], ref["sha256"])["status"],
                    "prepared_execution_disabled",
                )

    def test_cross_agency_metadata_tampering_rejected(self):
        ref = self.prepared("calyx")[0]
        path = Path(ref["path"])
        plan = json.loads(path.read_bytes())
        plan["target_agency"] = "bezero"
        path.write_bytes(json_bytes(plan))
        with self.assertRaises(RewardValidationError):
            tool.verify(path, tool.wf.digest(path.read_bytes()))

    def test_overwrite_refused(self):
        self.prepared("calyx")
        with self.assertRaises(RewardValidationError):
            self.prepared("calyx")


if __name__ == "__main__":
    unittest.main()
