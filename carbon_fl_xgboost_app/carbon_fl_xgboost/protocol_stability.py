"""Generate an evidence-backed protocol-stability report."""
from __future__ import annotations

import hashlib
import json
import xml.etree.ElementTree as ET
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import pandas as pd


class ProtocolStabilityError(ValueError):
    pass


def _json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _verify_manifest(repo: Path, manifest: dict[str, Any]) -> tuple[bool, list[str]]:
    failures = []
    for artifact in manifest.get("artifacts", manifest.get("files", [])):
        relative = artifact.get("path", artifact.get("relative_path"))
        expected = artifact.get("sha256")
        path = repo / relative if relative else None
        if path is None or not path.is_file():
            failures.append(f"missing:{relative}")
        elif expected and _sha256(path) != expected:
            failures.append(f"hash_mismatch:{relative}")
    return not failures, failures


def _junit_summary(path: Path, console_counts: dict[str, int]) -> dict[str, Any]:
    root = ET.parse(path).getroot()
    suites = [root] if root.tag == "testsuite" else list(root.findall("testsuite"))
    result = {key: sum(int(float(s.get(key, "0"))) for s in suites)
              for key in ("tests", "failures", "errors", "skipped")}
    result["xml_cases"] = result.pop("tests")
    result["tests"] = int(console_counts["tests"])
    result["subtests"] = int(console_counts["subtests"])
    if result["xml_cases"] != result["tests"] + result["subtests"]:
        raise ProtocolStabilityError("JUnit case count disagrees with recorded pytest test/subtest counts")
    result["passed"] = result["tests"] - result["failures"] - result["errors"] - result["skipped"]
    result["sha256"] = _sha256(path)
    result["path"] = path.as_posix()
    return result


def _split_hashes(registry_path: Path, seeds: list[int]) -> dict[str, str]:
    registry = pd.read_csv(registry_path, low_memory=False)
    hashes = {}
    for seed in seeds:
        selected = registry.loc[pd.to_numeric(registry["split_seed"]).eq(seed)].copy()
        selected = selected.sort_values("project_group_id", kind="stable").reset_index(drop=True)
        payload = selected.to_csv(index=False, lineterminator="\n").encode("utf-8")
        hashes[str(seed)] = hashlib.sha256(payload).hexdigest()
    return hashes


def build_stability_report(repo: Path, config_path: Path) -> dict[str, Any]:
    config = _json(config_path)
    seeds = [int(seed) for seed in config["seeds"]]
    resolve = lambda key: repo / config[key]
    manifest = _json(resolve("approved_dataset_manifest"))
    raw_manifest = _json(resolve("raw_input_manifest"))
    snapshot = _json(resolve("dataset_snapshot"))
    dataset_summary = _json(resolve("dataset_summary"))
    feature_schema = _json(resolve("feature_schema"))
    preprocessing_config = _json(resolve("preprocessing_config"))
    split_config = _json(resolve("split_config"))
    split_audit = _json(resolve("split_audit_index"))
    protocol = _json(resolve("protocol"))
    evaluation = _json(resolve("evaluation"))
    iid = _json(resolve("iid_rules"))
    dirichlet = _json(resolve("dirichlet_rules"))
    final_test = _json(resolve("final_test_policy"))
    smoke = _json(resolve("smoke_summary"))
    tests = _junit_summary(
        resolve("scientific_test_junit"), config["scientific_test_console_counts"]
    )

    approved_manifest_ok, approved_manifest_failures = _verify_manifest(repo, manifest)
    raw_manifest_ok, raw_manifest_failures = _verify_manifest(repo, raw_manifest)
    dataset_file = next(item for item in manifest["artifacts"]
                        if item["path"].endswith("human_projects_model_ready.csv"))

    preprocessing: dict[str, Any] = {}
    leakage_pass = True
    isolation_pass = True
    for seed in seeds:
        root = resolve("preprocessing_root") / f"seed_{seed}"
        metadata = _json(root / "preprocessor_metadata.json")
        leakage = _json(root / "leakage_audit.json")
        transform = _json(root / "transformation_audit.json")
        predictive_keys = [
            "configured_feature_findings", "raw_predictive_findings",
            "preprocessor_input_findings", "encoded_feature_findings",
        ]
        seed_leakage = leakage.get("status") == "pass" and not any(leakage.get(key) for key in predictive_keys)
        seed_isolation = (
            transform.get("fit_split") == "train"
            and transform.get("fit_called_on_validation") is False
            and transform.get("fit_called_on_test") is False
            and transform.get("fit_called_on_cadt") is False
            and transform.get("fitted_state_unchanged_after_evaluation_transforms") is True
        )
        leakage_pass &= seed_leakage
        isolation_pass &= seed_isolation
        preprocessing[str(seed)] = {
            "artifact_sha256": metadata["artifact_sha256"],
            "bundle_hash_manifest_sha256": _sha256(root / "artifact_hashes.json"),
            "leakage_pass": seed_leakage,
            "isolation_pass": seed_isolation,
            "output_feature_count": transform["output_feature_count"],
        }

    split_seed_status = {str(row["seed"]): row for row in split_audit["seeds"]}
    splits_pass = (
        split_audit.get("status") == "pass"
        and set(split_seed_status) == {str(seed) for seed in seeds}
        and all(split_seed_status[str(seed)].get("status") == "pass"
                and split_seed_status[str(seed)].get("failed_checks") == 0 for seed in seeds)
    )
    split_hashes = _split_hashes(resolve("split_registry"), seeds)

    agency_hashes = {}
    for seed in seeds:
        path = resolve("agency_partition_root") / f"seed_{seed}" / "output_hashes.json"
        agency_hashes[str(seed)] = {
            "hash_manifest_sha256": _sha256(path),
            "outputs": _json(path)["outputs"],
        }

    expected_runs = set(config["expected_smoke_runs"])
    smoke_root = resolve("smoke_summary").parent
    smoke_runs_ok = set(smoke.get("runs", [])) == expected_runs
    for name in expected_runs:
        result_path = smoke_root / name / "result.json"
        smoke_runs_ok &= result_path.is_file()
        if result_path.is_file():
            result = _json(result_path)
            smoke_runs_ok &= result.get("status") == "completed" and result.get("final_test_loaded") is False
    smoke_pass = (
        smoke_runs_ok
        and smoke.get("final_test_loaded") is False
        and smoke.get("evaluation_split") == "human_validation_only"
        and smoke.get("comparable_total_local_boosting_steps") is True
    )

    protocol_alignment = {
        "dataset_v2": protocol.get("dataset", {}).get("human_only_dataset_version") == manifest["dataset_version"],
        "split_v2": protocol.get("splits", {}).get("configuration_reference") == config["split_config"],
        "conflict_policy_approved": protocol.get("duplicate_resolution", {}).get("multi_rating_resolution", {}).get("primary_policy") == snapshot["primary_conflict_resolution_policy"],
        "preprocessing_v2": protocol.get("preprocessing", {}).get("implementation_status", "").startswith("implemented_preprocessing_v2"),
        "protocol_declares_stable": str(protocol.get("status", "")).lower() == "stable",
    }
    decisions_approved = (
        snapshot.get("selection_status") == "approved"
        and dataset_summary.get("selection_status") == "approved"
        and all(protocol_alignment.values())
    )
    scientific_tests_pass = (
        tests["failures"] == tests["errors"] == 0
        and tests["passed"] >= 319
        and tests["xml_cases"] == tests["tests"] + tests["subtests"]
    )
    gates = {
        "required_scientific_decisions_approved": decisions_approved,
        "all_manifests_verify": approved_manifest_ok and raw_manifest_ok,
        "all_five_splits_pass_integrity": splits_pass,
        "all_leakage_checks_pass": leakage_pass,
        "preprocessing_isolation_passes": isolation_pass,
        "validation_smoke_passes_without_final_test": smoke_pass,
        "scientifically_critical_tests_pass": scientific_tests_pass,
    }
    unresolved = []
    if not decisions_approved:
        unresolved.append({
            "severity": "blocking",
            "risk": "The authoritative experimental protocol is stale relative to approved v2 artifacts.",
            "details": {key: value for key, value in protocol_alignment.items() if not value},
            "required_action": "Create and approve a new protocol version referencing the approved v2 dataset, majority-vote policy, v2 splits, and preprocessing_v2.",
        })
    unresolved.extend([
        {
            "severity": "non_scientific_environment",
            "risk": "The separate RizeMind blueprint tests cannot be collected in the Python 3.10 research environment.",
            "required_action": "Run the blueprint suite under Python >=3.12 with rizemind, eth-account, and python-dotenv installed.",
        },
        {
            "severity": "documented_dataset_limitation",
            "risk": f"{dataset_summary['unresolved_projects']} conflicting-rating projects are excluded from model-ready data under the approved policy.",
            "required_action": "Retain the exclusion count in reporting and include planned conflict-policy sensitivity analyses.",
        },
    ])
    return {
        "report_schema_version": "1.0",
        "report_version": config["report_version"],
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "protocol_status": "STABLE" if all(gates.values()) else "NOT_STABLE",
        "stability_gates": gates,
        "approved_dataset": {
            "version": manifest["dataset_version"],
            "model_ready_sha256": dataset_file["sha256"],
            "manifest_version": manifest["manifest_version"],
            "manifest_sha256": _sha256(resolve("approved_dataset_manifest")),
        },
        "label_mapping_version": manifest["label_mapping_version"],
        "project_matching_version": manifest["matching_policy_version"],
        "conflict_resolution": {
            "version": manifest["conflict_resolution_policy_version"],
            "primary_policy": snapshot["primary_conflict_resolution_policy"],
            "tie_policy": snapshot["tie_policy"],
            "unresolved_behavior": snapshot["unresolved_primary_policy_behavior"],
        },
        "feature_schema_version": feature_schema.get("schema_id", "feature_schema_v1"),
        "preprocessing": {"version": preprocessing_config["preprocessing_version"], "per_seed": preprocessing},
        "splits": {"version": split_config["split_version"], "per_seed_sha256": split_hashes, "audit": split_seed_status},
        "agency_partitions": {"version": "real_agency_human_only_partitions_v2", "per_seed": agency_hashes},
        "protocol": {"version": protocol["protocol_id"], "declared_status": protocol["status"], "alignment": protocol_alignment},
        "seeds": seeds,
        "evaluation_metrics": evaluation.get("metrics", protocol["evaluation"]["metrics"]),
        "client_count": iid["client_count"],
        "partition_rules": {"iid": iid, "dirichlet": dirichlet},
        "final_test_access_policy": final_test,
        "test_suite": {
            "scientific": tests,
            "blueprint": {"status": "collection_blocked", "collection_errors": 6, "scientifically_critical": False},
        },
        "validation_only_smoke_test": {"status": "pass" if smoke_pass else "fail", "summary": smoke},
        "manifest_verification": {
            "approved_dataset": {"passed": approved_manifest_ok, "failures": approved_manifest_failures},
            "raw_inputs": {"passed": raw_manifest_ok, "failures": raw_manifest_failures},
        },
        "unresolved_risks": unresolved,
    }


def render_markdown(report: dict[str, Any]) -> str:
    lines = [
        "# Protocol Stability Report", "",
        f"**Status: {report['protocol_status']}**", "",
        f"Generated: `{report['generated_at_utc']}`", "",
        "## Stability gates", "", "| Gate | Result |", "|---|---|",
    ]
    lines.extend(f"| {name.replace('_', ' ').title()} | {'PASS' if value else 'FAIL'} |"
                 for name, value in report["stability_gates"].items())
    dataset = report["approved_dataset"]
    lines += ["", "## Approved protocol inputs", "",
              f"- Dataset: `{dataset['version']}` (`{dataset['model_ready_sha256']}`)",
              f"- Label mapping: `{report['label_mapping_version']}`",
              f"- Project matching: `{report['project_matching_version']}`",
              f"- Conflict policy: `{report['conflict_resolution']['primary_policy']}`",
              f"- Feature schema: `{report['feature_schema_version']}`",
              f"- Preprocessing: `{report['preprocessing']['version']}`",
              f"- Splits: `{report['splits']['version']}`",
              f"- Protocol: `{report['protocol']['version']}` (declared `{report['protocol']['declared_status']}`)",
              f"- Seeds: `{', '.join(map(str, report['seeds']))}`",
              f"- Client count: `{report['client_count']}`", "",
              "## Per-seed hashes", "", "| Seed | Preprocessor | Split | Agency hash manifest |", "|---:|---|---|---|"]
    for seed in report["seeds"]:
        key = str(seed)
        lines.append(f"| {seed} | `{report['preprocessing']['per_seed'][key]['artifact_sha256']}` | "
                     f"`{report['splits']['per_seed_sha256'][key]}` | "
                     f"`{report['agency_partitions']['per_seed'][key]['hash_manifest_sha256']}` |")
    tests = report["test_suite"]["scientific"]
    lines += ["", "## Verification", "",
              f"- Scientific tests: {tests['passed']} passed plus {tests['subtests']} subtests, {tests['failures']} failed, {tests['errors']} errors, {tests['skipped']} skipped.",
              f"- Validation-only smoke test: `{report['validation_only_smoke_test']['status']}`; final test loaded: `{report['validation_only_smoke_test']['summary']['final_test_loaded']}`.",
              f"- Approved manifest: `{'PASS' if report['manifest_verification']['approved_dataset']['passed'] else 'FAIL'}`.",
              f"- Raw-input manifest: `{'PASS' if report['manifest_verification']['raw_inputs']['passed'] else 'FAIL'}`.",
              "", "## Unresolved risks", ""]
    for item in report["unresolved_risks"]:
        lines.append(f"- **{item['severity']}** — {item['risk']} {item['required_action']}")
    return "\n".join(lines) + "\n"


def write_stability_report(report: dict[str, Any], output: Path) -> tuple[Path, Path]:
    if output.exists():
        raise FileExistsError(f"Refusing to overwrite protocol stability report: {output}")
    output.mkdir(parents=True, exist_ok=False)
    json_path = output / "protocol_stability_report.json"
    md_path = output / "protocol_stability_report.md"
    json_path.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    md_path.write_text(render_markdown(report), encoding="utf-8")
    return json_path, md_path
