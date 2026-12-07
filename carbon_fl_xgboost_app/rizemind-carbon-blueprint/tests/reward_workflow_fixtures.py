"""Genuine tiny V7 evidence/baselines; never real research inputs."""

from dataclasses import replace
from pathlib import Path
from unittest.mock import patch

from scripts import matched_baseline_v1 as baseline
from scripts import reward_analysis_v1 as analysis
from scripts import reward_workflow_v1 as wf
from src.rewards.budget import canonical_hash
from src.rewards.evidence import document, json_bytes, runtime_provenance
from src.rewards.runner import run_offline
from tests.test_reward_prospective_budget import authorization_payload
from tests.test_reward_runner import make_bundle, synthetic_context


def save(file, value):
    file.write_bytes(json_bytes(value))
    return wf.reference(file)


def permission(root, config, action):
    value = wf.read_json(config.read_bytes())
    target = root / (action + "_permissions.json")
    save(
        target,
        dict(
            schema_version="research_workflow_permissions_v1",
            permissions=[
                dict(
                    identity=value["identity"],
                    action=action,
                    configuration_sha256=wf.digest(config.read_bytes()),
                    execution_enabled=True,
                )
            ],
        ),
    )
    return patch.object(wf, "PERMISSIONS", target)


def fixture(root, seed=42, *, early=False, prospective=False, execute=True):
    root.mkdir()
    bundle = root / "inputs"
    make_bundle(bundle, rounds=3, early_stop=early)
    manifest = wf.read_json((bundle / "manifest.json").read_bytes())
    manifest["seed"] = manifest["resolved_run_config"]["params"]["seed"] = seed
    save(bundle / "execution.json", dict(seeds=[42, 123, 2026, 777, 1001]))
    manifest["files"]["execution.json"] = wf.digest(
        (bundle / "execution.json").read_bytes()
    )
    manifest["stopping"]["min_delta"] = 1e-12
    pin = save(bundle / "manifest.json", manifest)["sha256"]
    identity, registry = synthetic_context()
    identity = replace(identity, seed=seed, run_id=f"synthetic_capture_{seed}")
    registry_ref = save(root / "registry.json", document(registry))
    base_identity = replace(identity, run_id=f"synthetic_baseline_{seed}")
    baseline_config = root / "baseline_config.json"
    baseline.prepare(
        identity=base_identity,
        bundle_root=bundle,
        manifest_sha256=pin,
        registry_reference=registry_ref,
        output=root / "baseline",
        destination=baseline_config,
    )
    baseline_pin = wf.digest(baseline_config.read_bytes())
    with permission(root, baseline_config, "matched_baseline"):
        baseline.execute(baseline_config, baseline_pin, approved=True)
    auth = root / "budget.json"
    if prospective:
        payload = authorization_payload(identity, bundle, root / "registry.json")
        auth_pin = canonical_hash(payload)
        save(auth, dict(payload=payload, canonical_sha256=auth_pin))
    trained = run_offline(
        bundle_root=bundle,
        expected_manifest_sha256=pin,
        identity=identity,
        registry=registry,
        output=root / "capture",
    )
    capture_inventory = save(
        root / "capture_inventory.json", dict(files=wf.inventory(root / "capture"))
    )
    if not prospective:
        payload = dict(
            schema_version="research_budget_approval_v1",
            source_identity=document(identity),
            policy_version="adaptive_v1",
            calculation_scope="simulation",
            nonpayable=True,
            precision="0.01",
            unit_definition="virtual research units",
            executed_round_ids=list(range(1, trained.completed_rounds + 1)),
            budget_schedule=[
                dict(round_id=r, budget_units=10000)
                for r in range(1, trained.completed_rounds + 1)
            ],
            total_budget_units=trained.completed_rounds * 10000,
            frozen_policy_reference={
                **wf.reference(Path("reward_configs/adaptive_v1.json")),
                "path": "reward_configs/adaptive_v1.json",
            },
            source_run_manifest_reference=wf.reference(
                root / "capture/run_manifest.json"
            ),
        )
        auth_pin = canonical_hash(payload)
        save(auth, dict(payload=payload, canonical_sha256=auth_pin))
    config = dict(
        evidence_kind="verified_synthetic_test_data",
        orchestration_sha256=wf.orchestration_pins(),
        schema_version=analysis.VERSION,
        identity=document(identity),
        nonpayable=True,
        capture_root=str(root / "capture"),
        capture_inventory=capture_inventory,
        bundle_root=str(bundle),
        manifest_sha256=pin,
        registry_reference=registry_ref,
        reward_policy_reference=wf.reference(Path("reward_configs/adaptive_v1.json")),
        run_reference=document(trained.run_manifest),
        terminal_reference=document(trained.terminal_evidence),
        source_sha256=runtime_provenance()["source_sha256"],
        baseline=dict(
            root=str(root / "baseline/capture_disabled"),
            inventory_reference=wf.reference(
                root / "baseline/baseline_inventory_v1.json"
            ),
        ),
        budget=dict(
            kind="prospective" if prospective else "exact",
            reference=dict(path=str(auth), sha256=auth_pin),
        ),
        output=str(root / "results"),
    )
    config_file = root / "analysis.json"
    config_ref = save(config_file, config)
    if execute:
        with (
            permission(root, config_file, "reward_analysis"),
            patch.object(analysis, "required_prospective_pin", return_value=auth_pin),
        ):
            analysis.execute(config_file, config_ref["sha256"], approved=True)
    return dict(
        root=root,
        identity=identity,
        config=config,
        config_file=config_file,
        config_ref=config_ref,
        baseline_config=baseline_config,
        baseline_pin=baseline_pin,
        trained=trained,
        auth_pin=auth_pin,
    )


def descriptor(case):
    root = case["root"]
    results = root / "results"
    inventory = save(root / "result_inventory.json", dict(files=wf.inventory(results)))
    return save(
        root / "descriptor.json",
        dict(
            schema_version="completed_research_result_v1",
            analysis_configuration=case["config_ref"],
            result_root=str(results),
            result_inventory=inventory,
            ledger_reference=wf.reference(results / "rewards.sqlite3"),
            reports={
                name: wf.reference(results / (name + ".json"))
                for name in (
                    "accumulation",
                    "completion",
                    "settlement",
                    "fairness",
                    "comparison",
                )
            },
            evidence_kind="synthetic_fixture",
        ),
    )
