"""Explicit capture-only seed-42 attempt; defaults to read-only preflight.

No baseline retraining, reward calculations, approvals or payment execution.
The execution flag is an operator acknowledgement, not real authentication.
"""

import argparse
import json
import shutil
from pathlib import Path
from unittest.mock import patch

from src.rewards.capture_diagnostics import CaptureDiagnosticsConfig
from src.rewards.evidence import (
    _RoundCapture,
    digest,
    document,
    read_json,
    runtime_provenance,
    validate_round_evidence,
)
from src.rewards.policy import load_policy
from src.rewards.registry import create_registry
from src.rewards.reporting import local_path, strict_json
from src.rewards.runner import _load_bundle, run_offline
from src.rewards.schema import CalculationScope, RunIdentity, require


def preflight(config_file):
    config_file = local_path(config_file).resolve()
    config = strict_json(config_file)
    require(
        set(config)
        == {
            "schema_version",
            "bundle_root",
            "manifest_sha256",
            "baseline_inventory",
            "baseline_inventory_sha256",
            "baseline_root",
            "attempt_directory",
            "experiment_id",
            "run_id",
            "minimum_free_bytes",
            "source_sha256",
            "driver_sha256",
        },
        "unexpected guarded configuration",
    )
    require(
        config["schema_version"] == "guarded_seed42_capture_v1",
        "unsupported guarded configuration",
    )

    def path(key):
        raw = config_file.parent / local_path(config[key])
        require(
            not any(p.is_symlink() or p.is_junction() for p in (raw, *raw.parents)),
            "guarded configuration paths cannot contain links",
        )
        return raw.resolve()

    bundle_root, baseline_root, attempt = (
        path("bundle_root"),
        path("baseline_root"),
        path("attempt_directory"),
    )
    require(
        not attempt.exists() and attempt.parent.is_dir(),
        "fresh attempt directory required",
    )
    require(
        not any(p.is_symlink() or p.is_junction() for p in (attempt, *attempt.parents)),
        "attempt links refused",
    )
    project = Path(__file__).resolve().parents[1]
    protected = (
        bundle_root,
        baseline_root.parent,
        *(
            project / name
            for name in (
                "artifacts",
                "src",
                "tests",
                "data",
                "reward_configs",
                ".venv",
                ".git",
            )
        ),
    )
    require(
        not any(
            attempt.is_relative_to(p) or p.is_relative_to(attempt) for p in protected
        ),
        "attempt overlaps protected inputs",
    )
    minimum = config["minimum_free_bytes"]
    require(
        type(minimum) is int and minimum > 0,
        "explicit positive disk-space floor required",
    )
    require(
        shutil.disk_usage(attempt.parent).free >= minimum,
        "insufficient available space",
    )
    pinned = path("baseline_inventory")
    require(
        digest(pinned.read_bytes()) == config["baseline_inventory_sha256"],
        "baseline inventory pin mismatch",
    )
    manifest = read_json(pinned.read_bytes())
    for name, expected in manifest["files"].items():
        from src.rewards.evidence import safe_path

        require(
            digest(safe_path(pinned.parent, name).read_bytes()) == expected,
            "preserved baseline evidence changed",
        )
    bundle = _load_bundle(bundle_root, config["manifest_sha256"])
    require(
        bundle.manifest["seed"] == bundle.params["seed"] == 42,
        "only seed 42 is permitted",
    )
    baseline = read_json((baseline_root / "run_result.json").read_bytes())
    require(
        baseline["training_status"] in ("success_full", "success_early_stop"),
        "unsuccessful baseline",
    )
    require(
        baseline["identity"]["seed"] == 42 and baseline["capture_evidence"] is False,
        "wrong baseline",
    )
    require(
        config["run_id"] != baseline["identity"]["run_id"],
        "failed run identity must not be reused",
    )
    identity = RunIdentity(
        config["experiment_id"],
        config["run_id"],
        "adaptive_v1",
        CalculationScope.SIMULATION,
        42,
    )
    old_config = read_json((baseline_root / "configuration.json").read_bytes())
    require(
        all(old_config.get(k) == v for k, v in bundle.config.items()),
        "frozen configuration differs",
    )
    require(old_config["stopping"] == bundle.manifest["stopping"], "stopping differs")
    require(
        old_config["reward_policy"]
        == document(load_policy(project / "reward_configs/adaptive_v1.json")),
        "frozen policy differs",
    )
    require(
        read_json((baseline_root / "input_references.json").read_bytes())[
            "bundle_manifest"
        ]["sha256"]
        == config["manifest_sha256"],
        "baseline bundle differs",
    )
    current = runtime_provenance()
    require(
        current["source_sha256"] == config["source_sha256"],
        "prepared source pins changed",
    )
    require(
        digest(Path(__file__).read_bytes()) == config["driver_sha256"],
        "prepared driver pin changed",
    )
    old = read_json((baseline_root / "provenance.json").read_bytes())
    require(
        current["versions"] == old["versions"] and current["python"] == old["python"],
        "baseline runtime differs",
    )
    # Only the reviewed diagnostics plumbing may differ from the old baseline.
    allowed = {"src/rewards/evidence.py", "src/rewards/runner.py"}
    require(
        all(
            current["source_sha256"].get(name) == sha
            for name, sha in old["source_sha256"].items()
            if name not in allowed
        ),
        "unreviewed source changes relative to baseline",
    )
    require(
        len(baseline["round_model_sha256"]) == baseline["completed_rounds"],
        "incomplete baseline model references",
    )
    return config, identity, bundle_root, baseline_root, attempt, baseline


def execute(config_file, *, approved=False):
    require(approved is True, "explicit new-attempt execution acknowledgement required")
    config, identity, bundle_root, baseline_root, attempt, baseline = preflight(
        config_file
    )
    from scripts.diagnose_reward_commit import probe

    require(
        probe(attempt.parent, "closed_file")["success"], "filesystem preflight failed"
    )
    attempt.mkdir(exist_ok=False)
    # All further diagnostics and source pins stay outside canonical evidence.
    pins = dict(
        configuration=config,
        source_provenance=runtime_provenance(),
        driver_sha256=digest(Path(__file__).read_bytes()),
        nonpayable=True,
    )
    (attempt / "attempt_inputs.json").write_text(
        json.dumps(pins, indent=2, sort_keys=True), encoding="utf-8"
    )
    registry = create_registry(
        "step18_replay_v1",
        participant_identities={
            name: "controller_replay:" + name for name in ("calyx", "bezero", "sylvera")
        },
    )
    original = _RoundCapture.commit
    last_round = None

    def checked_commit(capture, aggregated, validation, predictions, matrix):
        nonlocal last_round
        last_round = capture.round_id
        require(
            runtime_provenance()["source_sha256"] == config["source_sha256"],
            "source changed during capture",
        )
        require(
            digest(Path(__file__).read_bytes()) == config["driver_sha256"],
            "driver changed during capture",
        )
        bundle_manifest = read_json((bundle_root / "manifest.json").read_bytes())
        require(
            digest((bundle_root / "manifest.json").read_bytes())
            == config["manifest_sha256"],
            "bundle manifest changed",
        )
        from src.rewards.evidence import safe_path

        require(
            all(
                digest(safe_path(bundle_root, name).read_bytes()) == sha
                for name, sha in bundle_manifest["files"].items()
            ),
            "bundle content changed during capture",
        )
        require(
            capture.round_id <= len(baseline["round_model_sha256"]),
            "unexpected additional round",
        )
        require(
            digest(aggregated) == baseline["round_model_sha256"][capture.round_id - 1],
            "immediate per-round model parity failure",
        )
        reference = original(capture, aggregated, validation, predictions, matrix)
        validate_round_evidence(
            capture.store.root,
            capture.round_id,
            identity=identity,
            expected_run_manifest_sha256=capture.store.manifest.sha256,
            expected_round_manifest_sha256=reference.sha256,
            validation_matrix=matrix,
        )
        return reference

    try:
        with patch.object(_RoundCapture, "commit", checked_commit):
            result = run_offline(
                bundle_root=bundle_root,
                expected_manifest_sha256=config["manifest_sha256"],
                identity=identity,
                registry=registry,
                output=attempt / "capture_enabled",
                diagnostics=CaptureDiagnosticsConfig(attempt / "handle_diagnostics"),
            )
        require(
            result.completed_rounds == baseline["completed_rounds"]
            and result.best_round == baseline["best_round"],
            "stopping/selection mismatch",
        )
        require(
            result.best_model == (baseline_root / "selected_model.json").read_bytes()
            and result.final_model == (baseline_root / "final_model.json").read_bytes(),
            "checkpoint byte mismatch",
        )
        require(
            list(result.validation_history)
            == read_json((baseline_root / "history.json").read_bytes()),
            "validation history mismatch",
        )
        status = {
            "status": "capture_parity_verified_nonpayable",
            "executed_rounds": result.completed_rounds,
            "selected_round": result.best_round,
            "round_model_sha256": result.round_model_sha256,
            "terminal_reference": document(result.terminal_evidence),
            "reward_pipeline": "not_started",
            "nonpayable": True,
        }
        # Preserve actual new probabilities, so future checks need not guess them.
        (attempt / "round_predictions.json").write_text(
            json.dumps(result.round_predictions), encoding="utf-8"
        )
    except BaseException as exc:
        status = {
            "status": "failed_guarded_capture",
            "exception_type": type(exc).__name__,
            "winerror": getattr(exc, "winerror", None),
            "nonpayable": True,
            "last_observed_round": last_round,
        }
        (attempt / "guard_status.json").write_text(
            json.dumps(status, indent=2), encoding="utf-8"
        )
        raise
    (attempt / "guard_status.json").write_text(
        json.dumps(status, indent=2), encoding="utf-8"
    )
    return status


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--execute-approved-capture", action="store_true")
    args = parser.parse_args()
    if args.execute_approved_capture:
        print(json.dumps(execute(args.config, approved=True), indent=2))
    else:
        config, *_ = preflight(args.config)
        print(
            json.dumps(
                {"status": "preflight_only_no_training", "run_id": config["run_id"]}
            )
        )


if __name__ == "__main__":
    main()
