"""Pinned, allowlisted single-attempt V7 capture; preflight is the default.

Historical seed-42/123/2026 wrappers are deliberately not edited. Execution also needs
an enabled local approval entry; this checkpoint leaves real execution disabled.
"""

import argparse
import json
import shutil
from pathlib import Path
from unittest.mock import patch

from src.rewards.capture_diagnostics import CaptureDiagnosticsConfig
from src.rewards.evidence import (
    _registry,
    _RoundCapture,
    digest,
    document,
    read_json,
    runtime_provenance,
    safe_path,
    validate_round_evidence,
)
from src.rewards.policy import load_policy
from src.rewards.prospective import ProspectiveAuthorization, _read, _verify_training
from src.rewards.reporting import local_path
from src.rewards.runner import _load_bundle, run_offline
from src.rewards.schema import (
    ArtifactReference,
    CalculationScope,
    RunIdentity,
    integer,
    require,
)

PROJECT = Path(__file__).resolve().parents[1]
APPROVALS = PROJECT / "reward_configs/guarded_capture_approvals_v4.json"
TRAINING_SOURCES = tuple(
    "src/" + name
    for name in (
        "v7_runtime.py",
        "multiclass_fedxgb_bagging.py",
        "task.py",
        "client.py",
        "v7_bundle.py",
    )
)


def _path(value):
    path = PROJECT / local_path(value)
    require(
        not any(p.is_symlink() or p.is_junction() for p in (path, *path.parents)),
        "guarded path links refused",
    )
    return path.resolve()


def _baseline_bytes(root, inventory_reference):
    inventory = read_json(_read(inventory_reference))
    require(
        inventory["schema_version"] == "guarded_baseline_inventory_v1",
        "baseline inventory version",
    )
    expected = inventory["files"]
    require(type(expected) is dict and bool(expected), "missing baseline inventory")
    for name, sha in expected.items():
        require(
            digest(safe_path(root, name).read_bytes()) == sha,
            "baseline content changed",
        )
    return expected


def verify_baseline(
    root,
    inventory_reference,
    *,
    identity,
    bundle_manifest_sha256,
    configuration,
    stopping,
    provenance,
):
    """Verify actual pinned baseline bytes; never trust an assessment label alone."""
    expected = _baseline_bytes(root, inventory_reference)
    needed = {
        "run_result.json",
        "configuration.json",
        "input_references.json",
        "provenance.json",
        "history.json",
        "selected_model.json",
        "final_model.json",
    }
    require(
        not (root / "round_predictions.json").exists()
        or "round_predictions.json" in expected,
        "baseline predictions lack a trusted inventory reference",
    )
    require(needed.issubset(expected), "incomplete exact baseline evidence")
    baseline = read_json((root / "run_result.json").read_bytes())
    require(
        baseline["identity"]["seed"] == identity.seed
        and baseline["capture_evidence"] is False
        and baseline["identity"]["run_id"] != identity.run_id,
        "wrong same-seed baseline",
    )
    require(
        baseline["training_status"] in ("success_full", "success_early_stop"),
        "unsuccessful baseline",
    )
    saved = read_json((root / "configuration.json").read_bytes())
    require(
        saved
        == {
            **configuration,
            "stopping": stopping,
            "reward_policy": document(
                load_policy(PROJECT / "reward_configs/adaptive_v1.json")
            ),
        },
        "baseline configuration differs",
    )
    inputs = read_json((root / "input_references.json").read_bytes())
    require(
        inputs["bundle_manifest"]["sha256"] == bundle_manifest_sha256,
        "baseline input bundle differs",
    )
    old = read_json((root / "provenance.json").read_bytes())
    require(
        old["versions"] == provenance["versions"]
        and old["python"] == provenance["python"],
        "baseline software differs",
    )
    require(
        all(
            old["source_sha256"].get(name) == provenance["source_sha256"][name]
            for name in TRAINING_SOURCES
        ),
        "baseline training source provenance missing or changed",
    )
    n = baseline["completed_rounds"]
    integer(n, "baseline rounds", 1)
    hashes = baseline["round_model_sha256"]
    require(
        type(hashes) is list and len(hashes) == n, "missing per-round baseline hashes"
    )
    for sha in hashes:
        ArtifactReference("model.json", sha)
    history = read_json((root / "history.json").read_bytes())
    require(
        [r["round"] for r in history] == list(range(1, n + 1)), "baseline history gaps"
    )
    best, best_round, bad, trigger = float("-inf"), None, 0, None
    from src.rewards.adapters.v7 import _validate_stopping_configuration

    _validate_stopping_configuration(stopping)
    for row in history:
        score = row["val_f1_macro"]
        require(
            type(score) in (int, float) and 0 <= score <= 1, "invalid baseline score"
        )
        if score > best + 1e-12:
            best, best_round, bad = score, row["round"], 0
        else:
            bad += 1
        if row["round"] >= stopping["minimum_cycles"] and bad >= stopping["patience"]:
            trigger = row["round"]
            break
    require(trigger is None or trigger == n, "baseline continued past stopping trigger")
    require(
        baseline["best_round"] == best_round
        and (
            (
                trigger == n
                and baseline["training_status"] == "success_early_stop"
                and n < configuration["comparison-cycles"]
            )
            or (
                trigger is None
                and baseline["training_status"] == "success_full"
                and n == configuration["comparison-cycles"]
            )
        ),
        "baseline stopping mismatch",
    )
    require(
        digest((root / "selected_model.json").read_bytes()) == hashes[best_round - 1]
        and digest((root / "final_model.json").read_bytes()) == hashes[-1],
        "baseline checkpoint hashes differ",
    )
    return baseline


def preflight(config_file):
    raw = _path(config_file).read_bytes()
    config = read_json(raw)
    require(
        set(config)
        == {
            "schema_version",
            "identity",
            "bundle_root",
            "manifest_sha256",
            "prospective_reference",
            "registry_reference",
            "baseline_root",
            "baseline_inventory_reference",
            "attempt_directory",
            "diagnostics_directory",
            "source_sha256",
            "wrapper_sha256",
            "minimum_free_bytes",
            "nonpayable",
        },
        "guarded v4 configuration fields",
    )
    require(
        config["schema_version"] == "guarded_capture_v4"
        and config["nonpayable"] is True,
        "unsupported guarded configuration",
    )
    body = config["identity"]
    require(body["scope"] == "simulation", "research simulation only")
    identity = RunIdentity(**{**body, "scope": CalculationScope.SIMULATION})
    approvals = read_json(APPROVALS.read_bytes())
    require(
        approvals["schema_version"] == "guarded_capture_approvals_v4",
        "guarded approval version",
    )
    rows = [r for r in approvals["approvals"] if r["identity"] == body]
    require(
        len(rows) == 1 and rows[0]["configuration_sha256"] == digest(raw),
        "configuration/run/seed not explicitly allowlisted",
    )
    approval = rows[0]
    require(
        set(approval)
        == {
            "identity",
            "configuration_sha256",
            "prospective_sha256",
            "execution_enabled",
        }
        and type(approval["execution_enabled"]) is bool,
        "guarded approval fields",
    )
    require(
        identity.seed in (2026, 777, 1001),
        "this wrapper version permits only remaining research seeds 2026, 777 and 1001",
    )
    require(
        config["prospective_reference"]["sha256"] == approval["prospective_sha256"],
        "prospective approval pin differs",
    )
    prospective = config["prospective_reference"]
    authorization = ProspectiveAuthorization(
        str(_path(prospective["path"])), prospective["sha256"], identity
    )
    bundle_root = _path(config["bundle_root"])
    require(
        authorization.payload["training_policy_reference"]
        == {
            "path": str(bundle_root / "manifest.json"),
            "sha256": config["manifest_sha256"],
        },
        "authorization training configuration differs",
    )
    bundle = _load_bundle(bundle_root, config["manifest_sha256"])
    require(
        bundle.manifest["seed"] == bundle.params["seed"] == identity.seed,
        "bundle seed differs",
    )
    from src.rewards.reproducibility import prepare_seed_plan

    execution = read_json((bundle_root / "execution.json").read_bytes())
    require(
        identity.seed in prepare_seed_plan(execution)["frozen_seeds"],
        "seed outside frozen study",
    )
    current = runtime_provenance()
    require(current["source_sha256"] == config["source_sha256"], "source pin changed")
    require(
        digest(Path(__file__).read_bytes()) == config["wrapper_sha256"],
        "wrapper pin changed",
    )
    require(
        config["registry_reference"] == authorization.payload["registry_reference"],
        "registry pin differs",
    )
    registry = _registry(read_json(_read(config["registry_reference"])))
    require(
        all(a.participant_identity for a in registry.agencies),
        "registry identities missing",
    )
    attempt = _path(config["attempt_directory"])
    diagnostics = _path(config["diagnostics_directory"])
    require(
        not attempt.exists() and attempt.parent.is_dir(),
        "fresh attempt directory required",
    )
    protected = (
        bundle_root,
        _path(config["baseline_root"]).parent,
        *(
            PROJECT / n
            for n in (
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
    require(
        diagnostics == attempt / "handle_diagnostics",
        "separate diagnostic location required",
    )
    integer(config["minimum_free_bytes"], "positive disk floor", 1)
    require(
        shutil.disk_usage(attempt.parent).free >= config["minimum_free_bytes"],
        "insufficient disk space",
    )
    bundle.validation()
    baseline_root = _path(config["baseline_root"])
    baseline = verify_baseline(
        baseline_root,
        config["baseline_inventory_reference"],
        identity=identity,
        bundle_manifest_sha256=config["manifest_sha256"],
        configuration=bundle.config,
        stopping=bundle.manifest["stopping"],
        provenance=current,
    )
    return (
        config,
        approval,
        identity,
        authorization,
        registry,
        bundle_root,
        baseline_root,
        attempt,
        baseline,
    )


def execute(config_file, *, approved=False):
    require(approved is True, "explicit execution acknowledgement required")
    (
        config,
        approval,
        identity,
        auth,
        registry,
        bundle_root,
        baseline_root,
        attempt,
        baseline,
    ) = preflight(config_file)
    require(
        approval["execution_enabled"] is True,
        "real execution remains disabled pending explicit approval",
    )
    from scripts.diagnose_reward_commit import probe

    require(
        probe(attempt.parent, "closed_file")["success"],
        "filesystem commit preflight failed",
    )
    attempt.mkdir(
        exist_ok=False
    )  # Atomic one-attempt claim, including concurrent callers.
    (attempt / "attempt_inputs.json").write_text(
        json.dumps(
            dict(
                configuration=config,
                configuration_sha256=digest(_path(config_file).read_bytes()),
                prospective_sha256=auth.canonical_sha256,
                provenance=runtime_provenance(),
                nonpayable=True,
            ),
            sort_keys=True,
            indent=2,
        ),
        encoding="utf-8",
    )
    original = _RoundCapture.commit
    last_round = None
    baseline_history = read_json((baseline_root / "history.json").read_bytes())
    prediction_path = baseline_root / "round_predictions.json"
    baseline_probabilities = (
        read_json(prediction_path.read_bytes()) if prediction_path.exists() else None
    )

    def checked_commit(capture, aggregated, validation, predictions, matrix):
        nonlocal last_round
        last_round = capture.round_id
        auth.__post_init__()
        require(
            runtime_provenance()["source_sha256"] == config["source_sha256"]
            and digest(Path(__file__).read_bytes()) == config["wrapper_sha256"],
            "source changed during capture",
        )
        require(
            capture.round_id <= len(baseline["round_model_sha256"])
            and digest(aggregated)
            == baseline["round_model_sha256"][capture.round_id - 1],
            "immediate same-seed model parity failure",
        )
        _baseline_bytes(baseline_root, config["baseline_inventory_reference"])
        require(
            {
                "round": capture.round_id,
                "loss_aggregated": validation["loss"],
                **validation["metrics"],
            }
            == baseline_history[capture.round_id - 1],
            "immediate validation metric parity failure",
        )
        if baseline_probabilities is not None:
            require(
                predictions == baseline_probabilities[capture.round_id - 1],
                "immediate validation prediction parity failure",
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
            and result.best_round == baseline["best_round"]
            and result.best_model
            == (baseline_root / "selected_model.json").read_bytes()
            and result.final_model == (baseline_root / "final_model.json").read_bytes()
            and list(result.validation_history)
            == read_json((baseline_root / "history.json").read_bytes()),
            "baseline stopping/checkpoint/metric mismatch",
        )
        baseline_predictions = baseline_root / "round_predictions.json"
        if baseline_predictions.exists():
            require(
                list(result.round_predictions)
                == read_json(baseline_predictions.read_bytes()),
                "baseline prediction mismatch",
            )
        _verify_training(
            auth,
            attempt / "capture_enabled",
            result.run_manifest,
            result.terminal_evidence,
        )
        status = dict(
            status="capture_parity_verified_nonpayable",
            identity=document(identity),
            completed_rounds=result.completed_rounds,
            selected_round=result.best_round,
            terminal_reference=document(result.terminal_evidence),
            prospective_sha256=auth.canonical_sha256,
            baseline_predictions="exact"
            if baseline_predictions.exists()
            else "unavailable",
            reward_pipeline="not_started",
            nonpayable=True,
        )
    except BaseException as exc:
        (attempt / "guard_status.json").write_text(
            json.dumps(
                dict(
                    status="failed_guarded_capture",
                    exception_type=type(exc).__name__,
                    last_observed_round=last_round,
                    winerror=getattr(exc, "winerror", None),
                    nonpayable=True,
                    reward_pipeline="not_started",
                ),
                indent=2,
            ),
            encoding="utf-8",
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
        print(json.dumps(execute(args.config, approved=True)))
    else:
        config, *_ = preflight(args.config)
        print(
            json.dumps(
                dict(status="preflight_passed_no_training", identity=config["identity"])
            )
        )


if __name__ == "__main__":
    main()
