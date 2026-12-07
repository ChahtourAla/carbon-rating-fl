"""One pinned capture-disabled seed-2026 baseline; never starts capture or rewards."""

import argparse
import json
import shutil
from pathlib import Path
from unittest.mock import patch

from scripts.guarded_reward_capture_v2 import verify_baseline
from src.rewards import runner
from src.rewards.adapters.v7 import _validate_stopping_configuration
from src.rewards.evidence import (
    EvidenceStore,
    _registry,
    _write_new,
    digest,
    document,
    json_bytes,
    read_json,
    read_reference,
    runtime_provenance,
)
from src.rewards.reporting import local_path
from src.rewards.schema import ArtifactReference, CalculationScope, RunIdentity, require

PROJECT = Path(__file__).resolve().parents[1]
RUN_ID = "seed2026_capture_disabled_baseline_01"


def _path(value):
    raw = PROJECT / local_path(value)
    require(
        not any(p.is_symlink() or p.is_junction() for p in (raw, *raw.parents)),
        "baseline links refused",
    )
    return raw.resolve()


def preflight(config_file):
    config = read_json(_path(config_file).read_bytes())
    require(
        set(config)
        == {
            "schema_version",
            "identity",
            "bundle_root",
            "manifest_sha256",
            "registry_reference",
            "attempt_directory",
            "minimum_free_bytes",
            "source_sha256",
            "wrapper_sha256",
            "environment",
            "nonpayable",
            "capture_evidence",
            "maximum_rounds",
            "approval_basis",
        },
        "baseline configuration fields",
    )
    require(
        config["schema_version"] == "seed2026_capture_disabled_baseline_v1"
        and config["capture_evidence"] is False
        and config["nonpayable"] is True,
        "capture-disabled nonpayable baseline required",
    )
    body = config["identity"]
    require(body["scope"] == "simulation", "simulation only")
    identity = RunIdentity(**{**body, "scope": CalculationScope.SIMULATION})
    require(
        identity.seed == 2026 and identity.run_id == RUN_ID,
        "unapproved baseline identity",
    )
    current = runtime_provenance()
    require(current["source_sha256"] == config["source_sha256"], "source pin changed")
    require(
        {k: current[k] for k in ("python", "platform", "versions")}
        == config["environment"],
        "baseline environment changed",
    )
    require(
        digest(Path(__file__).read_bytes()) == config["wrapper_sha256"],
        "wrapper changed",
    )
    root = _path(config["bundle_root"])
    bundle = runner._load_bundle(root, config["manifest_sha256"])
    require(
        bundle.manifest["seed"] == bundle.params["seed"] == 2026, "wrong frozen seed"
    )
    from src.rewards.reproducibility import prepare_seed_plan

    require(
        2026
        in prepare_seed_plan(read_json((root / "execution.json").read_bytes()))[
            "frozen_seeds"
        ],
        "seed not frozen",
    )
    _validate_stopping_configuration(bundle.manifest["stopping"])
    require(
        config["maximum_rounds"] == bundle.config["comparison-cycles"]
        and type(config["maximum_rounds"]) is int,
        "maximum changed",
    )
    reference = config["registry_reference"]
    registry_path = _path(reference["path"])
    require(
        digest(registry_path.read_bytes()) == reference["sha256"], "registry changed"
    )
    registry = _registry(read_json(registry_path.read_bytes()))
    require(
        [(p.agency_id, p.partition_id) for p in registry.agencies]
        == [("calyx", 0), ("bezero", 1), ("sylvera", 2)],
        "participant ordering changed",
    )
    attempt = _path(config["attempt_directory"])
    require(not attempt.exists() and attempt.parent.is_dir(), "fresh attempt required")
    protected = [
        root,
        *[
            PROJECT / n
            for n in (
                "artifacts",
                "data",
                "src",
                "tests",
                "reward_configs",
                ".venv",
                ".git",
            )
        ],
    ]
    require(
        not any(
            attempt.is_relative_to(p) or p.is_relative_to(attempt) for p in protected
        ),
        "protected output",
    )
    require(
        type(config["minimum_free_bytes"]) is int
        and config["minimum_free_bytes"] > 0
        and shutil.disk_usage(attempt.parent).free >= config["minimum_free_bytes"],
        "insufficient disk space",
    )
    runner._offline_environment()
    bundle.validation()
    return config, identity, registry, root, bundle, attempt


def observe_strategy(factory, root, records):
    """Delegate unchanged methods, then copy immutable outputs; no training calls."""

    def make(*args, **kwargs):
        strategy = factory(*args, **kwargs)
        aggregate, evaluate = strategy.aggregate_fit, strategy.evaluate
        state = {}

        def observed_aggregate(round_id, results, failures):
            state["starting_sha256"] = (
                digest(strategy.global_model)
                if strategy.global_model is not None
                else None
            )
            state["accepted_partition_order"] = [
                r.metrics["partition_id"] for _, r in results
            ]
            return aggregate(round_id, results, failures)

        def observed_evaluate(round_id, parameters):
            result = evaluate(round_id, parameters)
            if round_id == 0:
                require(
                    strategy.global_model is None, "unexpected initial trained model"
                )
                _write_new(
                    root,
                    "initial_state.json",
                    json_bytes(
                        dict(
                            model_state="no_trained_model",
                            model_reference=None,
                            canonical_sha256=None,
                        )
                    ),
                )
                return result
            raw = bytes(strategy.global_model)
            ref = _write_new(root, f"baseline_models/round_{round_id:06d}.json", raw)
            record = dict(
                round_id=round_id,
                model_reference=document(ref),
                **state,
                best_round=strategy.best_round,
                best_score=strategy.best_score,
                non_improvement_count=strategy.no_improve,
                stopped_early=strategy.stopped_early,
                validation=dict(loss=result[0], metrics=result[1]),
            )
            _write_new(
                root,
                f"baseline_observations/round_{round_id:06d}.json",
                json_bytes(record),
            )
            require(bytes(strategy.global_model) == raw, "observer changed model")
            records.append(record)
            return result

        strategy.aggregate_fit, strategy.evaluate = (
            observed_aggregate,
            observed_evaluate,
        )
        return strategy

    return make


def verify(root, inventory_reference, config):
    """Reopen every model, terminal record and prediction; never run training."""
    import xgboost as xgb

    from src.task import evaluate_booster

    bundle = runner._load_bundle(
        _path(config["bundle_root"]), config["manifest_sha256"]
    )
    identity = RunIdentity(
        **{**config["identity"], "scope": CalculationScope.SIMULATION}
    )
    baseline = verify_baseline(
        root,
        inventory_reference,
        identity=RunIdentity(
            identity.experiment_id,
            "future_capture_comparison",
            identity.policy_version,
            identity.scope,
            identity.seed,
        ),
        bundle_manifest_sha256=config["manifest_sha256"],
        configuration=bundle.config,
        stopping=bundle.manifest["stopping"],
        provenance=runtime_provenance(),
    )
    terminal = read_json((root / "terminal.json").read_bytes())
    header = read_json((root / "run_manifest.json").read_bytes())
    require(
        terminal["identity"]
        == baseline["identity"]
        == document(identity)
        == header["identity"],
        "terminal identity differs",
    )
    require(
        terminal["reason"] == baseline["training_status"]
        and terminal["round_manifests"] == baseline["round_manifests"] == [],
        "not a capture-disabled terminal",
    )
    for field in ("run_reference", "state_reference", "result_reference"):
        read_reference(root, ArtifactReference(**terminal[field]))
    state = read_json(
        read_reference(root, ArtifactReference(**terminal["state_reference"]))
    )
    require(state["status"] == baseline["training_status"], "terminal state differs")
    require(
        read_json(
            read_reference(root, ArtifactReference(**terminal["result_reference"]))
        )
        == baseline,
        "terminal result differs",
    )
    require(
        read_json((root / "initial_state.json").read_bytes())["model_state"]
        == "no_trained_model",
        "initial state differs",
    )
    records = read_json((root / "baseline_observations.json").read_bytes())
    probabilities = read_json((root / "round_predictions.json").read_bytes())
    history = read_json((root / "history.json").read_bytes())
    require(
        len(records)
        == len(probabilities)
        == len(history)
        == baseline["completed_rounds"],
        "round coverage differs",
    )
    require(
        len(list((root / "baseline_models").glob("*.json"))) == len(records),
        "model coverage differs",
    )
    dval = bundle.validation()
    previous, best, best_round, bad = None, float("-inf"), 0, 0
    for i, row in enumerate(records, 1):
        require(
            row["round_id"] == i
            and row["accepted_partition_order"] == [0, 1, 2]
            and row["starting_sha256"] == previous,
            "round continuity/order differs",
        )
        raw = read_reference(root, ArtifactReference(**row["model_reference"]))
        previous = digest(raw)
        require(
            previous == baseline["round_model_sha256"][i - 1],
            "round model hash differs",
        )
        require(
            row
            == read_json(
                (root / f"baseline_observations/round_{i:06d}.json").read_bytes()
            ),
            "observation copy differs",
        )
        model = xgb.Booster()
        model.load_model(bytearray(raw))
        require(
            model.predict(dval).tolist() == probabilities[i - 1], "prediction mismatch"
        )
        scores = evaluate_booster(model, dval, num_class=3)
        require(
            {
                "round": i,
                "loss_aggregated": row["validation"]["loss"],
                **row["validation"]["metrics"],
            }
            == history[i - 1],
            "metric history differs",
        )
        require(
            all(history[i - 1]["val_" + key] == value for key, value in scores.items()),
            "recomputed metric differs",
        )
        score = scores["f1_macro"]
        if score > best + 1e-12:
            best, best_round, bad = score, i, 0
        else:
            bad += 1
        stopped = (
            i >= bundle.manifest["stopping"]["minimum_cycles"]
            and bad >= bundle.manifest["stopping"]["patience"]
        )
        require(
            (
                row["best_score"],
                row["best_round"],
                row["non_improvement_count"],
                row["stopped_early"],
            )
            == (best, best_round, bad, stopped),
            "stopping observations differ",
        )
    require(
        not list(root.rglob("*.sqlite*")) and not (root / "rounds").exists(),
        "unexpected reward evidence/ledger",
    )
    return dict(
        classification="verified_exact_comparable",
        executed_rounds=len(records),
        best_round=best_round,
        training_status=baseline["training_status"],
        all_model_prediction_metric_checks=True,
        capture_evidence=False,
        nonpayable=True,
    )


def execute(config_file, *, approved=False):
    require(approved is True, "explicit baseline execution acknowledgement required")
    config, identity, registry, bundle_root, _, attempt = preflight(config_file)
    from scripts.diagnose_reward_commit import probe

    require(
        probe(attempt.parent, "closed_file")["success"],
        "filesystem commit preflight failed",
    )
    attempt.mkdir(exist_ok=False)
    _write_new(
        attempt,
        "attempt_inputs.json",
        json_bytes(
            dict(
                configuration=config,
                configuration_sha256=digest(_path(config_file).read_bytes()),
                provenance=runtime_provenance(),
                capture_evidence=False,
                authorization="Explicit execution flag supplied; baseline-only scope, no capture/rewards",
            )
        ),
    )
    output = attempt / "capture_disabled"
    records = []
    factory = runner._make_strategy
    try:
        with (
            patch.object(
                runner, "_make_strategy", observe_strategy(factory, output, records)
            ),
            patch.object(
                EvidenceStore,
                "begin_round",
                side_effect=RuntimeError("reward capture forbidden in baseline"),
            ),
        ):
            result = runner.run_offline(
                bundle_root=bundle_root,
                expected_manifest_sha256=config["manifest_sha256"],
                identity=identity,
                registry=registry,
                output=output,
                capture_evidence=False,
            )
        require(
            len(records) == result.completed_rounds and not result.round_manifests,
            "baseline observer coverage mismatch",
        )
        _write_new(
            output, "round_predictions.json", json_bytes(list(result.round_predictions))
        )
        _write_new(output, "baseline_observations.json", json_bytes(records))
        require(
            runtime_provenance()["source_sha256"] == config["source_sha256"],
            "source changed during baseline",
        )
        runner._load_bundle(bundle_root, config["manifest_sha256"])
        inventory = dict(
            schema_version="guarded_baseline_inventory_v1",
            files={
                p.relative_to(output).as_posix(): digest(p.read_bytes())
                for p in sorted(output.rglob("*"))
                if p.is_file()
            },
        )
        inventory_ref = _write_new(
            attempt, "baseline_inventory_v1.json", json_bytes(inventory)
        )
        reference = dict(
            path=str(attempt / inventory_ref.path), sha256=inventory_ref.sha256
        )
        assessment = verify(output, reference, config)
        _write_new(attempt, "baseline_verification.json", json_bytes(assessment))
        return assessment
    except BaseException as exc:
        _write_new(
            attempt,
            "baseline_failure.json",
            json_bytes(
                dict(
                    status="failed",
                    exception_type=type(exc).__name__,
                    message=str(exc),
                    winerror=getattr(exc, "winerror", None),
                    retry=False,
                    observed_rounds=len(records),
                    capture_evidence=False,
                )
            ),
        )
        raise


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--execute-approved-baseline", action="store_true")
    args = parser.parse_args()
    if args.execute_approved_baseline:
        print(json.dumps(execute(args.config, approved=True)))
    else:
        preflight(args.config)
        print("preflight_passed_no_training")


if __name__ == "__main__":
    main()
