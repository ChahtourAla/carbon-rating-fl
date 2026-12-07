"""Explicit offline V7 execution. No live server, coalition scoring, or payments.

Uses the same client.fit, tree aggregation, central validation, and stopping
methods as V7. It deliberately never calls the live wrapper's close_round or
generic final-test output methods. Full real-data replay is a separate activity.
"""

from __future__ import annotations

import os
import time
from dataclasses import dataclass
from pathlib import Path

from .evidence import (
    EvidenceStore,
    ObservedUpdate,
    _write_new,
    digest,
    document,
    json_bytes,
    read_json,
    read_reference,
    runtime_provenance,
    safe_path,
)
from .policy import RewardPolicy, load_policy, validate_policy
from .schema import (
    AGENCY_PARTITIONS,
    AgencyRegistry,
    ArtifactReference,
    RunIdentity,
    TrainingStatus,
    boolean,
    integer,
    record,
    require,
)

BLUEPRINT = Path(__file__).resolve().parents[2]
# Only portable V7 bundle files, never arbitrary dataset or final-test paths.
INPUT_FILES = frozenset(
    {
        "cadt_policy.json",
        "client_manifest.csv",
        "execution.json",
        "feature_schema.json",
        "locked_test_reference.json",
        "preprocessor.joblib",
        "scenario_snapshot.json",
        "shared_human_validation.csv",
        "source_frozen.json",
        "source_history.json",
        "source_model.json",
        "source_selected.json",
        "split_registry.csv",
        *(
            f"clients/{partition}_{agency}_train.csv"
            for agency, partition in AGENCY_PARTITIONS
        ),
    }
)


@dataclass(frozen=True, slots=True)
class OfflineRunResult:
    identity: RunIdentity
    status: TrainingStatus
    completed_rounds: int
    best_round: int
    final_model: bytes
    best_model: bytes
    validation_history: tuple[dict, ...]
    round_model_sha256: tuple[str, ...]
    round_predictions: tuple[list, ...]
    round_manifests: tuple[ArtifactReference, ...]
    run_manifest: ArtifactReference
    terminal_evidence: ArtifactReference | None = None


def _offline_environment() -> None:
    require(
        not os.environ.get("V7_PHASE_GATEWAY"),
        "offline execution refuses V7_PHASE_GATEWAY; do not enable telemetry transport",
    )


def _load_bundle(root: Path, expected_sha256: str):
    raw = read_reference(root, ArtifactReference("manifest.json", expected_sha256))
    manifest = read_json(raw)
    require(
        manifest.get("final_test_features_included") is False,
        "bundle must explicitly exclude final-test features",
    )
    files = manifest["files"]
    require(
        type(files) is dict and set(files).issubset(INPUT_FILES),
        "bundle contains unsupported or forbidden file references",
    )
    required = {
        "shared_human_validation.csv",
        "preprocessor.joblib",
        "feature_schema.json",
        *(
            f"clients/{partition}_{agency}_train.csv"
            for agency, partition in AGENCY_PARTITIONS
        ),
    }
    require(required.issubset(files), "frozen bundle is missing required inputs")
    for name, sha256 in files.items():
        read_reference(root, ArtifactReference(name, sha256))
    from src.v7_bundle import Bundle

    bundle = Bundle(root, expected_sha256)
    config = bundle.config
    integer(config["comparison-cycles"], "comparison-cycles", 1)
    integer(config["local-boosting-rounds"], "local-boosting-rounds", 1)
    require(
        config.get("federated-strategy", "fedxgb_bagging") == "fedxgb_bagging",
        "only frozen V7 bagging is supported",
    )
    require(
        config["params"]["num_class"] == 3
        and config["params"]["objective"] == "multi:softprob",
        "unsupported V7 model parameters",
    )
    require(
        not config.get("v7-observability") and not config.get("v7-rpc-url"),
        "offline inputs cannot enable RPC telemetry",
    )
    return bundle


def _make_strategy(bundle, identity: RunIdentity, output: Path):
    from src.v7_runtime import V7Strategy

    stop = bundle.manifest["stopping"]
    integer(stop["patience"], "stopping patience", 1)
    integer(stop["minimum_cycles"], "minimum stopping cycles", 1)
    return V7Strategy(
        bundle=bundle,
        params=dict(bundle.params),
        dval=bundle.validation(),
        dtest=None,
        num_class=3,
        output_dir=output,
        experiment_name=identity.experiment_id,
        run_name=identity.run_id,
        partition_type="agency",
        active_agencies="calyx,bezero,sylvera",
        agency_test_scope="all",
        agency_data_mode="v7",
        agency_nodes_per_agency=1,
        num_rounds=bundle.config["comparison-cycles"],
        local_epochs=bundle.config["local-boosting-rounds"],
        early_stop_enabled=True,
        early_stop_metric="val_f1_macro",
        early_stop_patience=stop["patience"],
        early_stop_min_delta=1e-12,
        early_stop_min_rounds=stop["minimum_cycles"],
        fraction_fit=1.0,
        fraction_evaluate=1.0,
        min_fit_clients=3,
        min_evaluate_clients=3,
        min_available_clients=3,
        accept_failures=False,
    )


def _run_offline(
    *,
    bundle_root: Path,
    expected_manifest_sha256: str,
    identity: RunIdentity,
    registry: AgencyRegistry,
    output: Path,
    policy: RewardPolicy | None = None,
    capture_evidence: bool = True,
) -> OfflineRunResult:
    """Run frozen V7 calculations into a fresh output, optionally capturing rounds.

    No max-round override is provided: use an approved small synthetic bundle for
    tests. Production inputs keep their frozen stopping and training configuration.
    """
    _offline_environment()
    record(identity, RunIdentity, "identity")
    record(registry, AgencyRegistry, "registry")
    boolean(capture_evidence, "capture_evidence")
    policy = (
        load_policy(BLUEPRINT / "reward_configs/adaptive_v1.json")
        if policy is None
        else policy
    )
    validate_policy(policy)
    require(
        identity.policy_version == policy.policy_version,
        "run and reward policy versions disagree",
    )
    require(
        all(a.participant_identity is not None for a in registry.agencies),
        "participation held: explicit simulated registry identities are required",
    )
    require(
        not Path(output).is_symlink() and not Path(output).is_junction(),
        "output cannot be a link or junction",
    )
    bundle_root, output = Path(bundle_root).resolve(), Path(output).resolve()
    require(
        not output.exists()
        and not output.is_relative_to(bundle_root)
        and not bundle_root.is_relative_to(output),
        "use a fresh output outside the frozen input bundle",
    )
    provenance = runtime_provenance()
    require(
        provenance["versions"]["xgboost"] == "3.1.3"
        and provenance["versions"]["flwr"] == "1.25.0",
        "offline V7 requires XGBoost 3.1.3 and Flower 1.25.0",
    )
    bundle = _load_bundle(bundle_root, expected_manifest_sha256)
    require(
        identity.seed == bundle.manifest["seed"] == bundle.params["seed"],
        "run seed differs from frozen inputs",
    )
    input_refs = {
        "bundle_manifest": document(
            ArtifactReference("manifest.json", expected_manifest_sha256)
        ),
        "validation": document(
            ArtifactReference(
                "shared_human_validation.csv",
                bundle.manifest["files"]["shared_human_validation.csv"],
            )
        ),
        "preprocessor": document(
            ArtifactReference(
                "preprocessor.joblib", bundle.manifest["files"]["preprocessor.joblib"]
            )
        ),
        "feature_schema": document(
            ArtifactReference(
                "feature_schema.json", bundle.manifest["files"]["feature_schema.json"]
            )
        ),
    }
    configuration = {
        **bundle.config,
        "stopping": bundle.manifest["stopping"],
        "reward_policy": document(policy),
    }
    store = EvidenceStore(
        output,
        identity=identity,
        registry=registry,
        configuration=configuration,
        input_references=input_refs,
        provenance=provenance,
    )
    active_round = None
    try:
        import numpy as np
        import xgboost as xgb
        from flwr.common import (
            Code,
            FitRes,
            Status,
            ndarrays_to_parameters,
            parameters_to_ndarrays,
        )

        from src.client import FlowerClient
        from src.task import decompress_model_bytes, ndarray_to_model_payload

        config = {
            "v7-bundle-root": str(bundle_root),
            "v7-manifest-sha256": expected_manifest_sha256,
        }
        clients = [
            FlowerClient(partition_id=i, num_partitions=3, run_config=dict(config))
            for i in range(3)
        ]
        strategy = _make_strategy(
            bundle, identity, safe_path(store.root, "training_diagnostics")
        )
        arrays = [np.array([], dtype=np.uint8)]
        strategy.evaluate(0, ndarrays_to_parameters(arrays))
        hashes, predictions = [], []
        for cycle in range(1, bundle.config["comparison-cycles"] + 1):
            _offline_environment()
            active_round = cycle
            strategy.round_start = time.perf_counter()
            before = strategy.global_model
            capture = store.begin_round(cycle, before) if capture_evidence else None
            results = []
            for agency, partition in AGENCY_PARTITIONS:
                client = clients[partition]
                # The controller knows which instance it called; returned claims
                # cannot change that association or choose a different partition.
                values, count, metrics = client.fit(arrays, {})
                require(
                    type(metrics.get("partition_id")) is int
                    and metrics["partition_id"] == partition,
                    "client returned the wrong registered partition",
                )
                integer(count, "client record count", 1)
                require(
                    client.dtrain is not None and count == client.dtrain.num_row(),
                    "client returned an inconsistent training record count",
                )
                require(
                    len(values) == 1 and values[0].dtype == np.uint8,
                    "expected one byte-array model update",
                )
                payload = ndarray_to_model_payload(values[0])
                observed = ObservedUpdate(
                    agency,
                    partition,
                    bytes(decompress_model_bytes(payload)),
                    bytes(payload),
                    count,
                )
                if capture is not None:
                    capture.observe(observed)
                results.append(
                    (
                        None,
                        FitRes(
                            status=Status(Code.OK, ""),
                            parameters=ndarrays_to_parameters(values),
                            num_examples=count,
                            metrics=metrics,
                        ),
                    )
                )
            require(
                strategy.global_model == before,
                "evidence collection mutated the starting training model",
            )
            parameters, _ = strategy.aggregate_fit(cycle, results, [])
            require(
                parameters is not None and strategy.global_model is not None,
                "V7 aggregation returned no model",
            )
            arrays = parameters_to_ndarrays(parameters)
            validation = strategy.evaluate(cycle, parameters)
            require(validation is not None, "central validation did not complete")
            model = xgb.Booster()
            model.load_model(bytearray(strategy.global_model))
            predicted = model.predict(strategy.dval).tolist()
            if capture is not None:
                capture.commit(
                    bytes(strategy.global_model),
                    {"loss": validation[0], "metrics": validation[1]},
                    predicted,
                    strategy.dval,
                )
            require(
                strategy.global_model
                == decompress_model_bytes(ndarray_to_model_payload(arrays[0])),
                "saved evidence mutated the training global model",
            )
            hashes.append(digest(strategy.global_model))
            predictions.append(predicted)
            if strategy.stopped_early:
                break
        require(
            strategy.best_model is not None
            and strategy.rounds_completed == len(hashes),
            "V7 did not produce a selected model",
        )
        status = (
            TrainingStatus.SUCCESS_FULL
            if len(hashes) == bundle.config["comparison-cycles"]
            else TrainingStatus.SUCCESS_EARLY_STOP
        )
        require(
            status is TrainingStatus.SUCCESS_FULL or strategy.stopped_early,
            "unexpected incomplete offline training",
        )
        final_ref = _write_new(
            store.root, "final_model.json", bytes(strategy.global_model)
        )
        best_ref = _write_new(
            store.root, "selected_model.json", bytes(strategy.best_model)
        )
        history = document(strategy.history)
        history_ref = _write_new(store.root, "history.json", json_bytes(history))
        summary = {
            "identity": document(identity),
            "training_status": status.value,
            "completion_kind": "offline_training_only_not_blockchain_closure",
            "capture_evidence": capture_evidence,
            "completed_rounds": len(hashes),
            "best_round": strategy.best_round,
            "stopped_early": strategy.stopped_early,
            "round_model_sha256": hashes,
            "round_manifests": document(store.completed),
            "final_model": document(final_ref),
            "selected_model": document(best_ref),
            "history": document(history_ref),
            "final_test_accessed": False,
            "blockchain_execution": False,
            "not_a_settlement_approval": True,
        }
        result_ref = _write_new(store.root, "run_result.json", json_bytes(summary))
        store.state(status.value, active_round=None)
        terminal_ref = _terminal_record(store, status.value, result_ref)
        return OfflineRunResult(
            identity,
            status,
            len(hashes),
            strategy.best_round,
            bytes(strategy.global_model),
            bytes(strategy.best_model),
            tuple(history),
            tuple(hashes),
            tuple(predictions),
            tuple(store.completed),
            store.manifest,
            terminal_ref,
        )
    except BaseException as exc:
        try:
            store.state(
                "interrupted"
                if isinstance(exc, (KeyboardInterrupt, SystemExit))
                else "failed",
                active_round=active_round,
                error_type=type(exc).__name__,
            )
            _terminal_record(
                store,
                "interrupted"
                if isinstance(exc, (KeyboardInterrupt, SystemExit))
                else "failed",
                None,
            )
        except Exception:
            pass  # Preserve the original failure; staging never counts as committed evidence.
        raise


def run_offline(
    *,
    bundle_root,
    expected_manifest_sha256,
    identity,
    registry,
    output,
    policy=None,
    capture_evidence=True,
    diagnostics=None,
):
    """Original offline runner, optionally tracing evidence handles separately."""
    from .capture_diagnostics import diagnostic_session

    with diagnostic_session(diagnostics, output, identity, bundle_root=bundle_root):
        return _run_offline(
            bundle_root=bundle_root,
            expected_manifest_sha256=expected_manifest_sha256,
            identity=identity,
            registry=registry,
            output=output,
            policy=policy,
            capture_evidence=capture_evidence,
        )


def _terminal_record(store, reason, result_reference):
    """New capture only: bind terminal state to the original immutable run.

    Existing run/round formats are unchanged. A controller must retain the
    returned hash externally; this local document is not authentication.
    """
    state = safe_path(store.root, "run_status.json").read_bytes()
    return _write_new(
        store.root,
        "terminal.json",
        json_bytes(
            {
                "schema_version": "reward_terminal_v1",
                "identity": document(store.identity),
                "run_reference": document(store.manifest),
                "reason": reason,
                "round_manifests": document(store.completed),
                "state_reference": document(
                    ArtifactReference("run_status.json", digest(state))
                ),
                "result_reference": document(result_reference),
                "blockchain_execution": False,
                "not_a_settlement_approval": True,
            }
        ),
    )
