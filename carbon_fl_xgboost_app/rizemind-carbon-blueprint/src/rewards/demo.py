"""Small genuine V7 synthetic demo. All files live in an owned temporary folder.

This is not a real-data replay, a production adapter, or a completion shortcut.
The existing offline runner, adapter, calculators and completion verifier run.
"""

import os
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch


def _bundle(root, *, early_stop):
    import joblib
    import numpy as np
    import pandas as pd
    from sklearn.preprocessing import StandardScaler

    from ..v7_bundle import METHOD
    from .evidence import digest, json_bytes

    root.mkdir()
    (root / "clients").mkdir()
    training = []
    # These agency names/partitions belong only to this explicit V7 fixture.
    for index, name in enumerate(("calyx", "bezero", "sylvera")):
        rng = np.random.default_rng(42 + index)
        labels = np.tile(np.arange(3), 4)
        features = rng.normal(size=(12, 3)) + labels[:, None]
        frame = pd.DataFrame(features, columns=["f0", "f1", "f2"])
        frame["y_encoded"] = labels
        frame["project_group_id"] = [f"synthetic_train_{index}_{j}" for j in range(12)]
        frame["split"], frame["sample_weight"] = "train", 1
        frame.to_csv(root / "clients" / f"{index}_{name}_train.csv", index=False)
        training.append(frame)
    rng = np.random.default_rng(91)
    labels = np.tile(np.arange(3), 3)
    validation = pd.DataFrame(
        rng.normal(size=(9, 3)) + labels[:, None], columns=["f0", "f1", "f2"]
    )
    validation["y_encoded"] = labels
    validation["project_group_id"] = [f"synthetic_validation_{j}" for j in range(9)]
    (
        validation["split"],
        validation["has_human_rating"],
        validation["has_cadt_predicted"],
    ) = "validation", 1, 0
    validation.to_csv(root / "shared_human_validation.csv", index=False)
    joblib.dump(
        StandardScaler().fit(pd.concat(training)[["f0", "f1", "f2"]]),
        root / "preprocessor.joblib",
    )
    (root / "feature_schema.json").write_bytes(
        json_bytes({"included_numeric": ["f0", "f1", "f2"], "included_categorical": []})
    )
    params = dict(
        objective="multi:softprob",
        num_class=3,
        eval_metric="mlogloss",
        max_depth=2,
        eta=0 if early_stop else 0.2,
        subsample=1,
        colsample_bytree=1,
        tree_method="hist",
        nthread=1,
        seed=42,
    )
    manifest = dict(
        seed=42,
        method=METHOD,
        resolved_run_config={
            "params": params,
            "comparison-cycles": 5 if early_stop else 3,
            "local-boosting-rounds": 1,
            "federated-strategy": "fedxgb_bagging",
        },
        final_test_features_included=False,
        stopping={
            "patience": 1 if early_stop else 20,
            "minimum_cycles": 2 if early_stop else 10,
        },
        files={
            p.relative_to(root).as_posix(): digest(p.read_bytes())
            for p in sorted(root.rglob("*"))
            if p.is_file()
        },
    )
    raw = json_bytes(manifest)
    (root / "manifest.json").write_bytes(raw)
    return digest(raw)


def run_demo(*, early_stop=False):
    from .adapters.v7 import V7Adapter, participant_registry
    from .allocation import allocate_adaptive, allocate_round1, shapley_result_sha256
    from .cli_scenarios import run_scenarios
    from .comparison import compare_policies
    from .completion import verify_completion
    from .framework import FrameworkPolicy, RoundRequest, evaluate_round
    from .metrics import EvaluationSpec
    from .registry import create_registry
    from .reporting import make_report
    from .runner import run_offline
    from .schema import CalculationScope, RunIdentity, require
    from .settlement import prepare_settlement
    from .shapley import calculate_shapley, utility_set_sha256
    from .storage import RewardLedger

    with TemporaryDirectory(prefix="reward_cli_demo_") as temporary:
        base = Path(temporary)
        bundle, output = base / "inputs", base / "run"
        pin = _bundle(bundle, early_stop=early_stop)
        identity = RunIdentity(
            "synthetic_cli_demo",
            "early" if early_stop else "normal",
            "adaptive_v1",
            CalculationScope.SIMULATION,
            42,
        )
        registry = create_registry(
            "synthetic_cli_v1",
            participant_identities={
                name: "synthetic:" + name for name in ("calyx", "bezero", "sylvera")
            },
        )
        with patch.dict(os.environ, {"V7_PHASE_GATEWAY": ""}):
            trained = run_offline(
                bundle_root=bundle,
                expected_manifest_sha256=pin,
                identity=identity,
                registry=registry,
                output=output,
            )
        adapter = V7Adapter(output, bundle, registry)
        with RewardLedger(base / "synthetic.sqlite3") as ledger:
            for round_id in range(1, trained.completed_rounds + 1):
                request = RoundRequest(
                    identity,
                    round_id,
                    participant_registry(identity, registry),
                    FrameworkPolicy(),
                    adapter.adapter_id,
                    trained.run_manifest,
                    trained.round_manifests[round_id - 1],
                )
                if round_id == 1:
                    allocation = allocate_round1(
                        evidence_root=output,
                        identity=identity,
                        registry=registry,
                        budget_units=10000,
                        expected_run_manifest_sha256=request.run_reference.sha256,
                        expected_round_manifest_sha256=request.evidence_reference.sha256,
                    )
                else:
                    utility = evaluate_round(
                        adapter, request, EvaluationSpec("macro_f1", (0, 1, 2))
                    )
                    attribution = calculate_shapley(
                        utility,
                        expected_request=request,
                        expected_utility_sha256=utility_set_sha256(utility),
                    )
                    allocation = allocate_adaptive(
                        attribution,
                        expected_request=request,
                        expected_attribution_sha256=shapley_result_sha256(attribution),
                        budget_units=10000,
                    )
                ledger.save_allocation(allocation, request=request)
            completion = verify_completion(
                ledger, identity, adapter, terminal_reference=trained.terminal_evidence
            )
            draft = prepare_settlement(
                ledger, identity, adapter, terminal_reference=trained.terminal_evidence
            )
            comparison = compare_policies(
                ledger, identity, adapter, terminal_reference=trained.terminal_evidence
            )
            require(
                completion.status == "verified_offline"
                and draft.draft is not None
                and comparison.report is not None,
                "synthetic demo verification held",
            )
            snapshot = ledger.read_run_snapshot(identity)
            return make_report(
                "synthetic_demo",
                dict(
                    completion=completion,
                    accumulation=completion.accumulation,
                    settlement=draft,
                    fairness=comparison.report.source,
                    comparison=comparison,
                    manipulation=run_scenarios("all"),
                    review="No decision submitted; explicit separate review action is required.",
                ),
                identity=identity,
                snapshot=snapshot,
                adapter=adapter,
                evidence_kind="verified_synthetic_test_data",
                status="verified_current_nonpayable",
                included_rounds=completion.executed_round_ids,
            )
