"""Retrain the frozen agency-local candidates and freeze probability ensembles."""
from __future__ import annotations

import argparse
import json
from datetime import datetime, timezone
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from carbon_fl_xgboost.centralized_baselines import load_baseline_config, train_validation_candidate
from carbon_fl_xgboost.deployment_bundle import verified_preprocessor
from carbon_fl_xgboost.development_workflow import sha256_file, validate_frozen_artifact
from carbon_fl_xgboost.ensemble_baseline import ProbabilityEnsemble
from carbon_fl_xgboost.evaluation import evaluate_multiclass
from carbon_fl_xgboost.feature_schema import REPO_ROOT, select_predictive_features
from carbon_fl_xgboost.scenario_a import assert_human_only


def run(seed: int, reference: Path, bundle: Path, output: Path) -> None:
    if output.exists():
        raise FileExistsError(f"Refusing to overwrite {output}")
    snapshot = json.loads((bundle / "scenario_a_config_snapshot.json").read_text(encoding="utf-8"))
    if int(snapshot["resolved_seed"]) != seed:
        raise ValueError("Scenario A bundle seed mismatch")
    preprocessor = joblib.load(verified_preprocessor(snapshot))
    validation = pd.read_csv(bundle / "shared_human_validation.csv", low_memory=False)
    assert_human_only(validation, role="validation")
    matrix = preprocessor.transform(select_predictive_features(validation))
    execution = json.loads((REPO_ROOT / "configs" / "experiment_execution_v7.json").read_text(encoding="utf-8"))
    selection = load_baseline_config(REPO_ROOT / execution["centralized_selection"])
    estimators, sizes, sources = [], [], []
    output.mkdir(parents=True, exist_ok=False)
    for index, agency in enumerate(("calyx", "bezero", "sylvera")):
        artifact_path = reference / "selection" / "local" / agency / f"seed_{seed}" / "frozen" / "frozen_configuration.json"
        artifact = validate_frozen_artifact(artifact_path, repo_root=REPO_ROOT)
        trial = artifact["trial_config"]
        if int(trial["seed"]) != seed or trial["agency"] != agency:
            raise ValueError("Local frozen model identity mismatch")
        params = dict(trial["hyperparameters"], candidate_id=trial["candidate_id"])
        training = pd.read_csv(bundle / "clients" / f"{index}_{agency}_train.csv", low_memory=False)
        assert_human_only(training, role=f"client:{agency}")
        trained = train_validation_candidate("xgboost", params, human_training=training,
            human_validation=validation, fitted_preprocessor=preprocessor, seed=seed, config=selection)
        historical = joblib.load(Path(artifact["model_path"]))
        current_prob = trained.estimator.predict_proba(matrix)
        saved_prob = historical.predict_proba(matrix)
        if current_prob.shape != saved_prob.shape or not np.allclose(current_prob, saved_prob, rtol=0, atol=1e-6):
            raise ValueError(f"Retrained {agency} model differs from its frozen local reference")
        estimators.append(trained.estimator); sizes.append(len(training))
        sources.append({"agency": agency, "reference_artifact": str(artifact_path.resolve()),
            "reference_sha256": sha256_file(artifact_path), "reference_model_sha256": artifact["model_sha256"],
            "training_rows": len(training), "candidate_id": trial["candidate_id"],
            "validation_probability_max_difference": float(np.max(np.abs(current_prob - saved_prob)))})
    for name, weights in (("uniform", None), ("training_size", sizes)):
        destination = output / name
        destination.mkdir()
        ensemble = ProbabilityEnsemble(estimators, training_sizes=weights)
        predicted = ensemble.predict(matrix)
        evaluation = evaluate_multiclass(validation["y_encoded"].to_numpy(), predicted, label_format="encoded")
        model_path = destination / "model.joblib"
        with model_path.open("xb") as handle:
            joblib.dump(ensemble, handle)
        artifact = {"artifact_schema_version": "1.0", "workflow_version": "development_workflow_v1",
            "model_family": "agency_probability_ensemble", "scenario": "human_only_agency_ensemble",
            "status": "frozen", "frozen_at_utc": datetime.now(timezone.utc).isoformat(),
            "selection_metric": "macro_f1", "selection_direction": "maximize",
            "tie_breakers": [], "selected_validation_metrics": evaluation["metrics"],
            "model_path": str(model_path.resolve()), "model_sha256": sha256_file(model_path),
            "trial_config": {"run_config": {"seed": seed}, "method": name,
                "source_models": sources, "selection_source": "existing_validation_selected_local_candidates"},
            "final_test_evaluated": False}
        frozen = destination / "frozen"; frozen.mkdir()
        path = frozen / "frozen_configuration.json"
        path.write_text(json.dumps(artifact, indent=2, sort_keys=True, allow_nan=False) + "\n", encoding="utf-8")
        validate_frozen_artifact(path, repo_root=REPO_ROOT)
        with (destination / "validation_probabilities.npy").open("xb") as handle:
            np.save(handle, ensemble.predict_proba(matrix), allow_pickle=False)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--reference-run", type=Path, required=True)
    parser.add_argument("--bundle", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    run(args.seed, args.reference_run, args.bundle, args.output)


if __name__ == "__main__":
    main()
