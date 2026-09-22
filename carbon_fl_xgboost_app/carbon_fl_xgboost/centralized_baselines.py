"""Common validation-only centralized baseline framework."""
from __future__ import annotations

import importlib.util
import json
import time
import traceback
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy import sparse
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.utils.class_weight import compute_sample_weight
from xgboost import XGBClassifier

from .evaluation import evaluate_multiclass
from .experiment_result import build_experiment_result, reserve_result_directory, save_experiment_result, utc_now
from .development_workflow import sha256_file, validate_frozen_artifact
from .feature_schema import REPO_ROOT
from .preprocessing import assert_human_training_fit_scope, transform_with_fitted_preprocessor

DEFAULT_SMOKE_CONFIG = REPO_ROOT / "configs" / "centralized_baselines_smoke_v1.json"
DEFAULT_SELECTION_CONFIG = REPO_ROOT / "configs" / "centralized_model_selection_v1.json"
SUPPORTED_MODELS = ("logistic_regression", "random_forest", "lightgbm", "catboost", "xgboost")
TRAINING_ONLY_KEYS = {"fit_sample_weight", "fit_early_stopping_rounds"}


class BaselineFrameworkError(ValueError):
    pass


class MissingBaselineDependency(ImportError):
    pass


@dataclass
class BaselineCandidateResult:
    model_name: str
    candidate_id: str
    hyperparameters: dict[str, Any]
    estimator: Any
    validation_metrics: dict[str, Any]
    runtime_seconds: float


def validate_baseline_config(config: dict[str, Any]) -> dict[str, Any]:
    if config.get("schema_version") != "1.0" or config.get("mode") not in {"smoke_test", "validation_search"}:
        raise BaselineFrameworkError("Unsupported centralized baseline configuration")
    if config["data_policy"].get("final_test_access") is not False or config["data_policy"].get("preprocessor_refit") is not False:
        raise BaselineFrameworkError("Centralized development cannot access final test or refit preprocessing")
    if config.get("mode") == "smoke_test" and config.get("scientific_results_allowed") is not False:
        raise BaselineFrameworkError("Smoke configuration cannot authorize scientific results")
    if tuple(config.get("models", {}).keys()) != SUPPORTED_MODELS:
        raise BaselineFrameworkError(f"Smoke configuration must define models in order {SUPPORTED_MODELS}")
    if config["selection"].get("primary_metric") != "macro_f1":
        raise BaselineFrameworkError("Baseline selection must use validation macro_f1")
    if config.get("mode") == "validation_search":
        budget = int(config["selection"].get("trial_budget_per_model", 0))
        if budget < 1 or any(len(config["models"][name]) != budget for name in SUPPORTED_MODELS):
            raise BaselineFrameworkError("Every centralized model must have the same positive trial budget")
    for name in SUPPORTED_MODELS:
        ids = [str(item.get("candidate_id", "")) for item in config["models"][name]]
        if any(not value for value in ids) or len(ids) != len(set(ids)):
            raise BaselineFrameworkError(f"Candidate IDs for {name} must be non-empty and unique")
    return config


def load_baseline_config(path: Path = DEFAULT_SMOKE_CONFIG) -> dict[str, Any]:
    config = json.loads(path.read_text(encoding="utf-8"))
    # Small overlay files keep refinement configurations explicit without
    # copying unrelated model grids. The resolved configuration is what gets
    # validated and persisted with every run.
    if "base_configuration" in config:
        base = json.loads((path.parent / config["base_configuration"]).read_text(encoding="utf-8"))
        for key, value in config.get("top_level_overrides", {}).items():
            base[key] = value
        for model, candidates in config.get("model_overrides", {}).items():
            base["models"][model] = candidates
        config = base
    return validate_baseline_config(config)


def available_baseline_dependencies() -> dict[str, bool]:
    return {
        "logistic_regression": True,
        "random_forest": True,
        "lightgbm": importlib.util.find_spec("lightgbm") is not None,
        "catboost": importlib.util.find_spec("catboost") is not None,
        "xgboost": True,
    }


def create_classifier(model_name: str, parameters: dict[str, Any], seed: int):
    if model_name not in SUPPORTED_MODELS:
        raise BaselineFrameworkError(f"Unsupported centralized model: {model_name}")
    params = {key: value for key, value in parameters.items()
              if key != "candidate_id" and key not in TRAINING_ONLY_KEYS}
    if parameters.get("fit_early_stopping_rounds") is not None:
        params["early_stopping_rounds"] = int(parameters["fit_early_stopping_rounds"])
    if model_name == "logistic_regression":
        return LogisticRegression(random_state=seed, **params)
    if model_name == "random_forest":
        return RandomForestClassifier(random_state=seed, **params)
    if model_name == "xgboost":
        return XGBClassifier(
            objective="multi:softprob", num_class=3, eval_metric="mlogloss",
            random_state=seed, verbosity=0, **params,
        )
    if model_name == "lightgbm":
        try:
            from lightgbm import LGBMClassifier
        except ImportError as exc:
            raise MissingBaselineDependency("LightGBM is unavailable; install the project with the 'baselines' extra") from exc
        return LGBMClassifier(objective="multiclass", num_class=3, random_state=seed, verbosity=-1, **params)
    try:
        from catboost import CatBoostClassifier
    except ImportError as exc:
        raise MissingBaselineDependency("CatBoost is unavailable; install the project with the 'baselines' extra") from exc
    return CatBoostClassifier(loss_function="MultiClass", random_seed=seed, **params)


def adapt_matrix_for_model(matrix, model_name: str, config: dict[str, Any]):
    if model_name != "catboost":
        return matrix
    shape = getattr(matrix, "shape", None)
    if shape is None or len(shape) != 2:
        raise BaselineFrameworkError("Model matrix must be two-dimensional")
    elements = int(shape[0]) * int(shape[1])
    limit = int(config["matrix_policy"]["max_dense_elements"])
    if elements > limit:
        raise BaselineFrameworkError(f"Refusing CatBoost dense conversion of {elements:,} elements; configured limit is {limit:,}")
    dense = matrix.toarray() if sparse.issparse(matrix) else np.asarray(matrix)
    return np.asarray(dense, dtype=np.float32, order="C")


def _assert_human_validation(frame: pd.DataFrame) -> None:
    for column in ("has_cadt_predicted",):
        if column in frame and not pd.to_numeric(frame[column], errors="coerce").fillna(0).eq(0).all():
            raise BaselineFrameworkError("Human validation contains CADT rows")
    if "has_human_rating" in frame and not pd.to_numeric(frame["has_human_rating"], errors="coerce").fillna(0).eq(1).all():
        raise BaselineFrameworkError("Validation contains non-human rows")
    for column in ("label_source_type", "source_group", "agency_name"):
        if column in frame and frame[column].fillna("").astype(str).str.lower().str.contains("cadt|pseudo", regex=True).any():
            raise BaselineFrameworkError(f"Validation contains CADT/pseudo rows according to {column}")
    if "split" in frame:
        observed = set(frame["split"].dropna().astype(str).str.lower().unique())
        if not observed or not observed <= {"validation", "val", "human_validation"}:
            raise BaselineFrameworkError(f"Invalid validation split values: {sorted(observed)}")


def _labels(frame: pd.DataFrame, target_column: str) -> np.ndarray:
    if target_column not in frame:
        raise BaselineFrameworkError(f"Missing target column: {target_column}")
    values = pd.to_numeric(frame[target_column], errors="raise").to_numpy(dtype=int)
    if not set(np.unique(values)).issubset({0, 1, 2}):
        raise BaselineFrameworkError("Centralized baseline target must use explicit encoded labels 0/1/2")
    return values


def train_validation_candidate(
    model_name: str,
    parameters: dict[str, Any],
    *,
    human_training: pd.DataFrame,
    human_validation: pd.DataFrame,
    fitted_preprocessor,
    seed: int,
    config: dict[str, Any] | None = None,
    target_column: str = "y_encoded",
) -> BaselineCandidateResult:
    policy = config or load_baseline_config()
    if policy["mode"] == "smoke_test":
        max_train = int(policy["data_policy"]["max_train_rows"])
        max_validation = int(policy["data_policy"]["max_validation_rows"])
        if len(human_training) > max_train or len(human_validation) > max_validation:
            raise BaselineFrameworkError(
                f"Smoke configuration limits train/validation rows to {max_train}/{max_validation}; "
                f"received {len(human_training)}/{len(human_validation)}"
            )
    assert_human_training_fit_scope(human_training, "human_training")
    _assert_human_validation(human_validation)
    y_train = _labels(human_training, target_column)
    y_validation = _labels(human_validation, target_column)
    train_matrix = adapt_matrix_for_model(transform_with_fitted_preprocessor(human_training, fitted_preprocessor), model_name, policy)
    validation_matrix = adapt_matrix_for_model(transform_with_fitted_preprocessor(human_validation, fitted_preprocessor), model_name, policy)
    estimator = create_classifier(model_name, parameters, seed)
    started = time.perf_counter()
    fit_weight_policy = parameters.get("fit_sample_weight", "none")
    supported_weights = {"none", "balanced", "balanced_power_0.25", "balanced_power_0.5", "balanced_power_0.75"}
    if fit_weight_policy not in supported_weights:
        raise BaselineFrameworkError(
            f"Unsupported fit_sample_weight policy: {fit_weight_policy!r}"
        )
    fit_kwargs: dict[str, Any] = {}
    if fit_weight_policy != "none":
        # Calculated strictly from the human training labels. Validation labels
        # never influence these weights.
        weights = compute_sample_weight("balanced", y_train).astype(float)
        if fit_weight_policy.startswith("balanced_power_"):
            exponent = float(fit_weight_policy.rsplit("_", 1)[1])
            weights = np.power(weights, exponent)
        fit_kwargs["sample_weight"] = weights / weights.mean()
    if parameters.get("fit_early_stopping_rounds") is not None:
        fit_kwargs["eval_set"] = [(validation_matrix, y_validation)]
        fit_kwargs["verbose"] = False
    estimator.fit(train_matrix, y_train, **fit_kwargs)
    predictions = np.asarray(estimator.predict(validation_matrix), dtype=int).reshape(-1)
    runtime = time.perf_counter() - started
    metrics = evaluate_multiclass(y_validation, predictions, label_format="encoded")
    return BaselineCandidateResult(
        model_name=model_name,
        candidate_id=str(parameters["candidate_id"]),
        hyperparameters={key: value for key, value in parameters.items() if key != "candidate_id"},
        estimator=estimator,
        validation_metrics=metrics,
        runtime_seconds=float(runtime),
    )


def select_validation_only(candidates: list[BaselineCandidateResult]) -> BaselineCandidateResult:
    if not candidates:
        raise BaselineFrameworkError("No baseline candidates were evaluated")
    return sorted(
        candidates,
        key=lambda item: (-item.validation_metrics["metrics"]["macro_f1"], -item.validation_metrics["metrics"]["accuracy"], item.candidate_id),
    )[0]


def split_class_summary(frame: pd.DataFrame, target_column: str = "y_encoded") -> dict[str, int]:
    values = _labels(frame, target_column)
    counts = pd.Series(values).value_counts().to_dict()
    return {f"Tier {index + 1}": int(counts.get(index, 0)) for index in range(3)}


def persist_validation_baseline(
    selected: BaselineCandidateResult,
    *,
    project_root: Path,
    requested_run_directory: Path,
    dataset_version: str,
    dataset_sha256: str,
    protocol_version: str,
    configuration_path: str,
    resolved_configuration: dict[str, Any],
    seed: int,
    split_counts: dict[str, int],
    class_distributions: dict[str, dict[str, int]],
    preprocessor_path: str,
    started_at_utc: str,
    finished_at_utc: str,
) -> Path:
    import joblib
    run_dir = reserve_result_directory(project_root, f"centralized-{selected.model_name}-{seed}", requested_path=requested_run_directory)
    model_path = run_dir / "model.joblib"
    with model_path.open("xb") as handle:
        joblib.dump(selected.estimator, handle)
    result = build_experiment_result(
        experiment_id=f"centralized-{selected.model_name}-{seed}", dataset_version=dataset_version,
        dataset_sha256=dataset_sha256, protocol_version=protocol_version,
        configuration_path=configuration_path, resolved_configuration=resolved_configuration,
        seed=seed, scenario="centralized_human_only", model=selected.model_name, client_count=None,
        partition="centralized", dirichlet_alpha=None, cadt_policy="none", teacher_type=None,
        hyperparameters=selected.hyperparameters, split_counts=split_counts,
        class_distributions=class_distributions, validation_metrics=selected.validation_metrics,
        final_test_metrics=None,
        final_test_authorization={"authorized": False, "frozen_configuration_path": None, "authorized_at_utc": None},
        model_path=str(model_path), preprocessor_path=preprocessor_path,
        started_at_utc=started_at_utc, finished_at_utc=finished_at_utc,
        duration_seconds=selected.runtime_seconds, status="completed", error=None,
        repo_root=project_root.parent,
    )
    return save_experiment_result(result, run_dir)


def _write_failed_trial(
    *, trial_dir: Path, model_name: str, candidate: dict[str, Any], project_root: Path,
    dataset_version: str, dataset_sha256: str, protocol_version: str, configuration_path: str,
    resolved_configuration: dict[str, Any], seed: int, split_counts: dict[str, int],
    class_distributions: dict[str, dict[str, int]], preprocessor_path: str,
    started_at_utc: str, finished_at_utc: str, duration_seconds: float, exc: Exception,
) -> Path:
    run_dir = reserve_result_directory(project_root, f"centralized-{model_name}-{seed}-{candidate['candidate_id']}", requested_path=trial_dir)
    result = build_experiment_result(
        experiment_id=f"centralized-{model_name}-{seed}-{candidate['candidate_id']}", dataset_version=dataset_version,
        dataset_sha256=dataset_sha256, protocol_version=protocol_version, configuration_path=configuration_path,
        resolved_configuration=resolved_configuration, seed=seed, scenario="centralized_human_only",
        model=model_name, client_count=None, partition="centralized", dirichlet_alpha=None,
        cadt_policy="none", teacher_type=None,
        hyperparameters={key: value for key, value in candidate.items() if key != "candidate_id"},
        split_counts=split_counts, class_distributions=class_distributions, validation_metrics=None,
        final_test_metrics=None,
        final_test_authorization={"authorized": False, "frozen_configuration_path": None, "authorized_at_utc": None},
        model_path=None, preprocessor_path=preprocessor_path, started_at_utc=started_at_utc,
        finished_at_utc=finished_at_utc, duration_seconds=duration_seconds, status="failed",
        error={"type": type(exc).__name__, "message": str(exc), "traceback": traceback.format_exc()},
        repo_root=project_root.parent,
    )
    return save_experiment_result(result, run_dir)


def freeze_centralized_selection(tuning_directory: Path, selected_trial_id: int, *, repo_root: Path = REPO_ROOT) -> Path:
    frozen_dir = tuning_directory / "frozen"
    if frozen_dir.exists():
        raise FileExistsError(f"Refusing to overwrite frozen centralized configuration: {frozen_dir}")
    trial_dir = tuning_directory / f"trial_{selected_trial_id:04d}"
    model_path = trial_dir / "model.joblib"
    trial_config_path = trial_dir / "trial_config.json"
    selected_path = tuning_directory / "selected_configuration.json"
    for required in (model_path, trial_config_path, selected_path):
        if not required.is_file():
            raise FileNotFoundError(f"Cannot freeze missing centralized selection artifact: {required}")
    selected = json.loads(selected_path.read_text(encoding="utf-8"))
    trial_config = json.loads(trial_config_path.read_text(encoding="utf-8"))
    serialized = json.dumps({"selected": selected, "trial_config": trial_config}).lower()
    if "test_accuracy" in serialized or "test_f1" in serialized or "val_test_gap" in serialized:
        raise BaselineFrameworkError("Centralized frozen selection contains forbidden test information")
    try:
        stored_model_path = model_path.resolve().relative_to(repo_root.resolve()).as_posix()
        source_summary = (tuning_directory / "summary.csv").resolve().relative_to(repo_root.resolve()).as_posix()
    except ValueError:
        stored_model_path = str(model_path.resolve())
        source_summary = str((tuning_directory / "summary.csv").resolve())
    frozen_dir.mkdir(parents=True, exist_ok=False)
    artifact = {
        "artifact_schema_version": "1.0", "workflow_version": "development_workflow_v1",
        "model_family": "centralized_baseline", "status": "frozen", "frozen_at_utc": utc_now(),
        "selection_metric": "macro_f1", "selection_direction": "maximize",
        "tie_breakers": ["accuracy", "candidate_id"], "selected_trial_id": selected_trial_id,
        "selected_validation_metrics": selected["validation_metrics"], "model_path": stored_model_path,
        "model_sha256": sha256_file(model_path), "trial_config": trial_config,
        "source_tuning_summary": source_summary, "final_test_evaluated": False,
    }
    artifact_path = frozen_dir / "frozen_configuration.json"
    with artifact_path.open("x", encoding="utf-8") as handle:
        json.dump(artifact, handle, indent=2, sort_keys=True, allow_nan=False); handle.write("\n")
    validate_frozen_artifact(artifact_path, repo_root=repo_root)
    return artifact_path


def run_validation_model_search(
    model_name: str, *, human_training: pd.DataFrame, human_validation: pd.DataFrame,
    fitted_preprocessor, seed: int, config: dict[str, Any], project_root: Path,
    tuning_directory: Path, dataset_version: str, dataset_sha256: str, protocol_version: str,
    configuration_path: str, split_counts: dict[str, int],
    class_distributions: dict[str, dict[str, int]], preprocessor_path: str,
) -> dict[str, Path]:
    if config.get("mode") != "validation_search":
        raise BaselineFrameworkError("Model selection requires mode=validation_search")
    validate_baseline_config(config)
    if model_name not in SUPPORTED_MODELS:
        raise BaselineFrameworkError(f"Unsupported centralized model: {model_name}")
    if tuning_directory.exists():
        raise FileExistsError(f"Refusing to overwrite centralized tuning directory: {tuning_directory}")
    reserve_result_directory(project_root, f"centralized-search-{model_name}-{seed}", requested_path=tuning_directory)
    successes: list[tuple[int, BaselineCandidateResult]] = []
    rows: list[dict[str, Any]] = []
    for trial_id, candidate in enumerate(config["models"][model_name], start=1):
        trial_dir = tuning_directory / f"trial_{trial_id:04d}"
        started_wall = utc_now(); started_clock = time.perf_counter()
        try:
            trained = train_validation_candidate(model_name, candidate, human_training=human_training,
                human_validation=human_validation, fitted_preprocessor=fitted_preprocessor, seed=seed, config=config)
            finished_wall = utc_now()
            persist_validation_baseline(trained, project_root=project_root, requested_run_directory=trial_dir,
                dataset_version=dataset_version, dataset_sha256=dataset_sha256, protocol_version=protocol_version,
                configuration_path=configuration_path, resolved_configuration=config, seed=seed,
                split_counts=split_counts, class_distributions=class_distributions,
                preprocessor_path=preprocessor_path, started_at_utc=started_wall, finished_at_utc=finished_wall)
            trial_config = {"workflow_stage": "tune", "model": model_name, "candidate_id": trained.candidate_id,
                "hyperparameters": trained.hyperparameters, "seed": seed, "configuration_path": configuration_path}
            (trial_dir / "trial_config.json").write_text(json.dumps(trial_config, indent=2, sort_keys=True) + "\n", encoding="utf-8")
            metrics = trained.validation_metrics["metrics"]
            rows.append({"trial_id": trial_id, "candidate_id": trained.candidate_id, "status": "ok",
                "best_val_f1_macro": metrics["macro_f1"], "best_val_accuracy": metrics["accuracy"],
                "runtime_seconds": trained.runtime_seconds})
            successes.append((trial_id, trained))
        except Exception as exc:
            finished_wall = utc_now(); duration = time.perf_counter() - started_clock
            _write_failed_trial(trial_dir=trial_dir, model_name=model_name, candidate=candidate,
                project_root=project_root, dataset_version=dataset_version, dataset_sha256=dataset_sha256,
                protocol_version=protocol_version, configuration_path=configuration_path,
                resolved_configuration=config, seed=seed, split_counts=split_counts,
                class_distributions=class_distributions, preprocessor_path=preprocessor_path,
                started_at_utc=started_wall, finished_at_utc=finished_wall, duration_seconds=duration, exc=exc)
            (trial_dir / "trial_config.json").write_text(json.dumps({"workflow_stage":"tune","model":model_name,
                "candidate_id":candidate["candidate_id"],"hyperparameters":{k:v for k,v in candidate.items() if k!="candidate_id"},
                "seed":seed,"configuration_path":configuration_path}, indent=2, sort_keys=True) + "\n", encoding="utf-8")
            rows.append({"trial_id": trial_id, "candidate_id": candidate["candidate_id"], "status": "failed",
                "best_val_f1_macro": None, "best_val_accuracy": None, "runtime_seconds": duration,
                "error_type": type(exc).__name__, "error_message": str(exc)})
    summary_path = tuning_directory / "summary.csv"
    pd.DataFrame(rows).to_csv(summary_path, index=False)
    if not successes:
        raise BaselineFrameworkError(f"All {model_name} validation trials failed; see {summary_path}")
    selected = select_validation_only([item for _, item in successes])
    selected_trial_id = next(trial_id for trial_id, item in successes if item is selected)
    selected_payload = {"model": model_name, "seed": seed, "selected_trial_id": selected_trial_id,
        "candidate_id": selected.candidate_id, "hyperparameters": selected.hyperparameters,
        "validation_metrics": selected.validation_metrics["metrics"], "selection_metric": "macro_f1"}
    selected_path = tuning_directory / "selected_configuration.json"
    selected_path.write_text(json.dumps(selected_payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    frozen_path = freeze_centralized_selection(tuning_directory, selected_trial_id, repo_root=project_root.parent)
    return {"summary": summary_path, "selected_configuration": selected_path, "frozen_configuration": frozen_path}
