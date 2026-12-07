"""Read-only, fixed-three-class reward Macro-F1 and exact coalition utilities."""

import csv
import io
import math
from dataclasses import dataclass, fields, is_dataclass
from enum import Enum
from fractions import Fraction
from pathlib import Path

import numpy as np

from .coalitions import (
    COALITIONS,
    CoalitionReconstruction,
    CoalitionStatus,
    reconstruct_coalitions,
)
from .evidence import digest, json_bytes, model_metadata, read_json, read_reference
from .metrics import (
    EvaluationSpec,
)
from .metrics import (
    checked_labels as metric_labels,
)
from .metrics import (
    confusion_and_macro_f1 as metric_confusion,
)
from .metrics import (
    macro_f1_from_counts as metric_counts,
)
from .policy import RewardPolicy
from .schema import (
    AgencyRegistry,
    ArtifactReference,
    RunIdentity,
    integer,
    record,
    require,
)

CLASSES = (0, 1, 2)
METRIC = "macro_f1(labels=[0,1,2],average=macro,zero_division=0)"
PREDICTION_RULE = "multi:softprob; Nx3 or flat 3N; argmax; first class breaks ties"


V7_SPEC = EvaluationSpec("macro_f1", CLASSES)


def checked_labels(values) -> np.ndarray:
    return metric_labels(values, V7_SPEC)


def decode_probabilities(values, sample_count: int) -> tuple[np.ndarray, np.ndarray]:
    """Only supported multi:softprob outputs, never guessed class-label vectors."""
    integer(sample_count, "sample_count", 1)
    array = np.asarray(values)
    require(array.dtype.kind in "iuf", "predictions must be numeric probabilities")
    if array.ndim == 1 and array.size == 3 * sample_count:
        array = array.reshape(sample_count, 3)
    require(
        array.shape == (sample_count, 3)
        and np.isfinite(array).all()
        and (array >= 0).all()
        and (array <= 1).all()
        and np.allclose(array.sum(axis=1), 1.0, atol=1e-6, rtol=0),
        "unsupported or invalid softprob predictions",
    )
    return array, array.argmax(axis=1)


def macro_f1_from_counts(counts: tuple[tuple[int, ...], ...]) -> Fraction:
    return metric_counts(counts, V7_SPEC)


def confusion_and_macro_f1(y_true, y_pred):
    return metric_confusion(y_true, y_pred, V7_SPEC)


class EvaluationStatus(Enum):
    COMPLETE = "complete"
    HELD = "held"


@dataclass(frozen=True, slots=True)
class CoalitionScore:
    coalition_id: str
    agency_ids: tuple[str, ...]
    model_sha256: str
    confusion_counts: tuple[tuple[int, ...], ...]
    macro_f1: Fraction
    utility: Fraction

    def __post_init__(self):
        require(
            self.agency_ids in COALITIONS
            and self.coalition_id == ("+".join(self.agency_ids) or "empty"),
            "invalid coalition score identity",
        )
        ArtifactReference("model.json", self.model_sha256)
        require(
            type(self.macro_f1) is Fraction
            and self.macro_f1 == macro_f1_from_counts(self.confusion_counts),
            "invalid exact Macro-F1",
        )
        require(
            type(self.utility) is Fraction and -1 <= self.utility <= 1,
            "invalid exact utility",
        )


@dataclass(frozen=True, slots=True)
class CoalitionEvaluation:
    identity: RunIdentity
    round_id: int
    evidence_reference: ArtifactReference
    validation_reference: ArtifactReference | None
    preprocessing_reference: ArtifactReference | None
    feature_schema_reference: ArtifactReference | None
    policy_reference: ArtifactReference | None
    status: EvaluationStatus
    baseline_macro_f1: Fraction | None
    scores: tuple[CoalitionScore, ...]
    sample_count: int | None
    validation_samples_sha256: str | None
    verification_details: tuple[str, ...]
    hold_reason: str | None
    metric_definition: str = METRIC
    class_labels: tuple[int, ...] = CLASSES
    zero_division: int = 0
    prediction_rule: str = PREDICTION_RULE
    historical_full_macro_f1: str | None = None
    historical_metric_note: str | None = None

    def to_dict(self) -> dict:
        """Fresh JSON-ready report; preserve fractions as numerator/denominator."""

        def convert(value):
            if type(value) is Fraction:
                return {"numerator": value.numerator, "denominator": value.denominator}
            if isinstance(value, Enum):
                return value.value
            if is_dataclass(value):
                return {
                    field.name: convert(getattr(value, field.name))
                    for field in fields(value)
                }
            if type(value) is tuple:
                return [convert(item) for item in value]
            return value

        return convert(self)

    def __post_init__(self):
        record(self.identity, RunIdentity, "identity")
        integer(self.round_id, "round_id", 2)
        record(self.evidence_reference, ArtifactReference, "evidence_reference")
        require(
            type(self.status) is EvaluationStatus
            and type(self.scores) is tuple
            and type(self.verification_details) is tuple,
            "invalid evaluation record",
        )
        require(
            self.metric_definition == METRIC
            and type(self.class_labels) is tuple
            and all(type(label) is int for label in self.class_labels)
            and self.class_labels == CLASSES
            and type(self.zero_division) is int
            and self.zero_division == 0
            and self.prediction_rule == PREDICTION_RULE,
            "unsupported metric settings",
        )
        if self.status is EvaluationStatus.HELD:
            require(
                bool(self.hold_reason)
                and not self.scores
                and self.baseline_macro_f1 is None
                and self.sample_count is None
                and self.validation_samples_sha256 is None,
                "held evaluation cannot finalize partial scores",
            )
            return
        for reference in (
            self.validation_reference,
            self.preprocessing_reference,
            self.feature_schema_reference,
            self.policy_reference,
        ):
            record(reference, ArtifactReference, "evaluation reference")
        integer(self.sample_count, "sample_count", 1)
        ArtifactReference("samples.json", self.validation_samples_sha256)
        require(
            self.hold_reason is None
            and type(self.baseline_macro_f1) is Fraction
            and len(self.scores) == 8
            and all(type(s) is CoalitionScore for s in self.scores)
            and tuple(s.agency_ids for s in self.scores) == COALITIONS,
            "incomplete evaluation",
        )
        require(self.baseline_macro_f1 == self.scores[0].macro_f1, "incorrect baseline")
        for score in self.scores:
            require(
                sum(map(sum, score.confusion_counts)) == self.sample_count
                and score.utility == score.macro_f1 - self.baseline_macro_f1,
                "inconsistent coalition utility or sample count",
            )


def _validation_matrix(bundle_root: Path, refs: dict):
    """Load only four pinned validation inputs; never instantiate full Bundle."""
    import joblib
    import pandas as pd

    from src.v7_bundle import Bundle, human_only

    expected = {
        "bundle_manifest": "manifest.json",
        "validation": "shared_human_validation.csv",
        "preprocessor": "preprocessor.joblib",
        "feature_schema": "feature_schema.json",
    }
    require(set(refs) == set(expected), "incomplete validation input references")
    references, raw = {}, {}
    for key, filename in expected.items():
        reference = ArtifactReference(**refs[key])
        require(reference.path == filename, "unexpected validation input path")
        references[key] = reference
        raw[key] = read_reference(bundle_root, reference)
    manifest = read_json(raw["bundle_manifest"])
    require(
        manifest["final_test_features_included"] is False, "final-test bundle forbidden"
    )
    for key in ("validation", "preprocessor", "feature_schema"):
        ref = references[key]
        require(
            manifest["files"][ref.path] == ref.sha256,
            "validation reference differs from frozen bundle",
        )
    schema = read_json(raw["feature_schema"])
    features = schema["included_numeric"] + schema["included_categorical"]
    require(
        type(features) is list
        and bool(features)
        and all(type(f) is str and f for f in features)
        and len(set(features)) == len(features),
        "invalid frozen feature order",
    )
    processor = joblib.load(io.BytesIO(raw["preprocessor"]))
    require(
        list(processor.feature_names_in_) == features,
        "preprocessing feature order mismatch",
    )
    header = next(csv.reader(io.StringIO(raw["validation"].decode("utf-8-sig"))), [])
    require(header and len(header) == len(set(header)), "duplicate validation columns")
    frame = pd.read_csv(io.BytesIO(raw["validation"]), low_memory=False)
    require(
        len(frame) > 0 and frame.columns.is_unique,
        "empty or duplicate-column validation",
    )
    human_only(frame)
    truth = checked_labels(pd.to_numeric(frame["y_encoded"], errors="raise").to_numpy())
    require(
        "project_group_id" in frame and not frame["project_group_id"].isna().any(),
        "missing validation sample identity",
    )
    # Reuse V7's transform and DMatrix conventions, without Bundle.__init__
    # (which would hash client training records). No fit or refit is performed.
    holder = object.__new__(Bundle)
    holder.features, holder.preprocessor = features, processor
    matrix = holder.matrix(frame)
    require(
        matrix.num_row() == len(truth)
        and matrix.num_col() > 0
        and np.isfinite(matrix.get_data().data).all(),
        "invalid transformed validation features",
    )
    sample_hash = digest(
        json_bytes(
            {
                "validation_sha256": references["validation"].sha256,
                "ordered_project_groups": frame["project_group_id"]
                .astype(str)
                .tolist(),
                "labels": truth.tolist(),
            }
        )
    )
    return matrix, truth, references, sample_hash


def evaluate_coalitions(
    *,
    coalitions: CoalitionReconstruction,
    evidence_root: Path,
    bundle_root: Path,
    registry: AgencyRegistry,
    policy: RewardPolicy | None = None,
) -> CoalitionEvaluation:
    """Recheck trusted coalition evidence, then finalize all eight scores or none."""
    record(coalitions, CoalitionReconstruction, "coalitions")
    integer(coalitions.round_id, "round_id", 2)
    common = dict(
        identity=coalitions.identity,
        round_id=coalitions.round_id,
        evidence_reference=coalitions.evidence_reference,
    )
    references = {}
    try:
        require(
            coalitions.status is CoalitionStatus.VERIFIED,
            "coalition reconstruction is held",
        )
        trusted = reconstruct_coalitions(
            evidence_root=evidence_root,
            identity=coalitions.identity,
            registry=registry,
            round_id=coalitions.round_id,
            expected_run_manifest_sha256=coalitions.run_reference.sha256,
            expected_round_manifest_sha256=coalitions.evidence_reference.sha256,
            policy=policy,
        )
        require(
            trusted.status is CoalitionStatus.VERIFIED,
            trusted.failure_reason or "coalition evidence unavailable",
        )
        by_id = {m.coalition_id: m for m in coalitions.models}
        require(
            len(by_id) == len(coalitions.models) == 8
            and coalitions.policy_reference == trusted.policy_reference
            and all(by_id.get(m.coalition_id) == m for m in trusted.models),
            "coalition models differ from verified evidence",
        )
        root = Path(evidence_root)
        header = read_json(read_reference(root, trusted.run_reference))
        input_ref = ArtifactReference(**header["references"]["input_references.json"])
        matrix, truth, references, sample_hash = _validation_matrix(
            Path(bundle_root), read_json(read_reference(root, input_ref))
        )
        scores, baseline, full_predictions = [], None, None
        for model in trusted.models:
            require(
                model_metadata(model.model)["num_feature"] == matrix.num_col(),
                "model and transformed features differ",
            )
            import xgboost as xgb

            booster = xgb.Booster()
            booster.load_model(bytearray(model.model))
            probabilities, predicted = decode_probabilities(
                booster.predict(matrix), len(truth)
            )
            counts, score = confusion_and_macro_f1(truth, predicted)
            if baseline is None:
                baseline = score
            scores.append(
                CoalitionScore(
                    model.coalition_id,
                    model.agency_ids,
                    model.model_sha256,
                    counts,
                    score,
                    score - baseline,
                )
            )
            if model.agency_ids == COALITIONS[-1]:
                full_predictions = probabilities
        manifest = read_json(read_reference(root, trusted.evidence_reference))
        actual = xgb.Booster()
        actual.load_model(
            bytearray(
                read_reference(root, ArtifactReference(**manifest["aggregated_model"]))
            )
        )
        actual_probabilities, _ = decode_probabilities(
            actual.predict(matrix), len(truth)
        )
        saved_probabilities, _ = decode_probabilities(
            read_json(
                read_reference(
                    root, ArtifactReference(**manifest["validation_predictions"])
                )
            ),
            len(truth),
        )
        require(
            np.array_equal(full_predictions, actual_probabilities)
            and np.array_equal(full_predictions, saved_probabilities),
            "full-coalition validation predictions mismatch",
        )
        historical = read_json(
            read_reference(root, ArtifactReference(**manifest["validation"]))
        )["metrics"]["val_f1_macro"]
        historical_matches = math.isclose(
            float(historical), float(scores[-1].macro_f1), rel_tol=0, abs_tol=1e-15
        )
        return CoalitionEvaluation(
            **common,
            validation_reference=references["validation"],
            preprocessing_reference=references["preprocessor"],
            feature_schema_reference=references["feature_schema"],
            policy_reference=trusted.policy_reference,
            status=EvaluationStatus.COMPLETE,
            baseline_macro_f1=baseline,
            scores=tuple(scores),
            sample_count=len(truth),
            validation_samples_sha256=sample_hash,
            verification_details=(
                "frozen_human_only_validation",
                "frozen_preprocessor_transform_only",
                "same_matrix_all_eight",
                "fixed_class_exact_confusion_f1",
                "sklearn_agreement",
                "full_predictions_match_post_model_and_saved_predictions",
            ),
            hold_reason=None,
            historical_full_macro_f1=str(historical),
            historical_metric_note=(
                "Historical and fixed-class scores agree within 1e-15."
                if historical_matches
                else "Historical score differs. V7 inferred classes; reward Macro-F1 always includes 0, 1, 2. Historical scores are not reward utilities."
            ),
        )
    except (Exception, KeyboardInterrupt) as exc:
        # Never return a partial utility set, including interruption after scoring.
        return CoalitionEvaluation(
            **common,
            validation_reference=references.get("validation"),
            preprocessing_reference=references.get("preprocessor"),
            feature_schema_reference=references.get("feature_schema"),
            policy_reference=coalitions.policy_reference,
            status=EvaluationStatus.HELD,
            baseline_macro_f1=None,
            scores=(),
            sample_count=None,
            validation_samples_sha256=None,
            verification_details=(),
            hold_reason=f"{type(exc).__name__}: {exc}",
        )
