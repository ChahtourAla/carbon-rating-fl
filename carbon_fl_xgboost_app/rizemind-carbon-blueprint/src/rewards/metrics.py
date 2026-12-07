"""Model-independent exact classification metrics. No dataset or model loading."""

import math
from dataclasses import dataclass
from enum import Enum
from fractions import Fraction

import numpy as np
from sklearn.metrics import f1_score

from .schema import integer, require


class MetricDirection(Enum):
    MAXIMIZE = "maximize"
    MINIMIZE = "minimize"


@dataclass(frozen=True, slots=True)
class EvaluationSpec:
    metric: str
    labels: tuple[int, ...]
    direction: MetricDirection = MetricDirection.MAXIMIZE
    zero_division: int = 0

    def __post_init__(self):
        require(self.metric == "macro_f1", "unsupported metric implementation")
        require(
            type(self.labels) is tuple
            and len(self.labels) >= 2
            and all(type(c) is int for c in self.labels)
            and len(set(self.labels)) == len(self.labels),
            "declare distinct integer class labels",
        )
        require(
            self.direction is MetricDirection.MAXIMIZE, "Macro-F1 must be maximized"
        )
        require(
            type(self.zero_division) is int and self.zero_division == 0,
            "only zero_division=0 is supported",
        )


def checked_labels(values, spec: EvaluationSpec) -> np.ndarray:
    array = np.asarray(values)
    require(
        array.ndim == 1
        and array.size > 0
        and array.dtype.kind in "iuf"
        and np.isfinite(array).all()
        and np.isin(array, spec.labels).all(),
        "invalid declared-class labels",
    )
    return array.astype(np.int64)


def macro_f1_from_counts(
    counts: tuple[tuple[int, ...], ...], spec: EvaluationSpec
) -> Fraction:
    n = len(spec.labels)
    require(type(counts) is tuple and len(counts) == n, "incorrect confusion rows")
    for row in counts:
        require(type(row) is tuple and len(row) == n, "incorrect confusion columns")
        for count in row:
            integer(count, "confusion count")
    require(sum(map(sum, counts)) > 0, "empty confusion counts")
    score = Fraction()
    for i in range(n):
        denominator = sum(counts[i]) + sum(row[i] for row in counts)
        score += Fraction(2 * counts[i][i], denominator) if denominator else Fraction()
    return score / n


def confusion_and_macro_f1(y_true, y_pred, spec: EvaluationSpec):
    truth, predicted = checked_labels(y_true, spec), checked_labels(y_pred, spec)
    require(truth.shape == predicted.shape, "label and prediction lengths differ")
    lookup = {label: index for index, label in enumerate(spec.labels)}
    counts = [[0] * len(spec.labels) for _ in spec.labels]
    for actual, guess in zip(truth, predicted):
        counts[lookup[int(actual)]][lookup[int(guess)]] += 1
    counts = tuple(tuple(row) for row in counts)
    exact = macro_f1_from_counts(counts, spec)
    reference = f1_score(
        truth, predicted, labels=list(spec.labels), average="macro", zero_division=0
    )
    require(
        math.isclose(float(exact), float(reference), rel_tol=0, abs_tol=1e-15),
        "exact metric disagrees with sklearn",
    )
    return counts, exact


def directed_utility(
    value: Fraction, baseline: Fraction, direction: MetricDirection
) -> Fraction:
    require(
        type(value) is Fraction and type(baseline) is Fraction,
        "utility needs exact fractions",
    )
    require(type(direction) is MetricDirection, "declare metric direction")
    return (
        value - baseline if direction is MetricDirection.MAXIMIZE else baseline - value
    )
