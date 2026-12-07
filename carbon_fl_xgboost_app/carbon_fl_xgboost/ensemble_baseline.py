"""Validation of probability averaging for independent agency models.

This module does not train models or access locked evaluation data.
"""
from __future__ import annotations

import numpy as np


def average_probabilities(probabilities, *, training_sizes=None) -> np.ndarray:
    """Average three aligned per-class probability matrices, optionally by size."""
    predictions = np.asarray(probabilities, dtype=float)
    if predictions.ndim != 3 or predictions.shape[0] != 3 or predictions.shape[2] != 3:
        raise ValueError("Expected three aligned (rows, 3) probability matrices")
    if predictions.shape[1] == 0 or not np.isfinite(predictions).all():
        raise ValueError("Probability matrices must be nonempty and finite")
    if (predictions < 0).any() or (predictions > 1).any():
        raise ValueError("Probabilities must be between zero and one")
    if not np.allclose(predictions.sum(axis=2), 1.0, rtol=0, atol=1e-6):
        raise ValueError("Each probability row must sum to one")
    weights = np.ones(3, dtype=float) if training_sizes is None else np.asarray(training_sizes, dtype=float)
    if weights.shape != (3,) or not np.isfinite(weights).all() or (weights <= 0).any():
        raise ValueError("Training sizes must contain three positive finite values")
    return np.average(predictions, axis=0, weights=weights)


class ProbabilityEnsemble:
    """Independent agency classifiers combined only at prediction time."""

    def __init__(self, estimators, training_sizes=None):
        if len(estimators) != 3:
            raise ValueError("Exactly three independently fitted agency models are required")
        for model in estimators:
            if not np.array_equal(np.asarray(model.classes_), np.array([0, 1, 2])):
                raise ValueError("Agency model class order must be [0, 1, 2]")
        self.estimators = list(estimators)
        self.training_sizes = training_sizes

    def predict_proba(self, matrix):
        return average_probabilities([model.predict_proba(matrix) for model in self.estimators],
                                     training_sizes=self.training_sizes)

    def predict(self, matrix):
        return self.predict_proba(matrix).argmax(axis=1)
