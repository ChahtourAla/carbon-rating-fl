import numpy as np
import pytest

from carbon_fl_xgboost.ensemble_baseline import average_probabilities, ProbabilityEnsemble


def test_probability_averages_and_size_weights():
    predictions = np.array([[[.6, .3, .1]], [[.2, .7, .1]], [[.1, .2, .7]]])
    np.testing.assert_allclose(average_probabilities(predictions), [[.3, .4, .3]])
    np.testing.assert_allclose(average_probabilities(predictions, training_sizes=[2, 1, 1]), [[.375, .375, .25]])


def test_invalid_inputs_fail_closed():
    with pytest.raises(ValueError):
        average_probabilities(np.ones((2, 1, 3)) / 3)
    with pytest.raises(ValueError):
        average_probabilities(np.full((3, 1, 3), np.nan))
    with pytest.raises(ValueError):
        average_probabilities(np.ones((3, 1, 3)) / 3, training_sizes=[1, 0, 2])


def test_ensemble_uses_independent_model_probabilities():
    class Estimator:
        classes_ = np.array([0, 1, 2])

        def __init__(self, probabilities):
            self.probabilities = probabilities

        def predict_proba(self, matrix):
            return np.tile(self.probabilities, (len(matrix), 1))

    models = [Estimator([.8, .1, .1]), Estimator([.1, .8, .1]), Estimator([.1, .1, .8])]
    ensemble = ProbabilityEnsemble(models, training_sizes=[1, 2, 3])
    np.testing.assert_array_equal(ensemble.predict(np.zeros((2, 1))), [2, 2])
    models[0].classes_ = np.array([0, 2])
    with pytest.raises(ValueError, match="class order"):
        ProbabilityEnsemble(models)
