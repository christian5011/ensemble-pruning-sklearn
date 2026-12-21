"""Validation and boundary tests for pruning_rate and empty ensembles."""

import numpy as np
import pytest
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.datasets import load_iris
from sklearn.ensemble import RandomForestClassifier

from ensemble_pruning import EnsemblePruningClassifier


@pytest.fixture(scope="module")
def iris_data():
    return load_iris(return_X_y=True)


@pytest.fixture(scope="module")
def fitted_rf(iris_data):
    X, y = iris_data
    return RandomForestClassifier(n_estimators=10, random_state=0).fit(X, y)


@pytest.mark.parametrize(
    "invalid_rate",
    [0, 0.0, -0.1, -1.0, 1.01, 2.0, np.nan, np.inf, -np.inf, True, False, "0.5"],
)
def test_invalid_pruning_rate_raises_value_error(iris_data, fitted_rf, invalid_rate):
    X, y = iris_data
    pruner = EnsemblePruningClassifier(
        base_ensemble=fitted_rf,
        pruning_rate=invalid_rate,
    )

    with pytest.raises(ValueError, match="pruning_rate"):
        pruner.fit(X, y)


@pytest.mark.parametrize(
    "rate,expected_n",
    [
        (0.01, 1),  # small positive fraction clamps to at least 1 estimator
        (0.05, 1),  # 10 * 0.05 = 0.5 -> clamped to 1 (no NaN predictions)
        (0.1, 1),
        (0.5, 5),
        (1, 10),
        (1.0, 10),
    ],
)
def test_valid_pruning_rate_boundaries(iris_data, fitted_rf, rate, expected_n):
    X, y = iris_data
    pruner = EnsemblePruningClassifier(
        base_ensemble=fitted_rf,
        pruning_rate=rate,
    ).fit(X, y)

    assert pruner.use_n_estimators_ == expected_n
    proba = pruner.predict_proba(X[:5])
    assert proba.shape == (5, pruner.n_classes_)
    assert np.all(np.isfinite(proba))
    assert pruner.predict(X[:5]).shape == (5,)


def test_empty_base_ensemble_raises_value_error(iris_data):
    X, y = iris_data

    class _EmptyEnsemble(ClassifierMixin, BaseEstimator):
        def __init__(self):
            self.estimators_ = []
            self.classes_ = np.array([0, 1, 2])

        def fit(self, X, y):
            return self

    pruner = EnsemblePruningClassifier(base_ensemble=_EmptyEnsemble())

    with pytest.raises(ValueError, match="at least one fitted estimator"):
        pruner.fit(X, y)
