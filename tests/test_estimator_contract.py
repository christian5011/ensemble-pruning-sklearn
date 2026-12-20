"""Scikit-learn estimator contract tests for EnsemblePruningClassifier."""

import numpy as np
import pytest
from sklearn.base import clone, is_classifier
from sklearn.datasets import load_iris
from sklearn.ensemble import RandomForestClassifier
from sklearn.exceptions import NotFittedError
from sklearn.pipeline import Pipeline
from sklearn.utils.validation import check_is_fitted

from ensemble_pruning import EnsemblePruningClassifier
from ensemble_pruning.pruning_state import PruningStateMaxProba


@pytest.fixture(scope="module")
def iris_data():
    return load_iris(return_X_y=True)


@pytest.fixture()
def unfitted_base_ensemble():
    return RandomForestClassifier(n_estimators=5, random_state=0)


@pytest.fixture()
def fitted_base_ensemble(iris_data, unfitted_base_ensemble):
    X, y = iris_data
    return unfitted_base_ensemble.fit(X, y)


def test_init_only_stores_constructor_params(unfitted_base_ensemble):
    pruner = EnsemblePruningClassifier(
        base_ensemble=unfitted_base_ensemble,
        criteria="uwa",
        pruning_rate=0.4,
    )

    assert pruner.base_ensemble is unfitted_base_ensemble
    assert pruner.criteria == "uwa"
    assert pruner.pruning_rate == 0.4

    for attr in (
        "estimators_",
        "n_estimators_",
        "classes_",
        "n_classes_",
        "criteria_",
        "pruning_rate_",
        "ordered_idx_",
        "use_n_estimators_",
        "n_features_in_",
    ):
        assert not hasattr(pruner, attr)


def test_constructor_accepts_unfitted_base_ensemble(unfitted_base_ensemble):
    pruner = EnsemblePruningClassifier(base_ensemble=unfitted_base_ensemble)

    assert isinstance(pruner, EnsemblePruningClassifier)


def test_get_params_and_set_params(fitted_base_ensemble):
    pruner = EnsemblePruningClassifier(
        base_ensemble=fitted_base_ensemble,
        criteria="max_voted",
        pruning_rate=None,
    )

    params = pruner.get_params(deep=False)
    assert params == {
        "base_ensemble": fitted_base_ensemble,
        "criteria": "max_voted",
        "pruning_rate": None,
    }

    returned = pruner.set_params(criteria="max_proba", pruning_rate=0.4)
    assert returned is pruner
    assert pruner.criteria == "max_proba"
    assert pruner.pruning_rate == 0.4


def test_set_params_values_are_used_by_fit(iris_data, fitted_base_ensemble):
    X, y = iris_data
    pruner = EnsemblePruningClassifier(
        base_ensemble=fitted_base_ensemble,
        criteria="max_voted",
        pruning_rate=None,
    )
    pruner.set_params(criteria="max_proba", pruning_rate=0.4)

    pruner.fit(X, y)

    assert pruner.criteria == "max_proba"
    assert pruner.pruning_rate == 0.4
    assert pruner.use_n_estimators_ == 2
    assert not hasattr(pruner, "criteria_")
    assert not hasattr(pruner, "pruning_rate_")


def test_clone_works(fitted_base_ensemble):
    pruner = EnsemblePruningClassifier(
        base_ensemble=fitted_base_ensemble,
        criteria="complement",
        pruning_rate=0.6,
    )

    cloned = clone(pruner)

    assert isinstance(cloned, EnsemblePruningClassifier)
    assert cloned is not pruner
    assert cloned.criteria == "complement"
    assert cloned.pruning_rate == 0.6
    assert cloned.base_ensemble is not fitted_base_ensemble


def test_is_classifier(fitted_base_ensemble):
    pruner = EnsemblePruningClassifier(base_ensemble=fitted_base_ensemble)

    assert is_classifier(pruner)


def test_fit_requires_fitted_base_ensemble(iris_data, unfitted_base_ensemble):
    X, y = iris_data
    pruner = EnsemblePruningClassifier(base_ensemble=unfitted_base_ensemble)

    with pytest.raises(NotFittedError, match="base_ensemble must be a fitted"):
        pruner.fit(X, y)


def test_fit_sets_standard_fitted_attributes(iris_data, fitted_base_ensemble):
    X, y = iris_data
    pruner = EnsemblePruningClassifier(
        base_ensemble=fitted_base_ensemble,
        criteria="max_proba",
    ).fit(X, y)

    check_is_fitted(pruner)
    assert pruner.n_features_in_ == X.shape[1]
    assert not hasattr(pruner, "n_features_")
    assert pruner.n_estimators_ == len(fitted_base_ensemble.estimators_)
    assert len(pruner.estimators_) == pruner.n_estimators_
    np.testing.assert_array_equal(pruner.classes_, fitted_base_ensemble.classes_)
    assert hasattr(pruner, "use_n_estimators_")
    assert hasattr(pruner, "ordered_idx_")


def test_prediction_methods_require_fit(iris_data, fitted_base_ensemble):
    X, y = iris_data
    pruner = EnsemblePruningClassifier(base_ensemble=fitted_base_ensemble)

    with pytest.raises(NotFittedError):
        pruner.predict(X)
    with pytest.raises(NotFittedError):
        pruner.predict_proba(X)
    with pytest.raises(NotFittedError):
        pruner.predict_n_estims(X, n_estims=2)
    with pytest.raises(NotFittedError):
        pruner.check_error_performance(X, y)


def test_feature_count_mismatch_raises_value_error(iris_data, fitted_base_ensemble):
    X, y = iris_data
    pruner = EnsemblePruningClassifier(base_ensemble=fitted_base_ensemble).fit(X, y)

    with pytest.raises(ValueError, match="n_features_in_"):
        pruner.predict_proba(X[:, :2])

    with pytest.raises(ValueError, match="n_features_in_"):
        pruner.check_error_performance(X[:, :2], y)


def test_fit_does_not_mutate_custom_criteria_instance(iris_data, fitted_base_ensemble):
    X, y = iris_data
    custom_criteria = PruningStateMaxProba()
    pruner = EnsemblePruningClassifier(
        base_ensemble=fitted_base_ensemble,
        criteria=custom_criteria,
    )

    pruner.fit(X, y)

    assert pruner.criteria is custom_criteria
    assert custom_criteria.scores_ is None
    assert custom_criteria.state_ is None
    assert custom_criteria.n_samples_ is None

    # Refitting with the same pruner continues to work cleanly.
    pruner.fit(X, y)
    assert custom_criteria.scores_ is None


def test_pipeline_integration(iris_data, fitted_base_ensemble):
    X, y = iris_data
    pipeline = Pipeline(
        [("pruner", EnsemblePruningClassifier(base_ensemble=fitted_base_ensemble))]
    )

    pipeline.fit(X, y)
    y_pred = pipeline.predict(X)

    assert y_pred.shape == (X.shape[0],)
