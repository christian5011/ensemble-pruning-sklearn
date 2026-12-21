"""Tests for n_estims validation and prefix prediction methods."""

import numpy as np
import pytest
from numpy.testing import assert_allclose, assert_array_equal
from sklearn.datasets import load_iris
from sklearn.ensemble import RandomForestClassifier

from ensemble_pruning import EnsemblePruningClassifier


@pytest.fixture(scope="module")
def fitted_pruner():
    X, y = load_iris(return_X_y=True)
    base = RandomForestClassifier(n_estimators=6, random_state=0).fit(X, y)
    pruner = EnsemblePruningClassifier(
        base_ensemble=base,
        criteria="max_proba",
        pruning_rate=0.5,
    ).fit(X, y)
    return pruner, X


def test_predict_n_estims_none_uses_selected_subset(fitted_pruner):
    pruner, X = fitted_pruner
    sample = X[:10]

    assert pruner.use_n_estimators_ == 3

    proba_default = pruner.predict_proba(sample)
    proba_none = pruner.predict_proba_n_estims(sample, n_estims=None)
    proba_selected = pruner.predict_proba_n_estims(
        sample, n_estims=pruner.use_n_estimators_
    )

    assert_allclose(proba_default, proba_none)
    assert_allclose(proba_default, proba_selected)
    assert_array_equal(
        pruner.predict(sample),
        pruner.predict_n_estims(sample, n_estims=pruner.use_n_estimators_),
    )


def test_predict_n_estims_accepts_python_and_numpy_integers(fitted_pruner):
    pruner, X = fitted_pruner
    sample = X[:5]

    for n_estims in (1, np.int64(2), pruner.n_estimators_):
        proba = pruner.predict_proba_n_estims(sample, n_estims=n_estims)
        preds = pruner.predict_n_estims(sample, n_estims=n_estims)
        assert proba.shape == (5, pruner.n_classes_)
        assert preds.shape == (5,)


@pytest.mark.parametrize("bad_n_estims", [0, -1, 7, 2.5, True, False, "2"])
def test_invalid_n_estims_raises_value_error(fitted_pruner, bad_n_estims):
    pruner, X = fitted_pruner
    sample = X[:5]

    with pytest.raises(ValueError, match="n_estims must be an integer"):
        pruner.predict_proba_n_estims(sample, n_estims=bad_n_estims)

    with pytest.raises(ValueError, match="n_estims must be an integer"):
        pruner.predict_n_estims(sample, n_estims=bad_n_estims)

    with pytest.raises(ValueError, match="n_estims must be an integer"):
        pruner.build_pred_matrix(sample, n_estims=bad_n_estims)

    with pytest.raises(ValueError, match="n_estims must be an integer"):
        pruner.build_prob_matrix(sample, n_estims=bad_n_estims)
