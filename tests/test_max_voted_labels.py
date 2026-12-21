"""Label-handling tests for max_voted and label encoding across ensembles."""

import numpy as np
import pytest
from numpy.testing import assert_allclose, assert_array_equal
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.datasets import load_iris
from sklearn.ensemble import (
    AdaBoostClassifier,
    BaggingClassifier,
    ExtraTreesClassifier,
    RandomForestClassifier,
    VotingClassifier,
)
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier

from ensemble_pruning import EnsemblePruningClassifier
from ensemble_pruning.pruning_state import PruningStateMaxVoted


@pytest.fixture(scope="module")
def iris_data():
    return load_iris(return_X_y=True)


def label_variants(y):
    names = np.array(["setosa", "versicolor", "virginica"])
    non_contiguous = np.array([10, 25, 100])
    return [
        ("zero_based", y),
        ("strings", names[y]),
        ("shifted", y + 10),
        ("non_contiguous", non_contiguous[y]),
    ]


@pytest.mark.parametrize("criteria", ["max_voted", "max_proba", "complement", "uwa"])
def test_criteria_are_invariant_to_label_representation(iris_data, criteria):
    X, y = iris_data
    pruners = []

    for _, labels in label_variants(y):
        base = RandomForestClassifier(n_estimators=8, random_state=0).fit(X, labels)
        pruner = EnsemblePruningClassifier(
            base_ensemble=base,
            criteria=criteria,
        ).fit(X, labels)
        pruners.append(pruner)

    reference = pruners[0]
    for pruner in pruners[1:]:
        assert pruner.use_n_estimators_ == reference.use_n_estimators_
        assert pruner.ordered_idx_ == reference.ordered_idx_
        assert_allclose(pruner.predict_proba(X), reference.predict_proba(X))


def _make_ensemble(kind):
    if kind == "rf":
        return RandomForestClassifier(n_estimators=5, random_state=0)
    if kind == "et":
        return ExtraTreesClassifier(n_estimators=5, random_state=0)
    if kind == "bagging":
        return BaggingClassifier(n_estimators=5, random_state=0)
    if kind == "adaboost":
        return AdaBoostClassifier(n_estimators=5, random_state=0)
    if kind == "voting":
        return VotingClassifier(
            estimators=[
                ("dt1", DecisionTreeClassifier(max_depth=2, random_state=0)),
                ("dt2", DecisionTreeClassifier(max_depth=3, random_state=1)),
                ("lr", LogisticRegression(max_iter=500)),
            ],
            voting="soft",
        )
    raise ValueError(kind)


@pytest.mark.parametrize("kind", ["rf", "et", "bagging", "adaboost", "voting"])
def test_build_pred_matrix_returns_valid_class_indices(iris_data, kind):
    X, y = iris_data
    sample = X[[0, 50, 100]]

    for _, labels in label_variants(y):
        base = _make_ensemble(kind).fit(X, labels)
        pruner = EnsemblePruningClassifier(
            base_ensemble=base,
            criteria="max_voted",
            pruning_rate=0.6,
        ).fit(X, labels)

        pred_matrix = pruner.build_pred_matrix(sample)

        assert pred_matrix.shape == (pruner.n_estimators_, len(sample))
        assert np.issubdtype(pred_matrix.dtype, np.integer)
        assert np.all((pred_matrix >= 0) & (pred_matrix < pruner.n_classes_))

        expected = np.array(
            [
                np.argmax(base.estimators_[idx].predict_proba(sample), axis=1)
                for idx in pruner.ordered_idx_
            ]
        )
        assert_array_equal(pred_matrix, expected)


def test_encoded_ensemble_with_single_class_bootstrap_estimator():
    """Ensure a bootstrap estimator missing a class is not mis-mapped as original labels."""

    class _DummyBaseEstimator:
        def __init__(self, classes_, constant_pred):
            self.classes_ = np.asarray(classes_)
            self._pred = constant_pred

        def predict(self, X):
            return np.full(X.shape[0], self._pred, dtype=int)

        def predict_proba(self, X):
            proba = np.zeros((X.shape[0], 2), dtype=float)
            proba[:, self._pred] = 1.0
            return proba

    class _DummyEncodedEnsemble(ClassifierMixin, BaseEstimator):
        def __init__(self):
            # Original labels are [1, 2], so encoded index 1 means original label 2.
            self.classes_ = np.array([1, 2])
            # Estimator 0 saw both encoded classes [0, 1]; estimator 1 only saw encoded class [1].
            self.estimators_ = [
                _DummyBaseEstimator([0, 1], constant_pred=0),
                _DummyBaseEstimator([1], constant_pred=1),
            ]

        def fit(self, X, y):
            return self

    X = np.array([[0.0], [1.0], [2.0]])
    y = np.array([1, 2, 2])
    pruner = EnsemblePruningClassifier(
        base_ensemble=_DummyEncodedEnsemble(),
        criteria="max_voted",
    ).fit(X, y)

    pred_matrix = pruner.build_pred_matrix(X)
    # Estimator 1 predicts encoded index 1 (original label 2), NOT index 0 (original label 1).
    # Since y has two 2s and one 1, estimator 1 should be ranked first.
    assert pruner.ordered_idx_[0] == 1
    assert_array_equal(pred_matrix[0], np.array([1, 1, 1]))
    assert_array_equal(pred_matrix[1], np.array([0, 0, 0]))


def test_pred_max_voted_and_state_return_original_class_labels(iris_data):
    X, y = iris_data
    y_str = np.array(["setosa", "versicolor", "virginica"])[y]
    base = RandomForestClassifier(n_estimators=5, random_state=0).fit(X, y_str)
    pruner = EnsemblePruningClassifier(
        base_ensemble=base,
        criteria="max_voted",
    ).fit(X, y_str)

    state = PruningStateMaxVoted()
    state.start(pruner, X, y_str)

    y_pred_candidate = state.pred_max_voted(0, state.pred_matrix_)
    assert set(np.unique(y_pred_candidate)).issubset(set(base.classes_))

    state.update(0, 1.0)
    y_pred_state = state.pred_max_voted_state()
    assert_array_equal(y_pred_state, y_pred_candidate)


def test_fit_rejects_unseen_labels_and_allows_subset_of_classes(iris_data):
    X, y = iris_data
    y_str = np.array(["setosa", "versicolor", "virginica"])[y]
    base = RandomForestClassifier(n_estimators=5, random_state=0).fit(X, y_str)

    # Subset of classes (e.g., a validation split missing one class) must work.
    subset_mask = y_str != "virginica"
    pruner = EnsemblePruningClassifier(
        base_ensemble=base,
        criteria="max_voted",
    ).fit(X[subset_mask], y_str[subset_mask])
    assert pruner.use_n_estimators_ >= 1

    # Unseen label must raise ValueError.
    y_bad = y_str.copy()
    y_bad[0] = "unknown_species"
    with pytest.raises(ValueError, match="not present in base_ensemble.classes_"):
        EnsemblePruningClassifier(
            base_ensemble=base,
            criteria="max_voted",
        ).fit(X, y_bad)
