"""Tests for PruningStateUWA initialization and UWA scoring formula."""

import numpy as np
import pytest
from numpy.testing import assert_allclose
from sklearn.base import BaseEstimator, ClassifierMixin

from ensemble_pruning import EnsemblePruningClassifier
from ensemble_pruning.pruning_state import PruningStateUWA


def test_uwa_init_initializes_full_superclass_chain():
    state = PruningStateUWA()

    # From PruningState
    assert state.n_samples_ is None
    assert state.classes_ is None
    assert state.state_ is None
    assert state.scores_ is None
    # From PruningStateProba (previously skipped)
    assert state.prob_matrix_ is None
    # From PruningStateComplementary (previously skipped)
    assert state.hits_ is None
    assert state.hit_matrix_ is None
    # From PruningStateUWA
    assert state.idx_ensemble_ is None
    assert state.NT_ is None
    assert state.NF_ is None


def test_uwa_partial_score_matches_hand_calculated_formula():
    """Verify NT_, NF_, and all four UWA branches (tf, ff, tt, ft)."""

    class _FixedProbaEstimator:
        def __init__(self, p_class0):
            self.classes_ = np.array([0, 1])
            p0 = np.asarray(p_class0, dtype=float)
            self._proba = np.column_stack([p0, 1.0 - p0])

        def predict_proba(self, X):
            return self._proba

        def predict(self, X):
            return np.argmax(self._proba, axis=1)

    class _DummyEnsemble(ClassifierMixin, BaseEstimator):
        def __init__(self, estimators):
            self.classes_ = np.array([0, 1])
            self.estimators_ = estimators

        def fit(self, X, y):
            return self

    # 4 samples, all true class 0.
    X = np.zeros((4, 1))
    y = np.array([0, 0, 0, 0])

    # First 3 estimators form the current sub-ensemble:
    #   sample 0, 1: 1/3 correct -> NT=1/3, NF=2/3, avg P(class 0)=0.8/3 < 0.5 -> hits_=0
    #   sample 2, 3: 2/3 correct -> NT=2/3, NF=1/3, avg P(class 0)=1.9/3 > 0.5 -> hits_=1
    estimators = [
        _FixedProbaEstimator([0.6, 0.6, 0.9, 0.9]),  # hits: [1, 1, 1, 1]
        _FixedProbaEstimator([0.1, 0.1, 0.8, 0.8]),  # hits: [0, 0, 1, 1]
        _FixedProbaEstimator([0.1, 0.1, 0.2, 0.2]),  # hits: [0, 0, 0, 0]
        _FixedProbaEstimator([0.9, 0.1, 0.9, 0.1]),  # candidate 3: [tf, ff, tt, ft]
        _FixedProbaEstimator([0.9, 0.9, 0.9, 0.9]),  # candidate 4: [tf, tf, tt, tt]
        _FixedProbaEstimator([0.9, 0.1, 0.1, 0.1]),  # candidate 5: [tf, ff, ft, ft]
    ]

    pruner = EnsemblePruningClassifier(
        base_ensemble=_DummyEnsemble(estimators),
        criteria="uwa",
    )
    pruner.estimators_ = estimators
    pruner.n_estimators_ = len(estimators)
    pruner.classes_ = np.array([0, 1])
    pruner.n_classes_ = 2
    pruner.ordered_idx_ = list(range(len(estimators)))

    state = PruningStateUWA()
    state.start(pruner, X, y)

    # Add estimators 0, 1, 2 to the current sub-ensemble.
    for idx in (0, 1, 2):
        state.update(idx, 0.0)

    assert_allclose(state.hits_, [0.0, 0.0, 1.0, 1.0])
    assert_allclose(state.NT_, [1.0 / 3.0, 1.0 / 3.0, 2.0 / 3.0, 2.0 / 3.0])
    assert_allclose(state.NF_, [2.0 / 3.0, 2.0 / 3.0, 1.0 / 3.0, 1.0 / 3.0])

    # Candidate 3: +NT[0] - NT[1] + NF[2] - NF[3] = 1/3 - 1/3 + 1/3 - 1/3 = 0.0
    assert state.partial_score(3) == pytest.approx(0.0)
    # Candidate 4: +NT[0] + NT[1] + NF[2] + NF[3] = 1/3 + 1/3 + 1/3 + 1/3 = 4/3
    assert state.partial_score(4) == pytest.approx(4.0 / 3.0)
    # Candidate 5: +NT[0] - NT[1] - NF[2] - NF[3] = 1/3 - 1/3 - 1/3 - 1/3 = -2/3
    assert state.partial_score(5) == pytest.approx(-2.0 / 3.0)
