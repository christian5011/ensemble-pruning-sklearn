"""Ensemble pruning meta-estimator."""

# Author: Christian Messina <18116826+christian5011@users.noreply.github.com>
# License: BSD-3-Clause

import numbers

import numpy as np

from sklearn.base import ClassifierMixin, BaseEstimator
from sklearn.exceptions import NotFittedError
from sklearn.utils import check_X_y
from sklearn.utils.validation import check_is_fitted, check_array
from sklearn.metrics import accuracy_score

from ensemble_pruning.pruning_state import PruningState


__all__ = ["EnsemblePruningClassifier"]


def _pred_max_proba(proba_matrix, classes, idx_estimators=None):
    """Predict the class with max probability."""
    if idx_estimators is not None:  # If idx passed take the selected ones
        y_proba = np.take(proba_matrix, idx_estimators, axis=0)  # (n_estimators, n_samples, n_classes)
    else:  # Else take all the probas
        y_proba = proba_matrix

    # Avg the probability per estimator
    y_proba_avg = np.mean(y_proba, axis=0)  # (n_samples, n_classes)

    # Predict the class with the max avg probability
    y_pred = classes.take((np.argmax(y_proba_avg, axis=1)), axis=0)  # (n_samples)

    return y_pred


def _validate_pruning_rate(pruning_rate):
    """Validate pruning_rate is None or a finite real number in (0, 1]."""
    if pruning_rate is None:
        return None
    if isinstance(pruning_rate, (bool, np.bool_)) or not isinstance(
        pruning_rate, numbers.Real
    ):
        raise ValueError(
            "pruning_rate must be a real number in (0, 1] or None, got {!r}."
            .format(pruning_rate)
        )
    rate = float(pruning_rate)
    if not np.isfinite(rate) or rate <= 0.0 or rate > 1.0:
        raise ValueError(
            "pruning_rate must be in (0, 1] or None, got {!r}."
            .format(pruning_rate)
        )
    return rate


def _is_integer_code_array(values, n_classes):
    """Return True if values are integer class indices in [0, n_classes)."""
    values = np.asarray(values)
    if values.size == 0:
        return True
    if not np.issubdtype(values.dtype, np.number):
        return False
    int_values = values.astype(int)
    return bool(
        np.all(values == int_values)
        and np.all((int_values >= 0) & (int_values < n_classes))
    )


def _detect_prediction_encoding(estimators, label_to_index):
    """Detect whether base estimators output original labels or class indices.

    Some scikit-learn ensembles (e.g., RandomForestClassifier, BaggingClassifier,
    VotingClassifier) fit base estimators on integer-encoded targets ``0..C-1``,
    while others (e.g., AdaBoostClassifier) fit them on original labels.
    Inspecting the union of ``classes_`` across all base estimators avoids
    ambiguity when a single bootstrap estimator only sees a subset of classes.

    Returns
    -------
    mode : {"labels", "indices", "auto"}
        - ``"labels"``: base estimators predict original labels from ``classes_``.
        - ``"indices"``: base estimators predict integer indices in ``[0, C)``.
        - ``"auto"``: no base estimator exposes ``classes_``; infer per call.
    """
    all_base_classes = []
    for estimator in estimators:
        est_classes = getattr(estimator, "classes_", None)
        if est_classes is not None:
            all_base_classes.extend(np.asarray(est_classes).tolist())

    if not all_base_classes:
        return "auto"

    if all(label in label_to_index for label in all_base_classes):
        return "labels"

    if _is_integer_code_array(all_base_classes, len(label_to_index)):
        return "indices"

    raise ValueError(
        "Base estimator classes_ could not be mapped to base_ensemble.classes_."
    )


class EnsemblePruningClassifier(ClassifierMixin, BaseEstimator):
    """An Ensemble Pruning classifier.

    An Ensemble Pruning classifier is an ensemble meta-estimator that
    selects from a set of already fitted estimators coming from an ensemble,
    a subset to optimize the prediction.
    The fit process reorders the base estimators of the ensemble
    using a given criteria. Then it selects from the reordered sequence the first n
    estimators for prediction where n is chosen based on the performance of
    the subensemble on the pruning (validation) set.

    Parameters
    ----------
    base_ensemble : object
       An already-fitted base ensemble estimator exposing ``estimators_``
       and ``classes_``.

    criteria : string or object, optional (default="max_proba")
       The selected criteria to use when ``fit`` is performed.

       - If "max_proba", then use the maximum probability criteria.
       - If "max_voted", then use the maximum voted criteria (ranks by majority
         vote; prediction still averages probabilities).
       - If "complement", then use the complementary criteria.
       - If "uwa", then use the Uncertainty Weighted Accuracy (UWA) metric.
       - If object, then check the if the object is a subclass of PruningState object, and use it.

    pruning_rate : float or None, optional (default=None)
       Fraction of base estimators to retain, in ``(0, 1]``. When set,
       ``max(1, int(n_estimators_ * pruning_rate))`` estimators are kept.
       If None, the number of estimators used when predicting is chosen
       automatically during ``fit``.

    Attributes
    ----------
    estimators_ : list of classifiers
       The collection of fitted sub-estimators.

    n_estimators_ : int
       The total number of fitted sub-estimators.

    classes_ : array of shape = [n_classes]
       The classes labels.

    n_classes_ : int
       The number of classes.

    n_features_in_ : int
       The number of features seen during ``fit``.

    use_n_estimators_ : int
       The number of estimators used to predict.

    ordered_idx_ : array of shape = [n_estimators]
       The list of the ordered indexes from the base ensemble.

    """
    def __init__(self,
                 base_ensemble,
                 criteria="max_proba",
                 pruning_rate=None):

        self.base_ensemble = base_ensemble
        self.criteria = criteria
        self.pruning_rate = pruning_rate

    def _swap_index(self, i, j):
        """Swap two indexes from the ordered_idx_ attribute."""
        aux = self.ordered_idx_[i]
        self.ordered_idx_[i] = self.ordered_idx_[j]
        self.ordered_idx_[j] = aux

    def _encode_predictions(self, preds):
        """Convert a base estimator's predictions into integer class indices."""
        preds = np.asarray(preds)
        mode = self._pred_encoding_

        if mode == "auto":
            mode = (
                "labels"
                if all(p in self._label_to_index_ for p in preds)
                else "indices"
            )

        if mode == "labels":
            try:
                return np.fromiter(
                    (self._label_to_index_[p] for p in preds),
                    dtype=int,
                    count=preds.shape[0],
                )
            except KeyError as exc:
                raise ValueError(
                    "Base estimator predicted unknown class {!r} not in "
                    "classes_.".format(exc.args[0])
                ) from exc

        if not _is_integer_code_array(preds, self.n_classes_):
            raise ValueError(
                "Base estimator produced class indices outside [0, {})."
                .format(self.n_classes_)
            )
        return preds.astype(int)

    def build_pred_matrix(self, X, n_estims=None):
        """Build a prediction matrix.

        Parameters
        ----------
        X : array-like, shape = [n_samples, n_features]
            The input samples.

        n_estims : int or None, optional (default=None)
            The number of estimators to build the prediction matrix.
            If None, then the matrix will be build with all the estimators.

        Returns
        -------
        pred_matrix : array of shape = [n_estimators, n_samples]
            The predicted class indices (0 to n_classes_ - 1) for each estimator.
        """
        if n_estims is None:  # If not passed, predict for all estimators
            n_estims = self.n_estimators_
        else:
            n_estims = self._validate_n_estims(n_estims)

        n_samples = X.shape[0]
        pred_matrix = np.empty((n_estims, n_samples), dtype=int)
        for i in range(n_estims):
            preds = self.estimators_[self.ordered_idx_[i]].predict(X)
            pred_matrix[i] = self._encode_predictions(preds)

        return pred_matrix

    def build_prob_matrix(self, X, n_estims=None):
        """Build a probability matrix.

        Parameters
        ----------
        X : array-like, shape = [n_samples, n_features]
            The input samples.

        n_estims : int or None, optional (default=None)
            The number of estimators to build the probability matrix.
            If None, then the matrix will be build with all the estimators.

        Returns
        -------
        prob_matrix : array of shape = [n_estimators, n_samples, n_classes]
            The probability for each class for each estimator.
        """
        if n_estims is None:  # If not passed, predict for all estimators
            n_estims = self.n_estimators_
        else:
            n_estims = self._validate_n_estims(n_estims)

        n_samples = X.shape[0]

        prob_matrix = np.empty((n_estims, n_samples, self.n_classes_))

        estimators_list = self.estimators_  # Get all estimators
        for i in range(n_estims):
            prob_matrix[i] = estimators_list[self.ordered_idx_[i]].predict_proba(X)  # Array (n_samples, n_classes)

        return prob_matrix

    def fit(self, X, y):
        """Fit estimator.

        Parameters
        ----------
        X : array-like, shape = [n_samples, n_features]
            The training input samples.

        y : array-like, shape = [n_samples]
            The target class labels.

        Returns
        -------
        self : object
            Returns self.
        """
        # Convert data
        X, y = check_X_y(X, y, accept_sparse=['csr', 'csc'])

        try:
            check_is_fitted(
                self.base_ensemble,
                attributes=["estimators_", "classes_"],
            )
        except (NotFittedError, TypeError) as exc:
            raise NotFittedError(
                "base_ensemble must be a fitted classifier ensemble exposing "
                "'estimators_' and 'classes_'. Fit base_ensemble before "
                "fitting EnsemblePruningClassifier."
            ) from exc

        pruning_rate = _validate_pruning_rate(self.pruning_rate)

        self.estimators_ = list(self.base_ensemble.estimators_)
        self.n_estimators_ = len(self.estimators_)
        if self.n_estimators_ < 1:
            raise ValueError(
                "base_ensemble must contain at least one fitted estimator."
            )
        self.classes_ = np.asarray(self.base_ensemble.classes_)
        self.n_classes_ = len(self.classes_)
        self.n_features_in_ = X.shape[1]

        known_classes = set(self.classes_.tolist())
        unknown_labels = [label for label in np.unique(y).tolist() if label not in known_classes]
        if unknown_labels:
            raise ValueError(
                "y contains labels {!r} that are not present in "
                "base_ensemble.classes_.".format(unknown_labels)
            )

        self._label_to_index_ = {
            label: idx for idx, label in enumerate(self.classes_)
        }
        self._pred_encoding_ = _detect_prediction_encoding(
            self.estimators_, self._label_to_index_
        )

        self.ordered_idx_ = list(range(self.n_estimators_))  # Init ordered idx list

        state = PruningState.build(self.criteria)  # Init state
        state.start(self, X, y)  # Start state

        pruning_n_estimators = self.n_estimators_
        if pruning_rate is not None:
            pruning_n_estimators = max(1, int(self.n_estimators_ * pruning_rate))

        for i in range(self.n_estimators_):  # Iterate

            if i == pruning_n_estimators:
                # Stop reordering estimators
                break

            scores = []  # Reset the scores
            for j in range(self.n_estimators_ - i):  # Iterate trough the rest of the elements
                # Get the partial score
                score = state.partial_score(self.ordered_idx_[i+j])
                scores.append(score)  # Save the score

            best_score = max(scores)  # Take the best score
            best = scores.index(best_score)  # Take the best score index

            self._swap_index(i, best+i)  # Swap the next index with the best estimator
            state.update(self.ordered_idx_[i], best_score)  # Update state

        # Set the use n estimators for prediction
        if self.pruning_rate is None:
            # Set the use n estimators based on accuracy
            self.use_n_estimators_ = state.get_best_n_estimators()
        else:
            # Set the use n estimators for the selected pruning rate
            self.use_n_estimators_ = pruning_n_estimators

        return self

    def predict(self, X):
        """Predict class for X.

        The predicted class of an input sample is computed as the class with
        the highest mean predicted probability.

        Parameters
        ----------
        X : array-like, shape = [n_samples, n_features]
            The input samples.

        Returns
        -------
        y : array of shape = [n_samples]
            The predicted classes.
        """
        return self.predict_n_estims(X)

    def predict_n_estims(self, X, n_estims=None):
        """Predict class for X, with the indicated number of estimators.

        The predicted class of an input sample is computed as the class with
        the highest mean predicted probability.

        Parameters
        ----------
        X : array-like, shape = [n_samples, n_features]
            The input samples.

        n_estims : int or None, optional (default=None)
            The number of estimators used to predict.
            If None, then it predicts with ``use_n_estimators_`` (the subset
            selected during ``fit``).

        Returns
        -------
        y : array of shape = [n_samples]
            The predicted classes.
        """
        predicted_proba = self.predict_proba_n_estims(X, n_estims)
        return self.classes_.take((np.argmax(predicted_proba, axis=1)), axis=0)

    def predict_proba(self, X):
        """Predict class probabilities for X.

        The predicted class probabilities of an input sample is computed as
        the mean predicted class probabilities of the base estimators in the
        ensemble.

        Parameters
        ----------
        X : array-like, shape = [n_samples, n_features]
            The input samples.

        Returns
        -------
        p : array of shape = [n_samples, n_classes]
            The class probabilities of the input samples. The order of the
            classes corresponds to that in the attribute `classes_`.
        """
        return self.predict_proba_n_estims(X)

    def _check_n_features(self, X):
        """Validate that X has the same number of features seen during fit."""
        if self.n_features_in_ != X.shape[1]:
            raise ValueError(
                "Number of features of the model must "
                "match the input. Model n_features_in_ is {0} and "
                "input n_features is {1}."
                "".format(self.n_features_in_, X.shape[1])
            )

    def _validate_n_estims(self, n_estims):
        """Validate that n_estims is an integer in [1, n_estimators_]."""
        if isinstance(n_estims, (bool, np.bool_)) or not isinstance(
            n_estims, numbers.Integral
        ):
            raise ValueError(
                "n_estims must be an integer in [1, {}], got {!r}."
                .format(self.n_estimators_, n_estims)
            )
        n_estims = int(n_estims)
        if n_estims < 1 or n_estims > self.n_estimators_:
            raise ValueError(
                "n_estims must be an integer in [1, {}], got {!r}."
                .format(self.n_estimators_, n_estims)
            )
        return n_estims

    def predict_proba_n_estims(self, X, n_estims=None):
        """Predict class probabilities for X, with the indicated number of estimators.

        The predicted class probabilities of an input sample is computed as
        the mean predicted class probabilities of the base estimators in the
        ensemble.

        Parameters
        ----------
        X : array-like, shape = [n_samples, n_features]
            The input samples.

        n_estims : int or None, optional (default=None)
            The number of estimators used to predict.
            If None, then it predicts with ``use_n_estimators_`` (the subset
            selected during ``fit``).

        Returns
        -------
        p : array of shape = [n_samples, n_classes]
            The class probabilities of the input samples. The order of the
            classes corresponds to that in the attribute `classes_`.
        """
        check_is_fitted(self, "use_n_estimators_")

        # Check data
        X = check_array(X, accept_sparse=['csr', 'csc'])
        self._check_n_features(X)

        if n_estims is None:  # If n_estims not passed use the internal selected value
            n_estims = self.use_n_estimators_
        else:
            n_estims = self._validate_n_estims(n_estims)

        prob_matrix = self.build_prob_matrix(X, n_estims=n_estims)  # (n_estims, n_samples, n_classes)
        # Reduce
        y_proba = np.mean(prob_matrix, axis=0)  # (n_samples, n_classes)

        return y_proba

    def check_error_performance(self, X, y):
        """Check the prediction error for each subset of estimators.

        Parameters
        ----------
        X : array-like, shape = [n_samples, n_features]
            The input samples.

        y : array-like, shape = [n_samples]
            The target class labels.

        Returns
        -------
        errors : list of float, length = n_estimators_
            The prediction error for each number of used estimators.

        Notes
        -----
        When ``pruning_rate`` was set during ``fit``, greedy ranking stopped
        after ``use_n_estimators_`` estimators, so positions beyond
        ``use_n_estimators_`` in ``ordered_idx_`` are not ranked.
        """
        check_is_fitted(self, "use_n_estimators_")

        X, y = check_X_y(X, y, accept_sparse=['csr', 'csc'])
        self._check_n_features(X)

        errors = []
        prob_matrix = self.build_prob_matrix(X)

        for i in range(self.n_estimators_):  # Iterate
            y_pred = _pred_max_proba(prob_matrix, self.classes_, list(range(i+1)))
            score = accuracy_score(y, y_pred)  # Test the arranged estimators with the new estimator
            errors.append(1 - score)  # Save the error

        return errors
