"""Ensemble pruning meta-estimator for scikit-learn."""

# Author: Christian Messina <18116826+christian5011@users.noreply.github.com>
# License: BSD-3-Clause

__version__ = '0.1.0'

from .ensemblepruning import EnsemblePruningClassifier
from .pruning_state import PruningState

__all__ = [
    'EnsemblePruningClassifier',
    'PruningState',
    '__version__'
]