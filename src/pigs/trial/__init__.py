"""Trial wavefunctions (they act only at the two path ends). See ARCHITECTURE.md §6.3."""

from pigs.trial.base import ConstantTrial, ProductTrial, TrialWavefunction
from pigs.trial.library import ExponentialTrial, FieldAlignedRotorTrial, GaussianTrial

__all__ = [
    "ConstantTrial",
    "ExponentialTrial",
    "FieldAlignedRotorTrial",
    "GaussianTrial",
    "ProductTrial",
    "TrialWavefunction",
]
