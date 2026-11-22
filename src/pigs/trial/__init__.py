"""Trial wavefunctions (they act only at the two path ends). See ARCHITECTURE.md §6.3."""

from pigs.trial.base import ConstantTrial, CustomTrial, TrialWavefunction
from pigs.trial.kernels import TrialKernels, make_trial_kernels
from pigs.trial.library import ExponentialTrial, FieldAlignedRotorTrial, GaussianTrial

__all__ = [
    "ConstantTrial",
    "CustomTrial",
    "ExponentialTrial",
    "FieldAlignedRotorTrial",
    "GaussianTrial",
    "TrialKernels",
    "TrialWavefunction",
    "make_trial_kernels",
]
