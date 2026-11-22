"""Contract checkers for user-supplied components. Run these once when you write a new
potential or trial wavefunction; the simulation itself does not re-check them."""

from __future__ import annotations

import numpy as np

from pigs.potentials.base import Potential
from pigs.system import System
from pigs.trial.base import TrialWavefunction


def check_potential(
    potential: Potential, system: System, rng: np.random.Generator, *, n_trials: int = 100
) -> None:
    """Raise ``AssertionError`` unless the pair term is symmetric under ``i <-> j`` and
    every value is finite, on random configurations."""
    raise NotImplementedError


def check_trial(
    trial: TrialWavefunction,
    system: System,
    rng: np.random.Generator,
    *,
    n_trials: int = 100,
    h: float = 1e-4,
    rtol: float = 1e-4,
) -> None:
    """Raise ``AssertionError`` unless ``kinetic_local`` agrees with a finite-difference
    Laplacian of ``ln Psi`` built from ``log_ratio``, on random configurations."""
    raise NotImplementedError
