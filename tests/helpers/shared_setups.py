"""Compiled setups shared by several test modules.

A setup is built once per process (``functools.cache``) and every test starts it from a
fresh path with :func:`helpers.harness.reset_path`, passing the runtime parameters it needs
explicitly, so no test sees another's state.
"""

from functools import cache

import numpy as np

import pigs
from helpers.harness import MoveSetup, move_sampler, move_setup
from pigs.action import PrimitiveAction

# One particle in a 1D harmonic trap with a Gaussian trial: trap constant K, trial alpha
# and the move scale are runtime values; M = 17 slices, tau = BETA / 16 = 0.125.
BETA = 2.0
LAM = 0.5
K = 1.0
M_B = 17
ZERO_PATH = (np.zeros((1, 1)), np.zeros((1, 0)))


@cache
def bisection_setup(levels: int):
    """``(MoveSetup, sampler)`` of ``Bisection("translation", levels)`` on the oscillator
    above, on the C++ engine. Start a test from
    ``reset_path(setup, ..., trial_params=..., potential_params=...)``:
    ``GaussianTrial(alpha).params`` and ``HarmonicTrap(k).params``. With ``k = 0`` and
    ``alpha = 0`` the particle is free and the trial ratio is exactly 1."""
    system = pigs.System(1, translation=pigs.Translation(1, LAM))
    setup = move_setup(
        system,
        pigs.TimeGrid(BETA, M_B),
        pigs.HarmonicTrap(K),
        pigs.GaussianTrial(0.5),
        PrimitiveAction(),
        pigs.Bisection("translation", levels=levels),
        initial=ZERO_PATH,
    )
    assert isinstance(setup, MoveSetup)
    return setup, move_sampler(setup)
