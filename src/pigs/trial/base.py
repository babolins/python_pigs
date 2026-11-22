"""Trial wavefunction interface.

User functions must be ``@numba.njit``-compilable::

    log_ratio(x_end, u_end, p, xp, up, params) -> float
        ln Psi(new) - ln Psi(old) when particle p at an end slice moves from
        (x_end[p], u_end[p]) to (xp, up); x_end/u_end hold the whole end slice.

    kinetic_local(x_end, u_end, lam, B, params) -> float
        sum_i (-lam_i nabla_i^2 + B_i L_i^2) Psi / Psi at one end slice.

The library adds the potential at the end slice (from the energy cache) to form the local
energy, and owns the mixed-estimator convention (legacy A5).
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any, NamedTuple


class TrialKernels(NamedTuple):
    """Compiled trial-wavefunction kernels."""

    log_ratio: Callable
    kinetic_local: Callable


class TrialWavefunction:
    """Trial wavefunction from user ``@njit`` functions.

    Parameters
    ----------
    log_ratio, kinetic_local
        See module docstring.
    params
        Runtime parameters passed to both functions.
    """

    def __init__(self, log_ratio: Callable, kinetic_local: Callable, params: Any = None) -> None:
        raise NotImplementedError

    def build_kernels(self) -> TrialKernels:
        """Return the compiled kernels."""
        raise NotImplementedError


class ConstantTrial(TrialWavefunction):
    """``Psi_T = 1`` (log ratio 0, local kinetic 0)."""

    def __init__(self) -> None:
        raise NotImplementedError


class ProductTrial(TrialWavefunction):
    """Product of identical one-body factors, ``ln Psi = sum_i f(x_i, u_i)``.

    Parameters
    ----------
    log_phi
        ``@njit`` ``(x, u, params) -> float``: ``f`` for one particle.
    kinetic_one_body
        ``@njit`` ``(x, u, lam, B, params) -> float``: ``(-lam nabla^2 + B L^2) phi / phi``
        for one particle.
    params
        Runtime parameters.
    """

    def __init__(self, log_phi: Callable, kinetic_one_body: Callable, params: Any = None) -> None:
        raise NotImplementedError
