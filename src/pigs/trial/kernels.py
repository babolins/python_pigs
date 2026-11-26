"""Compiled trial-wavefunction kernels (kernel-factory pattern), exported to the C++ engine
by :mod:`pigs._plugins`.

``log_ratio(x_end, u_end, p, xp, up, species, params, work) -> float`` runs on every proposal
that moves an end bead, so it never allocates (``work`` is caller-owned scratch of length d).
A :class:`~pigs.trial.base.TrialWavefunction` also has ``derivs`` (below), from which the C++
engine assembles the kinetic term; a :class:`~pigs.trial.base.CustomTrial` supplies
``log_ratio`` and ``kinetic_local(x_end, u_end, lam, B, species, params) -> float`` itself.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import NamedTuple

import numpy as np
from numba import njit

from pigs._errmodel import numpy_error_model
from pigs.boundary import BoundaryKernels
from pigs.trial.base import CustomTrial, TrialWavefunction


class TrialKernels(NamedTuple):
    """Compiled trial kernels (signatures in the module docstring); ``derivs`` is ``None`` for
    a :class:`~pigs.trial.base.CustomTrial` and ``kinetic_local`` for a
    :class:`~pigs.trial.base.TrialWavefunction`."""

    log_ratio: Callable
    derivs: Callable | None
    kinetic_local: Callable | None


def make_trial_kernels(
    trial: TrialWavefunction | CustomTrial, boundary: BoundaryKernels
) -> TrialKernels:
    """Build the kernels of ``trial``; ``boundary`` supplies the minimum-image
    ``displacement`` for pair terms.

    A :class:`CustomTrial` returns its own kernels. Otherwise, with ``F = ln Psi``,
    ``log_ratio`` is the change of ``F`` when particle ``p`` moves, and::

        derivs(x_end, u_end, species, params, grad_x, grad_u, lap_x, lap_u) -> None

    ADDS the gradients (``(N, d)``, ``(N, w)`` tangential) and the Laplacians (``(N,)``,
    Laplace-Beltrami for ``u``) of ``F`` into the caller's arrays, each pair visited once
    (``i < j``). The engine combines them into ``kinetic_local`` (``pigs/abi.h``).
    """
    if isinstance(trial, CustomTrial):
        return TrialKernels(
            numpy_error_model(trial.log_ratio), None, numpy_error_model(trial.kinetic_local)
        )

    one_body = trial.one_body
    one_body_derivs = trial.one_body_derivs
    pair = trial.pair
    pair_derivs = trial.pair_derivs
    displacement = boundary.displacement
    has_pair = trial.has_pair

    @njit(nogil=True)
    def log_ratio(
        x_end: np.ndarray,
        u_end: np.ndarray,
        p: int,
        xp: np.ndarray,
        up: np.ndarray,
        species: np.ndarray,
        params: object,
        work: np.ndarray,
    ) -> float:
        sp = species[p]
        total = one_body(xp, up, p, sp, params) - one_body(x_end[p], u_end[p], p, sp, params)
        if has_pair:
            for j in range(x_end.shape[0]):
                if j == p:
                    continue
                sj = species[j]
                displacement(xp, x_end[j], work)
                total += pair(work, up, u_end[j], p, j, sp, sj, params)
                displacement(x_end[p], x_end[j], work)
                total -= pair(work, u_end[p], u_end[j], p, j, sp, sj, params)
        return total

    @njit(nogil=True)
    def derivs(
        x_end: np.ndarray,
        u_end: np.ndarray,
        species: np.ndarray,
        params: object,
        grad_x: np.ndarray,
        grad_u: np.ndarray,
        lap_x: np.ndarray,
        lap_u: np.ndarray,
    ) -> None:
        n = x_end.shape[0]
        for i in range(n):
            ax, au = one_body_derivs(
                x_end[i], u_end[i], i, species[i], params, grad_x[i], grad_u[i]
            )
            lap_x[i] += ax
            lap_u[i] += au
        if has_pair:
            dr = np.zeros(x_end.shape[1])
            g_dr = np.zeros(x_end.shape[1])
            for i in range(n):
                for j in range(i + 1, n):
                    g_dr[:] = 0.0
                    displacement(x_end[i], x_end[j], dr)
                    ax, ai, aj = pair_derivs(
                        dr, u_end[i], u_end[j], i, j, species[i], species[j], params,
                        g_dr, grad_u[i], grad_u[j],
                    )  # fmt: skip
                    grad_x[i] += g_dr
                    grad_x[j] -= g_dr
                    lap_x[i] += ax
                    lap_x[j] += ax
                    lap_u[i] += ai
                    lap_u[j] += aj

    return TrialKernels(log_ratio, derivs, None)
