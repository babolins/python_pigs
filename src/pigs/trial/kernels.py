"""Compiled trial-wavefunction kernels (kernel-factory pattern).

The two kernels, with the signatures of :class:`~pigs.trial.base.CustomTrial`::

    log_ratio(x_end, u_end, p, xp, up, species, params, work) -> float
    kinetic_local(x_end, u_end, lam, B, species, params) -> float

``log_ratio`` runs on every proposal that moves an end bead, so it never allocates
(``work`` is caller-owned scratch of length d). ``kinetic_local`` runs once per
measurement and allocates its O(N) gradient buffers. For a
:class:`~pigs.trial.base.TrialWavefunction` both are assembled from its combined term
kernels; a :class:`~pigs.trial.base.CustomTrial` supplies them itself.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import NamedTuple

import numpy as np
from numba import njit

from pigs._errmodel import numpy_error_model
from pigs.boundary import BoundaryKernels
from pigs.trial.base import CustomTrial, TrialWavefunction


@njit(nogil=True)
def _norm_sq(v: np.ndarray) -> float:
    s = 0.0
    for a in range(v.shape[0]):
        s += v[a] * v[a]
    return s


class TrialKernels(NamedTuple):
    """Compiled trial kernels (signatures in the module docstring)."""

    log_ratio: Callable
    kinetic_local: Callable


def make_trial_kernels(
    trial: TrialWavefunction | CustomTrial, boundary: BoundaryKernels
) -> TrialKernels:
    """Build the kernels of ``trial``; ``boundary`` supplies the minimum-image
    ``displacement`` for pair terms.

    A :class:`CustomTrial` returns its own kernels. Otherwise, with ``F = ln Psi``,
    ``log_ratio`` is the change of ``F`` when particle ``p`` moves, and::

        kinetic_local = sum_i [ -lam_i (L_x,i + |G_x,i|^2) - B_i (L_u,i + |G_u,i|^2) ]

    where ``G`` and ``L`` are the gradients and (Laplace-Beltrami) Laplacians of ``F``
    from the term derivatives, each pair visited once (``i < j``). Terms of a particle
    with ``lam_i == 0`` (or ``B_i == 0``) are skipped.
    """
    if isinstance(trial, CustomTrial):
        return TrialKernels(
            numpy_error_model(trial.log_ratio), numpy_error_model(trial.kinetic_local)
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
    def kinetic_local(
        x_end: np.ndarray,
        u_end: np.ndarray,
        lam: np.ndarray,
        B: np.ndarray,
        species: np.ndarray,
        params: object,
    ) -> float:
        n = x_end.shape[0]
        d = x_end.shape[1]
        k = u_end.shape[1]
        gx = np.zeros((n, d))
        gu = np.zeros((n, k))
        lx = np.zeros(n)
        lu = np.zeros(n)
        sx = np.zeros(d)
        su = np.zeros(k)
        for i in range(n):
            sx[:] = 0.0
            su[:] = 0.0
            ax, au = one_body_derivs(x_end[i], u_end[i], i, species[i], params, sx, su)
            gx[i] += sx
            gu[i] += su
            lx[i] += ax
            lu[i] += au
        if has_pair:
            dr = np.zeros(d)
            g_dr = np.zeros(d)
            g_ui = np.zeros(k)
            g_uj = np.zeros(k)
            for i in range(n):
                for j in range(i + 1, n):
                    g_dr[:] = 0.0
                    g_ui[:] = 0.0
                    g_uj[:] = 0.0
                    displacement(x_end[i], x_end[j], dr)
                    si, sj = species[i], species[j]
                    ax, ai, aj = pair_derivs(
                        dr, u_end[i], u_end[j], i, j, si, sj, params, g_dr, g_ui, g_uj
                    )
                    gx[i] += g_dr
                    gx[j] -= g_dr
                    gu[i] += g_ui
                    gu[j] += g_uj
                    lx[i] += ax
                    lx[j] += ax
                    lu[i] += ai
                    lu[j] += aj
        total = 0.0
        for i in range(n):
            if lam[i] != 0.0:
                total -= lam[i] * (lx[i] + _norm_sq(gx[i]))
            if B[i] != 0.0:
                total -= B[i] * (lu[i] + _norm_sq(gu[i]))
        return total

    return TrialKernels(log_ratio, kinetic_local)
