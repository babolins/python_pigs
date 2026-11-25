"""Rigid worldline move: apply one transformation (shift or rotation) to every bead of one
particle. See :class:`RigidMove`."""

from __future__ import annotations

from collections.abc import Callable
from typing import TYPE_CHECKING, Any

import numba as nb
import numpy as np

from pigs.moves.base import (
    ACCEPTS,
    ATTEMPTS,
    COARSE_DOMINATED,
    NEGATIVE_WEIGHTS,
    Move,
    MoveContext,
    random_index,
)

if TYPE_CHECKING:
    from pigs.path import TimeGrid


class RigidMove(Move):
    """Rigid move of a whole worldline.

    ``scale`` is an *absolute* width (a length for translations, an angle in radians for
    rotations), passed unchanged to ``sample_rigid``. It is not tied to ``tau``.

    One attempt (random draws in exactly this order):

    1. ``counts[ATTEMPTS] += 1``. Draw ``p = random_index(rng, N)``, then the transform
       with ``sample_rigid(scale, rng, t)`` into ``scratch.x_transform`` (translation) or
       ``scratch.u_transform`` (rotation).
    2. For every slice ``s = 0..M-1``: ``apply_rigid(t, c[s, p], y[s])`` (``c`` and
       ``y`` as in :class:`~pigs.moves.bisection.Bisection`), then
       ``dv[s] = energy.delta(...)`` with ``pair_out`` row ``pair_rows[s]``, and
       ``v_new[s] = v_slice[s] + dv[s]``.
    3. ``(dlogw, ok) = log_ratio_full(v_slice, v_new, 0, M - 1)``. If ``ok`` is ``False``,
       count a negative weight and reject without drawing.
    4. ``log_A = dlogw`` plus ``trial.log_ratio`` at slice 0 and at slice ``M - 1``. There
       is no kinetic term: ``apply_rigid`` leaves every link unchanged, and a transform
       and its inverse are equally likely (DOF contract 3), so neither the free links nor
       the proposal enter.
    5. Draw ``u = rng.random()``. If ``log(u) < log_A``, ``energy.commit`` every slice with
       its own ``dv[s]`` and ``pair_rows[s]``, and ``counts[ACCEPTS] += 1``.

    The move costs O(N M) per attempt. It is the only move that moves a particle with a
    zero kinetic constant (see :class:`~pigs.dof.DOFKernels`). ``n_stages`` is 0, there
    are no grid constraints, and ``steps_hint`` is ``N`` (one attempt proposes all ``M``
    beads of a particle).
    """

    def build_kernel(self, context: MoveContext) -> Callable:
        dof, energy, trial = context.dof, context.energy, context.trial
        sample_rigid, apply_rigid = dof.sample_rigid, dof.apply_rigid
        delta, commit = energy.delta, energy.commit
        log_ratio_full, log_ratio = context.action.log_ratio_full, trial.log_ratio
        coarse_dominated = context.action.coarse_dominated
        dof_index = context.dof_index
        n_slices = context.grid.n_slices
        last = n_slices - 1

        # Inlined into the schedule's dispatch: a call boundary costs an atomic incref/decref
        # on every array argument, i.e. on every move attempt.
        @nb.njit(nogil=True, inline="always")
        def kernel(state: Any, scratch: Any, rng: Any, scale: float, counts: Any) -> None:
            counts[ATTEMPTS] += 1
            x, u, cache = state.x, state.u, state.cache
            if dof_index == 0:
                c, y, transform = x, scratch.x_path, scratch.x_transform
            else:
                c, y, transform = u, scratch.u_path, scratch.u_transform
            p = random_index(rng, x.shape[1])
            sample_rigid(scale, rng, transform)

            for s in range(n_slices):
                apply_rigid(transform, c[s, p], y[s])
                if dof_index == 0:
                    xp, up = y[s], u[s, p]
                else:
                    xp, up = x[s, p], y[s]
                scratch.dv[s] = delta(
                    x[s], u[s], s, p, xp, up, state.species, state.potential_params,
                    cache, scratch.pair_rows[s], scratch.work,
                )  # fmt: skip
                scratch.v_new[s] = cache.v_slice[s] + scratch.dv[s]
            dlogw, ok = log_ratio_full(cache.v_slice, scratch.v_new, 0, last)
            if not ok:
                counts[NEGATIVE_WEIGHTS] += 1
                return

            log_a = dlogw
            for s in (0, last):
                if dof_index == 0:
                    xp, up = y[s], u[s, p]
                else:
                    xp, up = x[s, p], y[s]
                log_a += log_ratio(
                    x[s], u[s], p, xp, up, state.species, state.trial_params, scratch.work
                )  # fmt: skip

            if np.log(rng.random()) < log_a:
                for s in range(n_slices):
                    if dof_index == 0:
                        xp, up = y[s], u[s, p]
                    else:
                        xp, up = x[s, p], y[s]
                    commit(
                        x[s], u[s], s, p, xp, up, state.species, state.potential_params,
                        cache, scratch.dv[s], scratch.pair_rows[s], scratch.work,
                    )  # fmt: skip
                counts[ACCEPTS] += 1
                if coarse_dominated(cache.v_slice, scratch.v_new, 0, last):
                    counts[COARSE_DOMINATED] += 1

        return kernel

    def steps_hint(self, n_particles: int, grid: TimeGrid) -> float:
        return float(n_particles)
