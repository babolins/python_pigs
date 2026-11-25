"""Single-bead move: a local update of one bead of one particle. Mainly for testing and
for validating the other moves."""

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


class SingleBead(Move):
    """Move one bead of one particle with ``sample_near``.

    One attempt:

    1. Draw the particle ``p`` uniformly from ``0..N-1`` and the slice ``s`` uniformly from
       ``0..M-1`` with :func:`~pigs.moves.base.random_index`.
    2. Draw the new bead with ``sample_near(old, scale * bridge_sigma(p, 0), rng, new)``
       into the scratch buffer of the DOF (``x_new`` or ``u_new``). The proposal is
       symmetric (DOF contract 1), so there is no transition term.
    3. ``log_A`` is the sum of

       - the change of ``log_link(·, ·, p, 0)`` over the links ``(s-1, s)`` and
         ``(s, s+1)`` that exist;
       - the action term: ``dv = energy.delta(...)``, ``v_new[s] = v_slice[s] + dv`` and
         ``(dlogw, ok) = action.log_ratio_full(v_slice, v_new, s, s)``;
       - at ``s == 0`` or ``s == M - 1``, the trial ratio ``trial.log_ratio`` on that
         slice.

    4. If ``ok`` is ``False``, count a negative weight and reject without drawing.
       Otherwise accept if ``log(rng.random()) < log_A``, and then ``energy.commit``.

    ``steps_hint`` is ``N * M``: one attempt per (particle, bead).
    """

    def build_kernel(self, context: MoveContext) -> Callable:
        dof, energy, trial = context.dof, context.energy, context.trial
        sample_near, bridge_sigma, log_link = dof.sample_near, dof.bridge_sigma, dof.log_link
        delta, commit = energy.delta, energy.commit
        log_ratio_full, log_ratio = context.action.log_ratio_full, trial.log_ratio
        coarse_dominated = context.action.coarse_dominated
        dof_index = context.dof_index
        n_slices = context.grid.n_slices

        # Inlined into the schedule's dispatch: a call boundary costs an atomic incref/decref
        # on every array argument, i.e. on every move attempt.
        @nb.njit(nogil=True, inline="always")
        def kernel(state: Any, scratch: Any, rng: Any, scale: float, counts: Any) -> None:
            counts[ATTEMPTS] += 1
            x, u, cache = state.x, state.u, state.cache
            p = random_index(rng, x.shape[1])
            s = random_index(rng, n_slices)
            if dof_index == 0:
                old = x[:, p]
                sample_near(x[s, p], scale * bridge_sigma(p, 0), rng, scratch.x_new)
                xp, up = scratch.x_new, u[s, p]
                new = scratch.x_new
            else:
                old = u[:, p]
                sample_near(u[s, p], scale * bridge_sigma(p, 0), rng, scratch.u_new)
                xp, up = x[s, p], scratch.u_new
                new = scratch.u_new

            log_a = 0.0
            if s > 0:
                log_a += log_link(old[s - 1], new, p, 0) - log_link(old[s - 1], old[s], p, 0)
            if s < n_slices - 1:
                log_a += log_link(new, old[s + 1], p, 0) - log_link(old[s], old[s + 1], p, 0)

            dv = delta(
                x[s], u[s], s, p, xp, up, state.species, state.potential_params,
                cache, scratch.pair_out, scratch.work,
            )  # fmt: skip
            scratch.v_new[s] = cache.v_slice[s] + dv
            dlogw, ok = log_ratio_full(cache.v_slice, scratch.v_new, s, s)
            if not ok:
                counts[NEGATIVE_WEIGHTS] += 1
                return
            log_a += dlogw
            if s == 0 or s == n_slices - 1:
                log_a += log_ratio(
                    x[s], u[s], p, xp, up, state.species, state.trial_params, scratch.work
                )  # fmt: skip

            if np.log(rng.random()) < log_a:
                commit(
                    x[s], u[s], s, p, xp, up, state.species, state.potential_params,
                    cache, dv, scratch.pair_out, scratch.work,
                )  # fmt: skip
                counts[ACCEPTS] += 1
                if coarse_dominated(cache.v_slice, scratch.v_new, s, s):
                    counts[COARSE_DOMINATED] += 1

        return kernel

    def steps_hint(self, n_particles: int, grid: TimeGrid) -> float:
        return float(n_particles * grid.n_slices)
