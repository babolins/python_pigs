"""Rigid worldline move: apply one transformation (shift or rotation) to every bead of one
particle. See :class:`RigidMove`."""

from __future__ import annotations

from typing import TYPE_CHECKING

from pigs.moves.base import Move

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

    def steps_hint(self, n_particles: int, grid: TimeGrid) -> float:
        return float(n_particles)
