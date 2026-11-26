"""Single-bead move: a local update of one bead of one particle. Mainly for testing and
for validating the other moves."""

from __future__ import annotations

from typing import TYPE_CHECKING

from pigs.moves.base import Move

if TYPE_CHECKING:
    from pigs.path import TimeGrid


class SingleBead(Move):
    """Move one bead of one particle with ``sample_near``.

    One attempt:

    1. Draw the particle ``p`` uniformly from ``0..N-1`` and the slice ``s`` uniformly from
       ``0..M-1`` with the index rule of :mod:`pigs.moves.base`.
    2. Draw the new bead with ``sample_near(old, scale * bridge_sigma(p, 0), rng, new)``
       into a scratch buffer. The proposal is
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

    def steps_hint(self, n_particles: int, grid: TimeGrid) -> float:
        return float(n_particles * grid.n_slices)
