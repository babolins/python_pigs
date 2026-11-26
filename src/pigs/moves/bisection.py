"""Multilevel bisection (Ceperley), generic over the DOF. See :class:`Bisection`."""

from __future__ import annotations

from typing import TYPE_CHECKING

from pigs._validation import as_count
from pigs.moves.base import Move

if TYPE_CHECKING:
    from pigs.path import TimeGrid


class Bisection(Move):
    """Multilevel bisection move with early rejection.

    Parameters
    ----------
    dof
        "translation" or "rotation".
    levels
        Number of bisection levels ``L >= 1``; a segment is ``2**L`` links long.
    scale
        Multiplier on the natural widths ``bridge_sigma`` (stages 1..L) and
        ``link_sigma`` (stage 0). The default 1 samples the exact free-particle bridge
        and is the efficient choice. Below 1 the chain is still exact in the limit but
        mixes pathologically (see Notes); above 1 the acceptance collapses (each of the
        ``(2**L - 1) d`` widened Gaussians is penalised: in 3D with 3 levels, 0.96 at 1.0
        and 0.06 at 1.4 for an oscillator). So step-size tuning never changes it
        (``tuned = False``); the move size is set by ``levels``.

        Choose ``levels`` for your ``tau``: the acceptance falls as the ``2**L`` links of a
        segment span more imaginary time (in 3D at ``tau = 0.125``, 3 levels are
        accepted ~15% of the time for an oscillator; at small ``tau``, >90%).
    name
        Label used in statistics (see :class:`~pigs.moves.base.Move`).

    Raises
    ------
    ValueError
        If ``levels < 1``, or as :class:`~pigs.moves.base.Move`.
    TypeError
        If ``levels`` is not an integer.

    Notes
    -----
    Notation: ``M`` slices, ``last = M - 1``, ``n = 2**L``; ``c`` is the coordinate
    array the DOF occupies (``state.x`` or ``state.u``, shape ``(M, N, w)``), and ``y``
    the matching scratch array (``scratch.x_path`` or ``scratch.u_path``), which holds the
    *proposed* path of the moved particle, row ``s`` for slice ``s``. Old values are
    always read from ``c``, never from ``y``.

    One attempt (the random draws happen in exactly this order, and nowhere else):

    1. ``counts[ATTEMPTS] += 1``. Draw ``p = random_index(rng, N)``, then
       ``s0 = random_index(rng, M - n)``; ``s1 = s0 + n``. Set ``y[s0] = c[s0, p]`` and
       ``y[s1] = c[s1, p]``.
    2. **Stage 0** runs only if ``s0 == 0`` or ``s1 == last`` (both when
       ``M - 1 == n``). It moves those segment ends. With ``sig0 = scale *
       link_sigma(p, L)`` and ``K(x, centre) = log_near_density(x, centre, sig0)``:

       - if ``s0 == 0``: ``sample_near(c[s1, p], sig0, rng, y[0])``;
       - then, if ``s1 == last``: ``sample_near(y[s0], sig0, rng, y[last])`` (around the
         *proposed* value of ``s0``, which is the old value unless it was just moved).

       ``log_A0`` is the sum of:

       - kinetic: ``log_link(y[s0], y[s1], p, L) - log_link(c[s0, p], c[s1, p], p, L)``;
       - transition, ``ln T(old) - ln T(new)``: the reverse move draws the same ends in
         the same order from the new path, so it adds ``K(c[0, p], y[s1])`` (if
         ``s0 == 0``) and ``K(c[last, p], c[s0, p])`` (if ``s1 == last``), and
         subtracts ``K(y[0], c[s1, p])`` (if ``s0 == 0``) and ``K(y[last], y[s0])`` (if
         ``s1 == last``);
       - for each moved end ``s``: the trial ratio ``trial.log_ratio`` on slice ``s``;
       - potential: ``prev = log_ratio_coarse(v_slice, v_new, s0, s1, L)``, after
         ``dv[s] = energy.delta(...)`` and ``v_new[s] = v_slice[s] + dv[s]`` for each
         moved end (``pair_out`` row ``pair_rows[s]``), and ``v_new[s] = v_slice[s]``
         for an end that does not move.

       Draw ``u = rng.random()``; the stage is accepted if ``log(u) < log_A0``.

       If stage 0 does not run, ``prev = 0`` and ``v_new[s0]``, ``v_new[s1]`` are set to
       ``v_slice[s0]``, ``v_slice[s1]``.
    3. **Stages l = 1..L.** With ``k = L - l`` and ``h = 2**k``, the midpoints are
       ``s = s0 + h, s0 + 3h, ..., s1 - h`` (in this order); their neighbours ``s - h``
       and ``s + h`` are already set in ``y``. With ``sig = scale * bridge_sigma(p, k)``,
       each midpoint is drawn by ``sample_bridge(y[s - h], y[s + h], sig, rng, y[s])``,
       and ``log_A`` sums, over the midpoints:

       - kinetic: ``F(y) - F(c[:, p])`` with ``F(z) = log_link(z[s-h], z[s], p, k) +
         log_link(z[s], z[s+h], p, k) - log_link(z[s-h], z[s+h], p, k + 1)``;
       - transition: ``log_bridge_density(c[s, p], c[s-h, p], c[s+h, p], sig) -
         log_bridge_density(y[s], y[s-h], y[s+h], sig)``;

       and, after ``dv[s]``, ``pair_rows[s]`` and ``v_new[s]`` are filled for every
       midpoint as at stage 0:

       - for ``l < L``: ``cur = log_ratio_coarse(v_slice, v_new, s0, s1, k)``, add
         ``cur - prev``, and set ``prev = cur``;
       - for ``l == L``: ``(dlogw, ok) = log_ratio_full(v_slice, v_new, s0, s1)``. If ``ok``
         is ``False``, count a negative weight and reject without drawing. Otherwise add
         ``dlogw - prev``.

       Draw ``u = rng.random()``; the stage is accepted if ``log(u) < log_A``.
    4. A rejected stage ends the attempt: no later stage runs, and the path, the cache
       and every counter other than the ones already incremented are unchanged. If
       every stage is accepted, ``energy.commit`` writes each moved slice ``s`` (the
       interior ``s0 + 1 .. s1 - 1`` and the ends moved at stage 0) with its own
       ``dv[s]`` and ``pair_rows[s]``, and ``counts[ACCEPTS] += 1``.

    The product of the stage ratios telescopes to the exact ratio of the full path
    weights, times the proposal correction, so the move satisfies detailed balance for any
    ``scale``. For translations at ``scale = 1`` the kinetic and transition terms cancel
    exactly (the proposals are exact free-particle bridges and links); for rotors they
    nearly cancel.

    Each bridge stage is an independence proposal given its neighbours. With ``scale < 1``
    it is narrower than its target, so the target-to-proposal density ratio is unbounded in
    the tails and the chain is not geometrically ergodic (Mengersen and Tweedie, Ann. Stat.
    24, 101, 1996): a bead far out in the tail is almost never moved again, so runs get
    stuck for long, irregular stretches that binning errors do not reveal (measured on the
    harmonic oscillator). Wider proposals (``scale >= 1``) do not have this
    problem; to raise the acceptance, use fewer ``levels`` instead.

    Counters (``n_stages = L + 1``; column layout at :data:`~pigs.moves.base.ATTEMPTS`):
    stage ``l`` counts its attempts and acceptances. Stage 0 counts only the attempts
    that ran it, so ``stage_attempts[1] = attempts - (stage_attempts[0] -
    stage_accepts[0])``, ``stage_attempts[l + 1] = stage_accepts[l]`` for ``l >= 1``, and
    ``accepts = stage_accepts[L]``. A negative weight counts as an attempt at stage ``L``
    that is not accepted.

    ``steps_hint`` is ``N * M / (2**L - 1)``: an attempt proposes ``2**L - 1`` interior
    beads.
    """

    #: Step-size tuning leaves the scale alone (see ``scale``).
    tuned = False

    def __init__(
        self, dof: str, levels: int = 3, scale: float = 1.0, name: str | None = None
    ) -> None:
        super().__init__(dof, scale, name)
        self.levels = as_count(levels, "levels", 1)

    @property
    def n_stages(self) -> int:
        """``levels + 1``: stages 0 (path ends) to ``L``."""
        return self.levels + 1

    def validate(self, grid: TimeGrid) -> None:
        """Raise ``ValueError`` unless ``grid.n_slices - 1 >= 2**levels`` (through
        ``grid.validate(min_links=2**levels)``, whose message suggests a valid
        ``n_slices``)."""
        grid.validate(min_links=2**self.levels)

    def steps_hint(self, n_particles: int, grid: TimeGrid) -> float:
        return n_particles * grid.n_slices / (2**self.levels - 1)
