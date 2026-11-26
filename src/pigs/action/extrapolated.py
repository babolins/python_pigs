"""Extrapolated 6th-order action (Zillich, Mayrhofer & Chin, J. Chem. Phys. 132, 044103
(2010)).

Over each block of 4 links (blocks start at slices 0, 4, 8, ...) the potential weight is

    w = 64/45 exp(-tau a) - 4/9 exp(-tau b) + 1/45 exp(-tau c)
    a = (V0 + V4)/2 + V1 + V2 + V3,   b = V0 + 2 V2 + V4,   c = 2 (V0 + V4)

which is Richardson extrapolation of the trapezoid factor at steps tau, 2 tau, 4 tau
evaluated on the same fine path. ``w`` can be negative; see ``negative_policy``.

The coefficients sum to 1, so ``exp(-tau a)`` factors out exactly:
``ln w = -tau a + ln(64/45 - 4/9 e^x + 1/45 e^y)`` with ``x = tau (a - b)`` and
``y = tau (a - c)``. The second term depends only on energy differences within the block,
and its sign alone decides whether ``w > 0``. Evaluating it this way, with the largest
exponential factored out, never overflows; the direct form gives NaN once
slice energies reached about 2e4 at tau = 0.01.

Requires ``(M - 1) % 8 == 0``: diagonal observables are only physical at block boundaries
(interior beads of a block are integration variables of a linear combination of
propagators), so the centre slice must be a block boundary.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Literal

from pigs.action.base import Action

if TYPE_CHECKING:
    from pigs.path import TimeGrid

NegativePolicy = Literal["reject", "raise"]


class ExtrapolatedAction(Action):
    """6th-order extrapolated action.

    Parameters
    ----------
    negative_policy
        What to do when a proposed configuration has a negative weight. ``"reject"`` (the
        default) rejects the move: ``log_ratio_full`` returns ``ok = False``. ``"raise"``
        raises ``RuntimeError``. A negative weight for the *current* configuration always
        raises ``RuntimeError``, with the block's slices in the message.

        ``"reject"`` samples ``max(w, 0)``: an approximation that is negligible at
        moderate time steps, where well-formed proposals are almost never negative. The
        fraction of negative weights is always reported in the move statistics; a
        fraction that is more than a rare event means the time step is too large for
        this action at these parameters.

    Notes
    -----
    Limitation: the coarsest term of the block weight sees only the block's end slices
    (``c = 2 (V0 + V4)``), so with a steep repulsive core (or hard spheres) interior beads
    of a block can overlap while the end slices do not, and the action is then invalid.
    A block is *coarse-dominated* when ``tau (a - c) > ln 64``, i.e. the coarsest term
    exceeds the finest. The ``coarse_dominated`` move statistic counts the accepted
    proposals that leave such a block among the blocks they changed; any nonzero count
    means biased results, and ``Simulation`` warns when it exceeds 1e-3 of the accepts in
    a block. Use ``PrimitiveAction`` or a smaller tau for such potentials.

    Raises
    ------
    ValueError
        If ``negative_policy`` is not ``"reject"`` or ``"raise"``.
    """

    def __init__(self, negative_policy: NegativePolicy = "reject") -> None:
        if not (isinstance(negative_policy, str) and negative_policy in ("reject", "raise")):
            raise ValueError(
                f"negative_policy must be 'reject' or 'raise', got {negative_policy!r}"
            )
        self.negative_policy = negative_policy

    def validate(self, grid: TimeGrid) -> None:
        grid.validate(link_multiple=8)
