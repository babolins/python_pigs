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

import math
from typing import TYPE_CHECKING, Literal

import numpy as np
from numba import njit

from pigs.action.base import Action, ActionKernels
from pigs.action.primitive import make_log_ratio_coarse

if TYPE_CHECKING:
    from numpy.typing import NDArray

    from pigs.path import TimeGrid

NegativePolicy = Literal["reject", "raise"]

#: Block length in links.
BLOCK_LINKS = 4
#: Extrapolation coefficients for steps (tau, 2 tau, 4 tau).
COEFFICIENTS = (64.0 / 45.0, -4.0 / 9.0, 1.0 / 45.0)
LN_64 = math.log(64.0)


@njit(nogil=True)
def log_shape(x: float, y: float) -> tuple[float, bool]:
    """``(ln f, True)`` for ``f = 64/45 - 4/9 e^x + 1/45 e^y`` if ``f > 0``, else
    ``(-inf, False)``. Finite for every finite ``x``, ``y`` where ``f > 0`` (no overflow).
    Compiled (``@njit``)."""
    m = max(0.0, x, y)
    s = (
        COEFFICIENTS[0] * np.exp(-m)
        + COEFFICIENTS[1] * np.exp(x - m)
        + COEFFICIENTS[2] * np.exp(y - m)
    )
    if s > 0.0:
        return m + np.log(s), True
    return -np.inf, False


@njit(nogil=True)
def _differences(
    v0: float, v1: float, v2: float, v3: float, v4: float
) -> tuple[float, float, float]:
    """``(a, a - b, a - c)`` for the five slice energies of a block."""
    ends = 0.5 * (v0 + v4)
    return (
        ends + v1 + v2 + v3,
        v1 - v2 + v3 - ends,
        v1 + v2 + v3 - 3.0 * ends,
    )


@njit(nogil=True)
def block_log_weight(v: NDArray[np.float64], i: int, tau: float) -> tuple[float, bool]:
    """``(ln w, True)`` for the block of slices ``i..i+4`` of the slice energies ``v`` if
    ``w > 0``, else ``(-inf, False)``. Equals ``-tau a + ln f`` (see :func:`log_shape`).
    Compiled (``@njit``)."""
    a, a_minus_b, a_minus_c = _differences(v[i], v[i + 1], v[i + 2], v[i + 3], v[i + 4])
    ln_f, ok = log_shape(tau * a_minus_b, tau * a_minus_c)
    if not ok:
        return -np.inf, False
    return -tau * a + ln_f, True


@njit(nogil=True)
def block_coarse_dominated(v: NDArray[np.float64], i: int, tau: float) -> bool:
    """Whether the block of slices ``i..i+4`` of ``v`` is coarse-dominated: its coarsest
    term exceeds its finest, ``1/45 e^{-tau c} > 64/45 e^{-tau a}``, i.e.
    ``tau (a - c) > ln 64``. Compiled (``@njit``)."""
    _, _, a_minus_c = _differences(v[i], v[i + 1], v[i + 2], v[i + 3], v[i + 4])
    return tau * a_minus_c > LN_64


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

    def build_kernels(self, grid: TimeGrid) -> ActionKernels:
        self.validate(grid)
        tau = grid.tau
        last = grid.n_slices - 1
        n_blocks = last // BLOCK_LINKS
        raise_on_negative = self.negative_policy == "raise"

        @njit(nogil=True)
        def log_ratio_full(
            v_old: NDArray[np.float64], v_new: NDArray[np.float64], s0: int, s1: int
        ) -> tuple[float, bool]:
            if s0 < 0 or s1 > last or s0 > s1:
                raise ValueError("log_ratio_full: need 0 <= s0 <= s1 <= M - 1", s0, s1)
            total = 0.0
            for b in range(max(0, (s0 - 1) // 4), min(n_blocks - 1, s1 // 4) + 1):
                i = 4 * b
                o0 = v_old[i]
                o1 = v_old[i + 1]
                o2 = v_old[i + 2]
                o3 = v_old[i + 3]
                o4 = v_old[i + 4]
                d0 = v_new[i] - o0 if s0 <= i <= s1 else 0.0
                d1 = v_new[i + 1] - o1 if s0 <= i + 1 <= s1 else 0.0
                d2 = v_new[i + 2] - o2 if s0 <= i + 2 <= s1 else 0.0
                d3 = v_new[i + 3] - o3 if s0 <= i + 3 <= s1 else 0.0
                d4 = v_new[i + 4] - o4 if s0 <= i + 4 <= s1 else 0.0
                _, x_old, y_old = _differences(o0, o1, o2, o3, o4)
                ln_old, ok_old = log_shape(tau * x_old, tau * y_old)
                if not ok_old:
                    raise RuntimeError(
                        "ExtrapolatedAction: the current configuration has a negative "
                        "weight in block",
                        b,
                        "(slices",
                        i,
                        "to",
                        i + 4,
                        "); the time step is too large for this action (increase "
                        "n_slices, or use PrimitiveAction)",
                    )
                # Proposed values: v_new inside s0..s1, v_old outside.
                _, x_new, y_new = _differences(o0 + d0, o1 + d1, o2 + d2, o3 + d3, o4 + d4)
                ln_new, ok_new = log_shape(tau * x_new, tau * y_new)
                if not ok_new:
                    if raise_on_negative:
                        raise RuntimeError(
                            "ExtrapolatedAction (negative_policy='raise'): a proposal has "
                            "a negative weight in the block of slices",
                            i,
                            "to",
                            i + 4,
                        )
                    return -np.inf, False
                da = 0.5 * (d0 + d4) + d1 + d2 + d3
                total += -tau * da + (ln_new - ln_old)
            return total, True

        @njit(nogil=True)
        def coarse_dominated(
            v_old: NDArray[np.float64], v_new: NDArray[np.float64], s0: int, s1: int
        ) -> bool:
            for b in range(max(0, (s0 - 1) // 4), min(n_blocks - 1, s1 // 4) + 1):
                i = 4 * b
                e0 = v_new[i] if s0 <= i <= s1 else v_old[i]
                e1 = v_new[i + 1] if s0 <= i + 1 <= s1 else v_old[i + 1]
                e2 = v_new[i + 2] if s0 <= i + 2 <= s1 else v_old[i + 2]
                e3 = v_new[i + 3] if s0 <= i + 3 <= s1 else v_old[i + 3]
                e4 = v_new[i + 4] if s0 <= i + 4 <= s1 else v_old[i + 4]
                _, _, a_minus_c = _differences(e0, e1, e2, e3, e4)
                if tau * a_minus_c > LN_64:
                    return True
            return False

        return ActionKernels(
            make_log_ratio_coarse(grid.tau, grid.n_slices), log_ratio_full, coarse_dominated
        )
