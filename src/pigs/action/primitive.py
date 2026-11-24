"""Primitive (2nd-order) action: trapezoid rule
``S_V = tau * (V_0 / 2 + sum_{s=1}^{M-2} V_s + V_{M-1} / 2)``."""

from __future__ import annotations

from collections.abc import Callable
from typing import TYPE_CHECKING

import numpy as np
from numba import njit

from pigs.action.base import Action, ActionKernels

if TYPE_CHECKING:
    from numpy.typing import NDArray

    from pigs.path import TimeGrid


def make_log_ratio_coarse(tau: float, n_slices: int) -> Callable:
    """Compile ``log_ratio_coarse(v_old, v_new, s0, s1, k) -> float`` (see
    :class:`~pigs.action.base.ActionKernels`) for a grid of ``n_slices`` slices with time
    step ``tau``. Shared by every action: intermediate bisection levels always use the
    primitive action."""
    last = n_slices - 1

    @njit(nogil=True)
    def log_ratio_coarse(
        v_old: NDArray[np.float64],
        v_new: NDArray[np.float64],
        s0: int,
        s1: int,
        k: int,
    ) -> float:
        if k < 0 or s0 < 0 or s1 > last or s0 > s1:
            raise ValueError("log_ratio_coarse: bad range or level", s0, s1, k)
        h = 1 << k
        if (s1 - s0) % h != 0:
            raise ValueError("log_ratio_coarse: range not aligned to spacing", s0, s1, k)
        total = 0.0
        for s in range(s0, s1 + 1, h):
            d = v_new[s] - v_old[s]
            if s == 0 or s == last:
                d *= 0.5
            total += d
        return -(h * tau) * total

    return log_ratio_coarse


class PrimitiveAction(Action):
    """2nd-order primitive action. Requires only an odd number of slices, which every
    :class:`~pigs.path.TimeGrid` already has. Its weights are always positive."""

    def validate(self, grid: TimeGrid) -> None:
        grid.validate()

    def build_kernels(self, grid: TimeGrid) -> ActionKernels:
        self.validate(grid)
        log_ratio_coarse = make_log_ratio_coarse(grid.tau, grid.n_slices)

        @njit(nogil=True)
        def log_ratio_full(
            v_old: NDArray[np.float64], v_new: NDArray[np.float64], s0: int, s1: int
        ) -> tuple[float, bool]:
            return log_ratio_coarse(v_old, v_new, s0, s1, 0), True

        return ActionKernels(log_ratio_coarse, log_ratio_full)
