"""Primitive (2nd-order) action: trapezoid rule
``S_V = tau * (V_0 / 2 + sum_{s=1}^{M-2} V_s + V_{M-1} / 2)``."""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np

from pigs.action.base import Action, ActionKernels

if TYPE_CHECKING:
    from pigs.path import TimeGrid


class PrimitiveAction(Action):
    """2nd-order primitive action. Requires only an odd number of slices."""

    def validate(self, grid: TimeGrid) -> None:
        raise NotImplementedError

    def slice_weights(self, grid: TimeGrid) -> np.ndarray:
        raise NotImplementedError

    def build_kernels(self, grid: TimeGrid) -> ActionKernels:
        raise NotImplementedError
