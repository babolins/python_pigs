"""Primitive (2nd-order) action: trapezoid rule
``S_V = tau * (V_0 / 2 + sum_{s=1}^{M-2} V_s + V_{M-1} / 2)``."""

from __future__ import annotations

from typing import TYPE_CHECKING

from pigs.action.base import Action

if TYPE_CHECKING:
    from pigs.path import TimeGrid


class PrimitiveAction(Action):
    """2nd-order primitive action. Requires only an odd number of slices, which every
    :class:`~pigs.path.TimeGrid` already has. Its weights are always positive."""

    def validate(self, grid: TimeGrid) -> None:
        grid.validate()
