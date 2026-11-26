"""Action interface.

An action gives the change in the potential part of the path weight when a move changes
the slice energies on a range of slices; the C++ engine (``cpp/action.h``) computes it.
Intermediate bisection levels always use the primitive (trapezoid) approximation at the
coarse spacing; only the final level uses the action's full form.

The action kernels return a log weight ratio, ``ln(W_new / W_old) = -(S_new - S_old)``,
which a move adds to its log acceptance ratio. ``v_old`` is the path's ``v_slice`` (length
``M``) and ``v_new`` a scratch array of the same length that holds the proposed slice
energies on the changed range ``s0..s1`` (inclusive). Entries of ``v_new`` outside that
range are never read.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from pigs.path import TimeGrid


class Action(ABC):
    """Base class for actions: configuration that the C++ engine implements (the engine
    supports :class:`~pigs.action.PrimitiveAction` and :class:`~pigs.action.ExtrapolatedAction`)."""

    @abstractmethod
    def validate(self, grid: TimeGrid) -> None:
        """Raise ``ValueError`` if ``grid`` violates this action's constraints."""
