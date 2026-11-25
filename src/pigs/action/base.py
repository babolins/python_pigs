"""Action interface.

An action gives the change in the potential part of the path weight when a move changes
the slice energies on a range of slices. Intermediate bisection levels always use the
primitive (trapezoid) approximation at the coarse spacing; only the final level uses the
action's full form.

Both kernels return a log weight ratio, ``ln(W_new / W_old) = -(S_new - S_old)``, which a
move adds to its log acceptance ratio. ``v_old`` is the path's ``v_slice`` (length ``M``)
and ``v_new`` a scratch array of the same length that holds the proposed slice energies on
the changed range ``s0..s1`` (inclusive). Entries of ``v_new`` outside that range are
never read, so the caller need not keep them in sync.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Callable
from typing import TYPE_CHECKING, Any, NamedTuple

from numba import njit

if TYPE_CHECKING:
    from pigs.path import TimeGrid


@njit(nogil=True)
def never_coarse_dominated(v_old: Any, v_new: Any, s0: int, s1: int) -> bool:
    """The ``coarse_dominated`` kernel of an action without the diagnostic: always ``False``."""
    return False


class ActionKernels(NamedTuple):
    """Compiled action kernels (``@njit``)."""

    #: ``(v_old, v_new, s0, s1, k) -> float``: log weight ratio of the primitive action at
    #: spacing ``h = 2**k``, over the slices ``s0, s0 + h, ..., s1``, with time step
    #: ``h * tau`` and weight ½ at the path ends ``0`` and ``M - 1``. Reads only those
    #: slices. Raises ``ValueError`` unless ``0 <= s0 <= s1 <= M - 1``, ``k >= 0`` and
    #: ``(s1 - s0) % h == 0``.
    log_ratio_coarse: Callable
    #: ``(v_old, v_new, s0, s1) -> (float, bool)``: log weight ratio of the full action,
    #: and ``ok``. ``ok`` is ``False`` (with ratio ``-inf``) when the proposed weight is
    #: not positive, which only the extrapolated action can produce. Raises ``ValueError``
    #: unless ``0 <= s0 <= s1 <= M - 1``.
    log_ratio_full: Callable
    #: ``(v_old, v_new, s0, s1) -> bool``: whether any block the range ``s0..s1`` touches
    #: is coarse-dominated for the proposed energies (see ``ExtrapolatedAction``). Always
    #: ``False`` for the primitive action. Moves call it only for accepted proposals.
    coarse_dominated: Callable = never_coarse_dominated


class Action(ABC):
    """Base class for actions."""

    @abstractmethod
    def validate(self, grid: TimeGrid) -> None:
        """Raise ``ValueError`` if ``grid`` violates this action's constraints."""

    @abstractmethod
    def build_kernels(self, grid: TimeGrid) -> ActionKernels:
        """Validate ``grid`` and compile the kernels for it."""
