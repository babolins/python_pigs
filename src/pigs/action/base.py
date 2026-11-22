"""Action interface.

An action computes the change in potential action over the slices a move touched.
Intermediate bisection levels always use the primitive (trapezoid) approximation at the
coarse spacing; only the final level uses the action's full form.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Callable
from typing import TYPE_CHECKING, Literal, NamedTuple

import numpy as np

if TYPE_CHECKING:
    from pigs.path import TimeGrid

NegativePolicy = Literal["reject", "raise"]


class ActionKernels(NamedTuple):
    """Compiled action kernels (``@njit``)."""

    #: ``(v_old, v_new, s0, s1, k) -> float``: primitive delta-S on slices ``s0..s1``
    #: at spacing ``2**k``.
    delta_coarse: Callable
    #: ``(v_old, v_new, s0, s1) -> (float, bool)``: full delta-S and an ``ok`` flag
    #: (``False`` when the proposed weight is negative).
    delta_full: Callable


class Action(ABC):
    """Base class for actions.

    Parameters
    ----------
    negative_policy
        What to do when a proposed configuration has a negative weight (only possible for
        non-primitive actions). ``"reject"`` rejects the move; ``"raise"`` raises. A
        negative weight for the *current* configuration always raises.

        ``"reject"`` samples ``max(w, 0)``: an approximation that is negligible at
        moderate time steps, where well-formed proposals are almost never negative. The
        fraction of negative weights is always reported in the move statistics; a
        fraction that is more than a rare event means the time step is too large for
        this action at these parameters.
    """

    def __init__(self, negative_policy: NegativePolicy = "reject") -> None:
        self.negative_policy = negative_policy

    @abstractmethod
    def validate(self, grid: TimeGrid) -> None:
        """Raise ``ValueError`` if ``grid`` violates this action's constraints."""

    @abstractmethod
    def slice_weights(self, grid: TimeGrid) -> np.ndarray:
        """Trapezoid weights per slice (½ at the two ends), shape ``(M,)``."""

    @abstractmethod
    def build_kernels(self, grid: TimeGrid) -> ActionKernels:
        """Compile the kernels for this grid."""
