"""Extrapolated 6th-order action (Zillich, Mayrhofer & Chin, J. Chem. Phys. 132, 044103
(2010)).

Over each block of 4 links (aligned to slice 0) the potential weight is

    w = 64/45 exp(-tau a) - 4/9 exp(-tau b) + 1/45 exp(-tau c)
    a = (V0 + V4)/2 + V1 + V2 + V3,   b = V0 + 2 V2 + V4,   c = 2 (V0 + V4)

which is Richardson extrapolation of the trapezoid factor at steps tau, 2 tau, 4 tau
evaluated on the same fine path. ``w`` can be negative; see ``negative_policy``.

Requires ``(M - 1) % 8 == 0``: diagonal observables are only physical at block boundaries
(interior beads of a block are integration variables of a linear combination of
propagators), so the centre slice must be a block boundary.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np

from pigs.action.base import Action, ActionKernels

if TYPE_CHECKING:
    from pigs.path import TimeGrid

#: Block length in links.
BLOCK_LINKS = 4
#: Extrapolation coefficients for steps (tau, 2 tau, 4 tau).
COEFFICIENTS = (64.0 / 45.0, -4.0 / 9.0, 1.0 / 45.0)


class ExtrapolatedAction(Action):
    """6th-order extrapolated action."""

    def validate(self, grid: TimeGrid) -> None:
        raise NotImplementedError

    def slice_weights(self, grid: TimeGrid) -> np.ndarray:
        raise NotImplementedError

    def build_kernels(self, grid: TimeGrid) -> ActionKernels:
        raise NotImplementedError
