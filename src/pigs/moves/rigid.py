"""Rigid worldline move: apply one transformation (shift or rotation) to every bead of one
particle. The kinetic action is invariant, so only the potential and the trial-function
ratios at both ends enter. Costs O(N M) per attempt."""

from __future__ import annotations

from collections.abc import Callable
from typing import TYPE_CHECKING

from pigs.moves.base import Move, MoveContext

if TYPE_CHECKING:
    from pigs.path import TimeGrid


class RigidMove(Move):
    """Rigid move of a whole worldline.

    ``scale`` is an *absolute* width (a length for translations, an angle for rotations),
    not tied to ``tau`` as in the legacy code (N4).
    """

    def build_kernel(self, context: MoveContext) -> Callable:
        raise NotImplementedError

    def steps_hint(self, n_particles: int, grid: TimeGrid) -> float:
        raise NotImplementedError
