"""Single-bead move: a local update of one bead of one particle. Mainly for testing and
for validating the other moves."""

from __future__ import annotations

from collections.abc import Callable
from typing import TYPE_CHECKING

from pigs.moves.base import Move, MoveContext

if TYPE_CHECKING:
    from pigs.path import TimeGrid


class SingleBead(Move):
    """Move one bead with ``sample_near``, using width ``scale * bridge_sigma(p, 0)``."""

    def build_kernel(self, context: MoveContext) -> Callable:
        raise NotImplementedError

    def steps_hint(self, n_particles: int, grid: TimeGrid) -> float:
        raise NotImplementedError
