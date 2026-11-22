"""Multilevel bisection (Ceperley), generic over the DOF.

1. Pick a particle and a segment of ``2**levels`` links, with its start uniform in
   ``[0, M - 1 - 2**levels]``.
2. Level 0 (only when the segment touches slice 0 or slice M-1): move the endpoint with
   ``sample_near``; the acceptance includes the trial-function ratio.
3. Levels 1..L: draw midpoints at spacing ``n = 2**(L - l)`` with ``sample_bridge``; accept
   with ``min(1, exp(dS_l - dS_{l-1} + ln T(old) - ln T(new)))``. Intermediate levels use
   the primitive action at the coarse spacing; the final level uses the full action.
4. Stop at the first rejected level.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import TYPE_CHECKING

from pigs.moves.base import Move, MoveContext

if TYPE_CHECKING:
    from pigs.path import TimeGrid


class Bisection(Move):
    """Multilevel bisection move.

    Parameters
    ----------
    dof
        "translation" or "rotation".
    levels
        Number of bisection levels ``L``; segments are ``2**L`` links long.
    scale
        Multiplier on the natural bridge width ``bridge_sigma``.
    """

    def __init__(
        self, dof: str, levels: int = 3, scale: float = 1.0, name: str | None = None
    ) -> None:
        super().__init__(dof, scale, name)
        self.levels = levels

    @property
    def n_levels(self) -> int:
        raise NotImplementedError

    def validate(self, grid: TimeGrid) -> None:
        """Requires ``levels >= 1`` and ``n_slices - 1 >= 2**levels``."""
        raise NotImplementedError

    def build_kernel(self, context: MoveContext) -> Callable:
        raise NotImplementedError

    def steps_hint(self, n_particles: int, grid: TimeGrid) -> float:
        raise NotImplementedError
