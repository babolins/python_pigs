"""Move schedule and the compiled sweep dispatcher.

The whole sweep (move selection plus every move) runs in one Numba call; Python is
entered only once per sweep. Dispatch is a generated ``if/elif`` chain over the compiled
move kernels, selected by cumulative weight.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from typing import TYPE_CHECKING

from pigs.moves.base import Move, MoveContext

if TYPE_CHECKING:
    from pigs.path import TimeGrid
    from pigs.system import System


class MoveSchedule:
    """Weighted set of moves.

    Parameters
    ----------
    moves
        ``(move, weight)`` pairs; weights are relative selection probabilities.
    steps_per_sweep
        Number of move attempts per sweep. ``None`` chooses it from the moves'
        :meth:`~pigs.moves.base.Move.steps_hint` so that every (particle, DOF, bead) is
        proposed about once per sweep.
    """

    def __init__(
        self, moves: Sequence[tuple[Move, float]], steps_per_sweep: int | None = None
    ) -> None:
        raise NotImplementedError

    def validate(self, grid: TimeGrid, system: System) -> None:
        """Check every move against the grid, and that every move's DOF is present."""
        raise NotImplementedError

    def resolve_steps_per_sweep(self, n_particles: int, grid: TimeGrid) -> int:
        """The explicit ``steps_per_sweep`` or the default derived from the moves."""
        raise NotImplementedError

    def build_sweep(self, contexts: dict[str, MoveContext]) -> Callable:
        """Compile ``sweep(path_arrays, scratch, rng, scales, n_steps, stats) -> None``.

        ``contexts`` maps a DOF name to its :class:`MoveContext`.
        """
        raise NotImplementedError


def default_schedule(system: System, grid: TimeGrid) -> MoveSchedule:
    """Default schedule: bisection for each DOF that is present, plus infrequent rigid
    moves."""
    raise NotImplementedError
