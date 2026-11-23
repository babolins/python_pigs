"""Move schedule and the compiled sweep dispatcher.

The whole sweep (move selection plus every move) runs in one Numba call; Python is
entered only once per sweep. Dispatch is a generated ``if/elif`` chain over the compiled
move kernels, selected by cumulative weight.
"""

from __future__ import annotations

import math
from collections.abc import Callable, Sequence
from typing import TYPE_CHECKING, Any

import numpy as np
from numba import njit

from pigs.moves.base import Move, MoveContext, MoveStats, counter_width

if TYPE_CHECKING:
    from pigs.path import TimeGrid
    from pigs.system import System


class MoveSchedule:
    """Weighted set of moves.

    Parameters
    ----------
    moves
        ``(move, weight)`` pairs; weights are relative selection probabilities. A move
        with weight 0 is never selected.
    steps_per_sweep
        Number of move attempts per sweep (>= 1). ``None`` chooses it from the moves'
        :meth:`~pigs.moves.base.Move.steps_hint` (see :meth:`resolve_steps_per_sweep`).

    Attributes
    ----------
    moves : tuple[Move, ...]
    weights : ndarray
        float64 weights, in the order of ``moves``.
    names : tuple[str, ...]
        ``move.name`` of each move (unique).

    Raises
    ------
    ValueError
        If ``moves`` is empty, a weight is negative or not finite, every weight is zero,
        two moves share a name, or ``steps_per_sweep`` is not ``None`` and below 1.
    TypeError
        If an entry is not a ``(Move, weight)`` pair.
    """

    moves: tuple[Move, ...]
    weights: np.ndarray
    names: tuple[str, ...]
    steps_per_sweep: int | None

    def __init__(
        self, moves: Sequence[tuple[Move, float]], steps_per_sweep: int | None = None
    ) -> None:
        pairs = []
        for entry in moves:
            if not (isinstance(entry, tuple) and len(entry) == 2 and isinstance(entry[0], Move)):
                raise TypeError(f"expected a (Move, weight) pair, got {entry!r}")
            pairs.append(entry)
        if not pairs:
            raise ValueError("a schedule needs at least one move")
        weights = np.array([float(w) for _, w in pairs])
        if not (np.isfinite(weights).all() and (weights >= 0).all()):
            raise ValueError(f"weights must be finite and >= 0, got {weights.tolist()}")
        if not weights.any():
            raise ValueError("at least one weight must be nonzero")
        names = tuple(m.name for m, _ in pairs)
        if len(set(names)) != len(names):
            raise ValueError(f"move names must be unique, got {names}")
        if steps_per_sweep is not None and steps_per_sweep < 1:
            raise ValueError(f"steps_per_sweep must be >= 1, got {steps_per_sweep}")
        self.moves = tuple(m for m, _ in pairs)
        self.weights = weights
        self.names = names
        self.steps_per_sweep = steps_per_sweep

    def validate(self, grid: TimeGrid, system: System) -> None:
        """Raise ``ValueError`` if a move's DOF is absent from ``system``; then run each
        move's own :meth:`~pigs.moves.base.Move.validate` on ``grid``."""
        for move in self.moves:
            if getattr(system, move.dof) is None:
                raise ValueError(f"move {move.name!r} acts on {move.dof}, absent from the system")
        for move in self.moves:
            move.validate(grid)

    def resolve_steps_per_sweep(self, n_particles: int, grid: TimeGrid) -> int:
        """The explicit ``steps_per_sweep``, or else ``max(1, ceil(sum of steps_hint))``
        over the moves with a nonzero weight."""
        if self.steps_per_sweep is not None:
            return self.steps_per_sweep
        hint = sum(
            m.steps_hint(n_particles, grid)
            for m, w in zip(self.moves, self.weights, strict=True)
            if w > 0
        )
        return max(1, math.ceil(hint))

    def new_stats(self) -> tuple[np.ndarray, tuple[MoveStats, ...]]:
        """A zero ``int64`` counter array of shape ``(n_moves, width)``, with ``width``
        the largest ``counter_width(move.n_levels)``, and one :class:`MoveStats` per move
        viewing its row (so the stats show what the sweep counts)."""
        width = max(counter_width(m.n_levels) for m in self.moves)
        counts = np.zeros((len(self.moves), width), dtype=np.int64)
        stats = tuple(MoveStats(m.name, m.n_levels, counts[i]) for i, m in enumerate(self.moves))
        return counts, stats

    def build_sweep(self, contexts: dict[str, MoveContext]) -> Callable:
        """Compile ``sweep(state, scratch, rng, scales, n_steps, counts) -> None``.

        ``contexts`` maps a DOF name to its :class:`MoveContext`; each move's kernel is
        built with ``move.build_kernel(contexts[move.dof])``. Each of the ``n_steps``
        steps draws ``rng.random()``, selects move ``i`` with probability
        ``weights[i] / sum(weights)`` and calls its kernel as
        ``kernel(state, scratch, rng, scales[i], counts[i])``. ``scales`` is a float64
        array and ``counts`` the array from :meth:`new_stats`, both in move order.
        """
        kernels = [m.build_kernel(contexts[m.dof]) for m in self.moves]
        dispatch = _dispatch_chain(kernels)
        cumulative = np.cumsum(self.weights)
        total = float(cumulative[-1])
        n_moves = len(kernels)

        @njit(nogil=True)
        def sweep(
            state: Any, scratch: Any, rng: Any, scales: Any, n_steps: int, counts: Any
        ) -> None:
            for _ in range(n_steps):
                u = rng.random() * total
                i = 0
                while i < n_moves - 1 and not u < cumulative[i]:
                    i += 1
                dispatch(i, state, scratch, rng, scales, counts)

        return sweep


def _dispatch_chain(kernels: list[Callable]) -> Callable:
    """Compiled ``dispatch(i, state, scratch, rng, scales, counts)`` calling kernel ``i``."""
    first = kernels[0]
    chain: Callable

    @njit(nogil=True)
    def d0(i: int, state: Any, scratch: Any, rng: Any, scales: Any, counts: Any) -> None:
        first(state, scratch, rng, scales[0], counts[0])

    chain = d0
    for k in range(1, len(kernels)):
        chain = _extend_chain(chain, kernels[k], k)
    return chain


def _extend_chain(previous: Callable, kernel: Callable, k: int) -> Callable:
    @njit(nogil=True)
    def dispatch(i: int, state: Any, scratch: Any, rng: Any, scales: Any, counts: Any) -> None:
        if i == k:
            kernel(state, scratch, rng, scales[k], counts[k])
        else:
            previous(i, state, scratch, rng, scales, counts)

    return dispatch


def default_schedule(system: System, grid: TimeGrid) -> MoveSchedule:
    """Default schedule: bisection for each DOF that is present, plus infrequent rigid
    moves (Phase 7)."""
    raise NotImplementedError
