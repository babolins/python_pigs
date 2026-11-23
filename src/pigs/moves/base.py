"""Move interface and acceptance statistics.

A move factory combines one DOF's kernels with the action, energy and trial kernels into
a single compiled move function (ARCHITECTURE.md §5.2, §6.4)::

    move(state, scratch, rng, scale, counts) -> None

- ``state`` is a :class:`MoveState`: the path coordinates, the energy cache and the
  runtime parameters. The move changes ``state.x``/``state.u`` and the cache only through
  the energy kernel ``commit``, and only on acceptance; a rejected attempt leaves them
  unchanged bit for bit.
- ``scratch`` is a :class:`MoveScratch`, owned by the caller and shared by every move of
  a schedule (they run one after another), so no move allocates.
- ``rng`` is a ``numpy.random.Generator``.
- ``scale`` is the move's width multiplier (see :class:`Move`).
- ``counts`` is the move's row of ``int64`` counters, laid out as described at
  :data:`ATTEMPTS`; the kernel increments it in place.

Acceptance tests draw ``u = rng.random()`` (half-open [0, 1), legacy B6) and compare in
log space: ``log(u) < log_A``.
"""

from __future__ import annotations

import math
from abc import ABC, abstractmethod
from collections.abc import Callable
from typing import TYPE_CHECKING, Any, NamedTuple

import numpy as np
from numba import njit

if TYPE_CHECKING:
    from pigs.action.base import ActionKernels
    from pigs.dof.base import DOFKernels
    from pigs.path import TimeGrid
    from pigs.potentials.kernels import EnergyCache, EnergyKernels
    from pigs.system import System
    from pigs.trial.kernels import TrialKernels

#: DOF names a move may act on, and the coordinate array each one occupies
#: (``MoveContext.dof_index``: 0 is ``x``, 1 is ``u``).
DOF_INDEX = {"translation": 0, "rotation": 1}

#: Column layout of a move's ``int64`` counter row. ``counts[ATTEMPTS]``,
#: ``counts[ACCEPTS]`` and ``counts[NEGATIVE_WEIGHTS]`` are totals; for a move with
#: ``n_levels`` levels, ``counts[LEVELS + k]`` counts attempts at level ``k`` and
#: ``counts[LEVELS + n_levels + k]`` acceptances at level ``k``. A row is at least
#: :func:`counter_width` long; extra columns (in a schedule's shared array) stay zero.
ATTEMPTS = 0
ACCEPTS = 1
NEGATIVE_WEIGHTS = 2
LEVELS = 3


@njit(nogil=True)
def random_index(rng: Any, n: int) -> int:
    """Uniform integer in ``0..n-1`` from one ``rng.random()``. Compiled (``@njit``).

    Inside Numba, ``rng.integers`` makes a heap allocation on every call, which the move
    kernels must not do; this does not. (The ``min`` guards against rounding up to ``n``.)
    """
    return min(int(rng.random() * n), n - 1)


def counter_width(n_levels: int) -> int:
    """Length of the counter row of a move with ``n_levels`` per-level counters."""
    return LEVELS + 2 * n_levels


class MoveState(NamedTuple):
    """The mutable path state and runtime parameters a move kernel works on."""

    #: ``(M, N, d)`` positions (the ``Path``'s array).
    x: np.ndarray
    #: ``(M, N, 3)`` orientations, trailing dimension 0 if absent (the ``Path``'s array).
    u: np.ndarray
    #: ``(N,)`` int64 species labels.
    species: np.ndarray
    #: Energy cache of the path (shares ``v_slice`` and ``e_particle`` with the ``Path``).
    cache: EnergyCache
    #: ``Potential.params`` (any Numba-compatible value, including ``None``).
    potential_params: Any
    #: ``TrialWavefunction.params`` (any Numba-compatible value, including ``None``).
    trial_params: Any


class MoveScratch(NamedTuple):
    """Caller-owned scratch arrays for move kernels (float64). Contents on entry are
    arbitrary; kernels may overwrite every entry."""

    #: ``(M,)``: proposed slice energies for the action kernels.
    v_new: np.ndarray
    #: ``(N,)``: the new pair terms that ``delta`` hands to ``commit``.
    pair_out: np.ndarray
    #: ``(d,)``: displacement scratch for the energy and trial kernels.
    work: np.ndarray
    #: ``(d,)``: a proposed position.
    x_new: np.ndarray
    #: ``(3,)`` (or ``(0,)`` without rotation): a proposed orientation.
    u_new: np.ndarray


def allocate_scratch(system: System, grid: TimeGrid) -> MoveScratch:
    """A :class:`MoveScratch` sized for ``system`` on ``grid``."""
    d, n = system.ndim, system.n_particles
    return MoveScratch(
        v_new=np.zeros(grid.n_slices),
        pair_out=np.zeros(n),
        work=np.zeros(d),
        x_new=np.zeros(d),
        u_new=np.zeros(system.orientation_width),
    )


class MoveContext(NamedTuple):
    """Everything a move factory needs to build its kernel."""

    grid: TimeGrid
    dof: DOFKernels
    dof_index: int  # which coordinate array the DOF occupies (0 = x, 1 = u), DOF_INDEX
    action: ActionKernels
    energy: EnergyKernels
    trial: TrialKernels


class MoveStats:
    """Acceptance statistics of one move: a view of its ``int64`` counter row (legacy B4).

    Parameters
    ----------
    name
        Label of the move.
    n_levels
        Number of per-level counters (``Move.n_levels``; 0 for moves without levels).
    counts
        The counter row (``int64``, 1-D, at least ``counter_width(n_levels)`` long, layout
        at :data:`ATTEMPTS`). It is used in place, not copied, so this object always shows
        what the compiled kernels have counted. ``None`` allocates a new zero row.

    Raises
    ------
    ValueError
        If ``n_levels < 0``, or ``counts`` is not a 1-D ``int64`` array of sufficient
        length.
    """

    def __init__(self, name: str, n_levels: int = 0, counts: np.ndarray | None = None) -> None:
        if n_levels < 0:
            raise ValueError(f"n_levels must be >= 0, got {n_levels}")
        width = counter_width(n_levels)
        if counts is None:
            counts = np.zeros(width, dtype=np.int64)
        elif counts.dtype != np.int64:
            raise ValueError(f"counts must have dtype int64, got {counts.dtype}")
        elif counts.ndim != 1:
            raise ValueError(f"counts must be 1-D, got shape {counts.shape}")
        elif counts.shape[0] < width:
            raise ValueError(f"counts needs at least {width} columns, got {counts.shape[0]}")
        self.name = name
        self.n_levels = n_levels
        self.counts = counts

    @property
    def attempts(self) -> int:
        """Total attempts, as a Python ``int``."""
        return int(self.counts[ATTEMPTS])

    @property
    def accepts(self) -> int:
        """Total acceptances, as a Python ``int``."""
        return int(self.counts[ACCEPTS])

    @property
    def negative_weights(self) -> int:
        """Proposals rejected because the action weight was negative (a Python ``int``)."""
        return int(self.counts[NEGATIVE_WEIGHTS])

    @property
    def level_attempts(self) -> np.ndarray:
        """Attempts per level, an ``int64`` view of length ``n_levels``."""
        return self.counts[LEVELS : LEVELS + self.n_levels]

    @property
    def level_accepts(self) -> np.ndarray:
        """Acceptances per level, an ``int64`` view of length ``n_levels``."""
        return self.counts[LEVELS + self.n_levels : LEVELS + 2 * self.n_levels]

    @property
    def acceptance(self) -> float:
        """``accepts / attempts`` (``nan`` if there were no attempts)."""
        return self.accepts / self.attempts if self.attempts else math.nan

    def to_dict(self) -> dict[str, Any]:
        """Plain data only (``str``, ``int``, ``float``, lists of ``int``)::

        {"name", "attempts", "accepts", "negative_weights", "acceptance",
         "level_attempts", "level_accepts"}
        """
        return {
            "name": self.name,
            "attempts": self.attempts,
            "accepts": self.accepts,
            "negative_weights": self.negative_weights,
            "acceptance": self.acceptance,
            "level_attempts": self.level_attempts.tolist(),
            "level_accepts": self.level_accepts.tolist(),
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> MoveStats:
        """Inverse of :meth:`to_dict` (``acceptance`` is ignored); exact for counts of any
        size that fits in ``int64``."""
        level_attempts = [int(v) for v in data["level_attempts"]]
        level_accepts = [int(v) for v in data["level_accepts"]]
        n = len(level_attempts)
        row = [int(data["attempts"]), int(data["accepts"]), int(data["negative_weights"])]
        counts = np.array(row + level_attempts + level_accepts, dtype=np.int64)
        return cls(data["name"], n, counts)


class Move(ABC):
    """Base class for moves.

    Parameters
    ----------
    dof
        Name of the DOF this move acts on: ``"translation"`` or ``"rotation"``.
    scale
        Width multiplier (or absolute width, for rigid moves); finite and > 0. Tuned
        during :meth:`Simulation.equilibrate` with ``tune=True`` and frozen afterwards.
    name
        Label used in statistics; defaults to ``f"{type(self).__name__}({dof})"``.

    Raises
    ------
    ValueError
        If ``dof`` is not a DOF name in :data:`DOF_INDEX`, or ``scale`` is not finite
        and positive.
    """

    def __init__(self, dof: str, scale: float = 1.0, name: str | None = None) -> None:
        if dof not in DOF_INDEX:
            raise ValueError(f"dof must be one of {tuple(DOF_INDEX)}, got {dof!r}")
        scale = float(scale)
        if not (math.isfinite(scale) and scale > 0):
            raise ValueError(f"scale must be finite and > 0, got {scale}")
        self.dof = dof
        self.scale = scale
        self.name = f"{type(self).__name__}({dof})" if name is None else name

    @property
    def n_levels(self) -> int:
        """Number of per-level counters this move records (0 if none)."""
        return 0

    def validate(self, grid: TimeGrid) -> None:  # noqa: B027 (default: no constraints)
        """Raise ``ValueError`` if the grid is incompatible with this move."""

    @abstractmethod
    def build_kernel(self, context: MoveContext) -> Callable:
        """Compile and return this move's kernel (signature in the module docstring)."""

    @abstractmethod
    def steps_hint(self, n_particles: int, grid: TimeGrid) -> float:
        """Steps of this move needed to propose every (particle, bead) about once; used
        by :class:`MoveSchedule` to choose a default ``steps_per_sweep``."""
